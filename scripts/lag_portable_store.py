"""Private study mailbox and checksum-verified artifact transport."""

import base64
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def relative(value):
    text = str(value)
    key = PurePosixPath(text)
    if (
        not text
        or "\\" in text
        or "\x00" in text
        or key.is_absolute()
        or ".." in key.parts
        or key.as_posix() != text
    ):
        raise ValueError(f"Expected a canonical relative exchange key: {text!r}")
    if text == ".":
        raise ValueError("Expected file key")
    return text


def verify_sha(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("Invalid SHA-256 value")
    return value


class AwsError(RuntimeError):
    def __init__(self, service, operation, code):
        self.code = code
        super().__init__(f"AWS {service} {operation}: {code}")


class Store:
    def __init__(self, config):
        self.config = dict(config)
        self.uri = self.config.get("uri", "").rstrip("/")
        self.bucket = None
        self.credentials = None
        self.expires = 0.0
        if self.uri.startswith("s3://"):
            url = urlsplit(self.uri)
            self.prefix = relative(url.path.strip("/"))
            if not re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", url.netloc) or url.query or url.fragment:
                raise ValueError("Expected a private S3 bucket and canonical prefix")
            self.bucket = url.netloc
        elif "root" in config or self.uri.startswith("file://") or self.uri.startswith("/"):
            self.root = Path(config.get("root", self.uri.removeprefix("file://"))).resolve()
        else:
            raise ValueError("Supply an S3 URI or local exchange directory")

    def common(self):
        cfg = self.config.copy()
        if cfg.get("common_uri"):
            cfg.pop("root", None)
            cfg["uri"] = cfg["common_uri"]
        elif (
            self.bucket and len(self.prefix.rsplit("/", 2)) >= 2 and self.prefix.rsplit("/", 2)[-2] == "lanes"
        ):
            cfg["uri"] = self.uri.rsplit("/", 2)[0] + "/common"
        elif not self.bucket and self.root.parent.name == "lanes":
            cfg["root"] = str(self.root.parent.parent / "common")
        else:
            raise ValueError("Expected lane exchange path or explicit common_uri")
        return Store(cfg)

    def command(self, service, operation, *args, profile=True):
        cli = self.config.get("aws_cli", "aws")
        cmd = [cli, "--region", self.config.get("region", "us-east-2"), "--output", "json", "--no-cli-pager"]
        env = os.environ.copy()
        if profile and self.config.get("profile"):
            cmd.extend(("--profile", self.config["profile"]))
        elif not profile:
            for k in (
                "AWS_PROFILE",
                "AWS_DEFAULT_PROFILE",
                "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY",
                "AWS_SESSION_TOKEN",
            ):
                env.pop(k, None)
            env.update(self.credentials)
        proc = subprocess.run(
            [*cmd, service, operation, *map(str, args)], env=env, capture_output=True, text=True
        )
        if proc.returncode:
            match = re.search(r"\(([^()]+)\) when calling", proc.stderr)
            # STS responses and signed URLs must never enter error logs.
            raise AwsError(service, operation, match.group(1) if match else f"CLI exit {proc.returncode}")
        return json.loads(proc.stdout) if proc.stdout.strip() else {}

    def _aws(self, operation, *args):
        role = self.config.get("role_arn")
        if role and time.time() + 300 >= self.expires:
            resp = self.command(
                "sts", "assume-role", "--role-arn", role, "--role-session-name", "lag-window-portable"
            )["Credentials"]
            self.credentials = {
                "AWS_ACCESS_KEY_ID": resp["AccessKeyId"],
                "AWS_SECRET_ACCESS_KEY": resp["SecretAccessKey"],
                "AWS_SESSION_TOKEN": resp["SessionToken"],
            }
            self.expires = datetime.fromisoformat(resp["Expiration"].replace("Z", "+00:00")).timestamp()
        return self.command("s3api", operation, "--bucket", self.bucket, *args, profile=not role)

    def _path(self, key):
        path = self.root / relative(key)
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Disk exchange key points outside its root")
        return path

    def list_keys(self, prefix=""):
        clean = prefix.rstrip("/")
        if clean:
            relative(clean)
        if self.bucket:
            absolute = self.prefix + "/" + prefix
            # AWS CLI automatically follows continuation tokens through all pages.
            doc = self._aws("list-objects-v2", "--prefix", absolute)
            base = self.prefix + "/"
            return sorted(
                item["Key"][len(base) :] for item in doc.get("Contents", []) if item["Key"].startswith(base)
            )
        if not self.root.exists():
            return []
        return sorted(
            p.relative_to(self.root).as_posix()
            for p in self.root.rglob("*")
            if p.is_file()
            and p.relative_to(self.root).as_posix().startswith(prefix)
            and all(not part.startswith(".exchange-") for part in p.relative_to(self.root).parts)
        )

    def _head(self, key):
        full = self.prefix + "/" + relative(key)
        try:
            return self._aws("head-object", "--key", full, "--checksum-mode", "ENABLED")
        except AwsError as exc:
            if exc.code in ("404", "NotFound", "NoSuchKey"):
                return None
            if exc.code in ("403", "AccessDenied") and key not in self.list_keys(key):
                # S3 can return 403 for absent objects with prefix-restricted ListBucket.
                return None
            raise

    def get_file(self, key, path, sha256=None):
        key = relative(key)
        expected = verify_sha(sha256) if sha256 is not None else None
        path = Path(path)
        if expected and path.is_file() and file_digest(path) == expected:
            return expected
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".exchange-", delete=False) as out:
            tmp = Path(out.name)
        try:
            if self.bucket:
                if self._head(key) is None:
                    raise FileNotFoundError(key)
                info = self._aws(
                    "get-object", "--key", self.prefix + "/" + key, "--checksum-mode", "ENABLED", tmp
                )
                digest = info.get("Metadata", {}).get("sha256")
                checksum = info.get("ChecksumSHA256", "")
                if checksum and "-" not in checksum and info.get("ChecksumType") != "COMPOSITE":
                    native = base64.b64decode(checksum, validate=True).hex()
                    if digest and native != digest:
                        raise ValueError("Metadata differs from native SHA-256")
                    digest = native
                if digest and expected and digest != expected:
                    raise ValueError(f"Unexpected exchange digest: {key}")
                expected = expected or (verify_sha(digest) if digest else None)
            else:
                with self._path(key).open("rb") as src, tmp.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
            observed = file_digest(tmp)
            if expected and expected != observed:
                raise ValueError(f"Corrupt exchange object: {key}")
            os.replace(tmp, path)
            return observed
        finally:
            tmp.unlink(missing_ok=True)

    def read_json(self, key):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "payload.json"
            self.get_file(key, path)
            return json.loads(path.read_bytes())

    def _existing(self, key, expected):
        info = self._head(key)
        if info is None:
            return False
        native = info.get("ChecksumSHA256", "")
        recorded = info.get("Metadata", {}).get("sha256")
        if native and "-" not in native and info.get("ChecksumType") != "COMPOSITE":
            recorded = base64.b64decode(native, validate=True).hex()
        if recorded != expected:
            raise FileExistsError(f"Immutable exchange object conflicts: {key}")
        return True

    def _put_cloud(self, key, path, expected, immutable, *, match_etag=None):
        if immutable and self._existing(key, expected):
            return
        full = self.prefix + "/" + key
        cond = ("--if-none-match", "*") if immutable else ()
        if match_etag is not None:
            cond = ("--if-match", match_etag)
        encoded = base64.b64encode(bytes.fromhex(expected)).decode()
        try:
            if path.stat().st_size <= 5 * (1 << 30):
                self._aws(
                    "put-object",
                    "--key",
                    full,
                    "--body",
                    path,
                    "--checksum-sha256",
                    encoded,
                    "--metadata",
                    "sha256=" + expected,
                    *cond,
                )
            else:
                self._multipart(full, path, expected, cond)
        except AwsError as exc:
            if (
                immutable
                and exc.code in ("412", "PreconditionFailed", "ConditionalRequestConflict", "409")
                and self._existing(key, expected)
            ):
                return
            raise

    def _multipart(self, key, path, expected, cond):
        size = path.stat().st_size
        part_size = max(64 << 20, math.ceil(size / 10000))
        if part_size > 5 * (1 << 30):
            raise ValueError("File exceeds S3 multipart object limit")
        upload = self._aws("create-multipart-upload", "--key", key, "--metadata", "sha256=" + expected)[
            "UploadId"
        ]
        parts = []
        total = hashlib.sha256()
        try:
            with tempfile.TemporaryDirectory() as work, path.open("rb") as source:
                chunk = Path(work) / "part"
                while source.tell() < size:
                    left = min(part_size, size - source.tell())
                    with chunk.open("wb") as out:
                        while left:
                            b = source.read(min(left, 1 << 20))
                            if not b:
                                raise ValueError("Source file changed during upload")
                            out.write(b)
                            total.update(b)
                            left -= len(b)
                    n = len(parts) + 1
                    obj = self._aws(
                        "upload-part",
                        "--key",
                        key,
                        "--upload-id",
                        upload,
                        "--part-number",
                        n,
                        "--body",
                        chunk,
                    )
                    parts.append({"PartNumber": n, "ETag": obj["ETag"]})
                if source.read(1) or total.hexdigest() != expected:
                    raise ValueError("Source file changed during upload")
                desc = Path(work) / "parts.json"
                desc.write_bytes(canonical({"Parts": parts}))
                self._aws(
                    "complete-multipart-upload",
                    "--key",
                    key,
                    "--upload-id",
                    upload,
                    "--multipart-upload",
                    "file://" + str(desc),
                    *cond,
                )
        except BaseException:
            self._aws("abort-multipart-upload", "--key", key, "--upload-id", upload)
            raise

    def put_file(self, key, path, sha256=None, *, immutable=True):
        key = relative(key)
        path = Path(path)
        observed = file_digest(path)
        if sha256 is not None and observed != verify_sha(sha256):
            raise ValueError(f"Source digest mismatch: {path}")
        if self.bucket:
            self._put_cloud(key, path, observed, immutable)
        else:
            dest = self._path(key)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".exchange-", delete=False) as out:
                tmp = Path(out.name)
                try:
                    with path.open("rb") as src:
                        shutil.copyfileobj(src, out, 1 << 20)
                    out.flush()
                    os.fsync(out.fileno())
                    out.close()
                    if file_digest(tmp) != observed:
                        raise ValueError("Source file changed while staging")
                    if immutable:
                        try:
                            os.link(tmp, dest)
                        except FileExistsError:
                            if file_digest(dest) != observed:
                                raise FileExistsError(f"Immutable exchange object conflicts: {key}") from None
                    else:
                        os.replace(tmp, dest)
                finally:
                    tmp.unlink(missing_ok=True)
        return observed

    def write_json(self, key, value, *, immutable=True):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "payload.json"
            path.write_bytes(canonical(value))
            return self.put_file(key, path, immutable=immutable)

    def replace_json(self, key, previous, value):
        """Replace the expected mailbox revision without racing another publisher."""
        key = relative(key)
        if self.bucket:
            head = self._head(key)
            digest = base64.b64encode(hashlib.sha256(canonical(previous)).digest()).decode()
            if head is None or head.get("ChecksumSHA256") != digest:
                raise FileExistsError(f"Exchange object changed before replacement: {key}")
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "payload.json"
                path.write_bytes(canonical(value))
                self._put_cloud(key, path, file_digest(path), False, match_etag=head["ETag"])
        else:
            import fcntl

            path = self._path(key)
            with (path.parent / ".exchange-compare.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if path.read_bytes() != canonical(previous):
                    raise FileExistsError(f"Exchange object changed before replacement: {key}")
                self.write_json(key, value, immutable=False)

    def put_tree(self, key, directory):
        key = relative(key)
        directory = Path(directory)
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        files = {}
        for path in sorted(directory.rglob("*")):
            if path.is_symlink():
                raise ValueError("Exchange trees cannot contain symbolic links")
            if path.is_file():
                rel = relative(path.relative_to(directory).as_posix())
                files[rel] = self.put_file(key + "/files/" + rel, path)
        manifest = {"version": 1, "files": files}
        self.write_json(key + "/manifest.json", manifest)
        return manifest

    def get_tree(self, key, directory):
        key = relative(key)
        manifest = self.read_json(key + "/manifest.json")
        if manifest.get("version") != 1 or not isinstance(manifest.get("files"), dict):
            raise ValueError("Invalid tree manifest")
        directory = Path(directory)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent, prefix=".exchange-") as tmp:
            stage = Path(tmp) / "tree"
            stage.mkdir()
            for rel, digest in manifest["files"].items():
                rel = relative(rel)
                self.get_file(key + "/files/" + rel, stage / rel, verify_sha(digest))
            try:
                stage.rename(directory)
            except OSError:
                if not directory.is_dir():
                    raise
                entries = list(directory.rglob("*"))
                if (
                    any(p.is_symlink() for p in entries)
                    or {p.relative_to(directory).as_posix(): file_digest(p) for p in entries if p.is_file()}
                    != manifest["files"]
                ):
                    raise FileExistsError(f"Existing tree conflicts: {directory}") from None
        return manifest
