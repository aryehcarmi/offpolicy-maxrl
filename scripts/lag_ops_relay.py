"""Relay verified per-seed inputs to the lanes that consume them.

Run once before each scheduler tick. A readiness receipt lists every object the
destination must install. The data/ prefix mounts at /countdown/data. Other
keys are relative to /countdown/lag-window-v1. Only training dependencies are read.
"""
import argparse
import base64
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[1]


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha(path):
    with Path(path).open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def key_path(key):
    if Path(key).as_posix() != key or Path(key).is_absolute() or ".." in Path(key).parts or not key:
        raise ValueError(f"Invalid artifact key {key!r}")
    return key


def write_once(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(content)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if path.read_bytes() != content:
                raise ValueError(f"Conflicting immutable file {path}")
    finally:
        tmp.unlink(missing_ok=True)


class Disk:
    def __init__(self, cfg):
        self.root = Path(cfg["root"]).resolve()

    def path(self, key):
        root = self.root.parent if key.startswith("data/") else self.root
        return root / key_path(key)

    def download(self, key, out):
        with self.path(key).open("rb") as src:
            shutil.copyfileobj(src, out, 1 << 20)

    def upload(self, key, path, expected):
        dest = self.path(key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            with NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
                tmp = Path(stream.name)
                with path.open("rb") as src:
                    shutil.copyfileobj(src, stream, 1 << 20)
            try:
                os.link(tmp, dest)
            except FileExistsError:
                pass
            finally:
                tmp.unlink(missing_ok=True)
        if sha(dest) != expected:
            raise ValueError(f"Mounted destination digest mismatch {dest}")


class ModalVolume:
    def __init__(self, cfg):
        import modal
        from modal.config import config
        profile = cfg["profile"]
        client = modal.Client.from_credentials(config.get("token_id", profile=profile, use_env=False),
                                              config.get("token_secret", profile=profile, use_env=False))
        self.volume = modal.Volume.from_name(cfg["volume"], client=client)
        self.prefix = cfg.get("prefix", "lag-window-v1").strip("/")

    def remote(self, key):
        return key if key.startswith("data/") else self.prefix + "/" + key_path(key)

    def download(self, key, out):
        self.volume.read_file_into_fileobj(self.remote(key), out)

    def remote_hash(self, key):
        h = hashlib.sha256()
        for chunk in self.volume.read_file(self.remote(key)):
            h.update(chunk)
        return h.hexdigest()

    def upload(self, key, path, expected):
        try:
            actual = self.remote_hash(key)
        except FileNotFoundError:
            with self.volume.batch_upload() as batch:
                batch.put_file(path, self.remote(key))
            actual = self.remote_hash(key)
        if actual != expected:
            raise ValueError(f"Modal destination digest mismatch {key}")


class S3:
    def __init__(self, cfg):
        uri = urlsplit(cfg["uri"])
        if uri.scheme != "s3" or not uri.netloc or not uri.path.strip("/"):
            raise ValueError("provide a study-specific s3://bucket/prefix")
        self.bucket = uri.netloc
        self.prefix = uri.path.strip("/")
        self.args = [cfg.get("aws_cli", "aws"), *(["--profile", cfg["profile"]] if cfg.get("profile") else []),
                     *(["--region", cfg["region"]] if cfg.get("region") else []), "s3api"]
        self.producer_reader = None
        if cfg.get("read_profile"):
            from scripts.lag_portable_store import Store
            self.producer_reader = Store({**cfg, "profile": cfg["read_profile"]})
        self.encryption = cfg.get("sse")

    def call(self, action, key, *args):
        cmd = [*self.args, action, "--bucket", self.bucket, "--key", f"{self.prefix}/{key_path(key)}", *args]
        p = subprocess.run(cmd, capture_output=True)
        if p.returncode:
            message = p.stderr.decode(errors="replace")
            if any(x in message for x in ("(404)", "(NoSuchKey)", "(NotFound)")):
                raise FileNotFoundError(key)
            raise RuntimeError(f"{action} failed for {key}: {message.strip()}")
        return json.loads(p.stdout or b"{}")

    def download(self, key, out):
        if self.producer_reader is not None and key.startswith(("jobs/", "control/", "banks/", "ready/")):
            with TemporaryDirectory() as temp:
                path = Path(temp) / "object"
                self.producer_reader.get_file(key, path)
                with path.open("rb") as src:
                    shutil.copyfileobj(src, out, 1 << 20)
            return
        # aws writes to a path; the caller validates larger files against their producer manifest.
        with NamedTemporaryFile() as f:
            self.call("get-object", key, f.name)
            shutil.copyfileobj(f, out, 1 << 20)

    def upload(self, key, path, expected):
        checksum = base64.b64encode(bytes.fromhex(expected)).decode()
        try:
            head = self.call("head-object", key, "--checksum-mode", "ENABLED")
        except FileNotFoundError:
            extra = ["--server-side-encryption", self.encryption] if self.encryption else []
            self.call("put-object", key, "--body", str(path), "--checksum-sha256", checksum,
                      "--if-none-match", "*", *extra)
            head = self.call("head-object", key, "--checksum-mode", "ENABLED")
        if head.get("ChecksumSHA256") != checksum:
            # A worker may have used a multipart upload. Verify the whole object.
            with NamedTemporaryFile() as f:
                self.download(key, f)
                f.flush()
                if sha(f.name) != expected:
                    raise ValueError(f"S3 destination digest mismatch {key}")


def transport_endpoint(config, lane):
    # Authentication can rotate without changing a delivered artifact's destination.
    saved = config["lanes"][lane]
    if saved["kind"] == "exchange" and config.get("exchange_profile"):
        return {**saved, "store": {**saved["store"], "profile": config["exchange_profile"]}}
    if lane in config.get("producer_read_profiles", {}):
        return {**saved, "read_profile": config["producer_read_profiles"][lane]}
    return saved


class Relay:
    def __init__(self, root, cfg):
        self.root = root
        self.workspace = Path(cfg["workspace"]).resolve()
        self.exports = self.workspace / "exports"
        self.cfg = cfg
        self.selected_lanes = {}
        if (root / "aws-backfill.json").is_file():
            from maxrl.lag_ops import effective_selection

            selected = effective_selection(root, json.loads((root / "selected.json").read_bytes()))
            self.selected_lanes = {job["id"]: job["lane"] for job in selected["jobs"]}
        self.sources = json.loads((self.workspace / "inventory/sources.json").read_bytes())
        self.states = json.loads((root/"state.json").read_bytes()) if (root/"state.json").exists() else {}
        classes = {"disk": Disk, "modal": ModalVolume, "s3": S3}
        self.targets = {}
        for lane in cfg["lanes"]:
            endpoint = transport_endpoint(cfg, lane)
            if endpoint["kind"] == "exchange":
                from scripts.lag_portable_artifacts import ExchangeEndpoint
                self.targets[lane] = ExchangeEndpoint(endpoint, lane)
            else:
                self.targets[lane] = classes[endpoint["kind"]](endpoint)
        self.bank_dir = key_path(cfg.get("bank_dir", "banks"))

    def collect(self, endpoint, key, expected=None, *, destination=None):
        path = (self.exports if destination is None else destination) / key_path(key)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent,delete=False) as f:
                tmp = Path(f.name)
                try:
                    endpoint.download(key, f)
                    f.flush()
                    if expected is not None and sha(tmp) != expected:
                        raise ValueError(f"Producer digest mismatch {key}")
                    os.link(tmp, path)
                finally:
                    tmp.unlink(missing_ok=True)
        actual = sha(path)
        if expected is not None and expected != actual:
            raise ValueError(f"Cached artifact digest mismatch {key}")
        return actual

    def group(self, seed, kind):
        receipt = self.root / "local" / str(seed) / f"{kind}.json"
        if receipt.is_file():
            return json.loads(receipt.read_bytes())["files"]
        fresh = ("a3", "a3", "a2", "a1", "a1")[seed-101]
        arm = {"parent":"Fork", "candidates":"Fork", "count":"C", "old-probes":"Old-probes",
               "continuation":"F32"}[kind]
        job = f"cd-{seed}-{arm}"
        lane = self.selected_lanes.get(job, fresh if kind == "continuation" else self.cfg["sources"][str(seed)])
        if lane not in self.targets:
            return None
        remote = self.targets[lane]
        status = self.states.get(job, {}).get("status")
        if status not in {"submitted","running","complete","submitting"}:
            return None
        prefix = f"jobs/{job}"
        files = {}

        def read(key):
            files[key] = self.collect(remote, key)
            return json.loads((self.exports/key).read_bytes())

        try:
            if kind in ("parent", "continuation"):
                # The exported checkpoint can precede the final evaluation.
                checkpoint_dir = "parent" if kind == "parent" else "steps/000032"
                base = f"{prefix}/{checkpoint_dir}"
                hashes = read(base+"/checkpoint-sha256.json")
                if not any(name.endswith((".safetensors",".bin")) for name in hashes):
                    raise ValueError("Incomplete parent checkpoint manifest")
                for name, digest in hashes.items():
                    key = base + "/checkpoint/" + key_path(name)
                    files[key] = self.collect(remote, key, digest)
            early_marker = {"count":"schedule-ready.json", "continuation":"continuation-ready.json"}.get(kind)
            if early_marker:
                try:
                    complete = read(f"{prefix}/{early_marker}")
                except FileNotFoundError:
                    complete = read(prefix+"/complete.json")
            else:
                complete = read(prefix+"/complete.json")
            manifest = read(prefix+"/manifest.json")
            frozen = json.loads((self.workspace/"manifests"/(job+".json")).read_bytes())
            expected_step = 0 if arm == "Fork" else 32
            if (manifest != frozen or complete["step"] != expected_step or
                    hashlib.sha256(canonical(manifest).rstrip(b"\n")).hexdigest() != complete["manifest_key"]):
                raise ValueError(f"Producer completed a different manifest for {job}")
            if kind == "parent":
                val = read(prefix+"/validation/000000.json")
                marker = json.loads((self.exports/prefix/"parent/checkpoint/maxrl_checkpoint.json").read_bytes())
                if not val["step"] == 0 or marker["checkpoint_id"] != val["checkpoint_id"] or (
                    val["checkpoint_id"] != complete["checkpoint_id"]):
                    raise ValueError("Parent identity differs from its shared validation")
            elif kind in ("count", "continuation"):
                for step in range(1,33):
                    row = read(prefix+f"/steps/{step:06d}/metrics.json")
                    if row["step"] != step or row["manifest_key"] != complete["manifest_key"]:
                        raise ValueError(f"Wrong {arm} step history")
                if kind == "continuation":
                    marker = json.loads((self.exports/base/"checkpoint/maxrl_checkpoint.json").read_bytes())
                    if row["checkpoint_id"] != marker["checkpoint_id"]:
                        raise ValueError("F32 continuation identity mismatch")
            else:
                checkpoint = self.sources[str(seed)]["run_id"]+"/step-000064"
                for step in range(97,129):
                    bank = f"{self.bank_dir}/{seed}/{kind}/step-{step:06d}"
                    header = read(bank+"/bank.json")
                    if (header["role"],header["seed"],header["global_step"],header["checkpoint_id"]) != (
                            kind, seed, step, checkpoint):
                        raise ValueError("Wrong response bank provenance")
                    files[bank+"/rows.jsonl"] = self.collect(remote,bank+"/rows.jsonl",header["rows_sha256"])
        except FileNotFoundError:
            if status == "complete":
                raise
            return None
        write_once(receipt, canonical({"seed":seed,"kind":kind,"lane":lane,"files":files}))
        return files

    def originals(self, seed, fork=False):
        item = self.sources[str(seed)]
        prefix = f"source/{seed}/{item['attempt']}/"
        records = {prefix+"attempt.json":item["attempt_sha256"], **{
            prefix+k:v for k,v in item["files"].items() if
            k == "output/run.json" or "/checkpoints/" in k or fork and ("/responses/" in k or k == "output/metrics.jsonl")}}
        for key,digest in records.items():
            if not (self.workspace/key).is_file():
                return None
        final = "panels/countdown-final.json"
        records[final] = sha(self.workspace/final)
        split = REPO/"data/manifest.json"
        if sha(split) != item["split_sha256"]:
            raise ValueError("Different original split manifest")
        records["data/manifest.json"] = item["split_sha256"]
        for entry in json.loads(split.read_bytes())["panels"].values():
            records["data/"+key_path(entry["file"])] = entry["sha256"]
        return records

    def path(self, key):
        if key.startswith("data/"):
            return REPO / key
        if key.startswith(("panels/","source/")):
            return self.workspace / key
        return self.exports / key

    def deliver(self, job, lane, files):
        dest = self.targets[lane]
        target_id = hashlib.sha256(canonical(self.cfg["lanes"][lane])).hexdigest()
        # A same-name replacement bucket cannot inherit an earlier receipt.
        path = self.root/"ready"/lane/(job+".json")
        record = {"job":job,"seed":int(job.split("-")[1]),"lane":lane,"endpoint_sha256":target_id,"files":files}
        if self.cfg["lanes"][lane]["kind"] == "exchange":
            manifest = json.loads((self.workspace/"manifests"/(job+".json")).read_bytes())
            record["manifest_sha256"] = hashlib.sha256(canonical(manifest).rstrip(b"\n")).hexdigest()
        if path.exists():
            if json.loads(path.read_bytes()) != record:
                raise ValueError(f"Conflicting readiness receipt for {job}")
            return
        for key, expected in files.items():
            stamp = self.root/"relay-stage"/target_id/(hashlib.sha256(key.encode()).hexdigest()+".json")
            if stamp.exists():
                if json.loads(stamp.read_bytes()) != [key, expected]:
                    raise ValueError(f"Conflicting staged digest for {job}/{key}")
                continue
            src = self.path(key)
            if sha(src) != expected:
                raise ValueError(f"Local transfer digest mismatch {key}")
            dest.upload(key, src, expected)
            write_once(stamp, canonical([key,expected]))
        staged = self.root/"relay-payloads"/lane/(job+".json")
        write_once(staged,canonical(record))
        dest.upload(f"ready/{lane}/{job}.json",staged,sha(staged))
        write_once(path,canonical(record))

    def tick(self):
        errors = []
        for lane, endpoint in self.cfg["lanes"].items():
            if endpoint["kind"] == "exchange":
                from scripts.lag_portable_artifacts import publish_setup
                try:
                    publish_setup(self, lane)
                except (OSError, KeyError, ValueError, RuntimeError) as exc:
                    errors.append(f"{lane} portable setup: {exc}")
        for seed in range(101,106):
            groups = {}
            for kind in ("parent", "candidates", "count", "old-probes", "continuation"):
                try:
                    groups[kind] = self.group(seed, kind)
                except (OSError, KeyError, ValueError, RuntimeError) as exc:
                    groups[kind] = None
                    errors.append(f"{seed} {kind}: {exc}")
            stale = self.cfg["sources"][str(seed)]
            fresh = ("a3","a3","a2","a1","a1")[seed-101]
            consumers = {"Fork": stale, "Old-probes": stale, "C": stale, "M-match":stale,
                         "S-match":stale, "M-raw":stale, "F32":fresh, "F160":fresh, "R2":fresh,
                         "Refresh-once":fresh if seed <= 103 else "m3",
                         "Spend-on-training":("m1","m3","m2","m3","m3")[seed-101]}
            for arm,default_lane in consumers.items():
                job = f"cd-{seed}-{arm}"
                lane = self.selected_lanes.get(job, default_lane)
                if lane not in self.targets:
                    continue
                bootstrap = arm in ("Fork","Old-probes")
                if lane == stale and not lane.startswith("a"):
                    continue
                required = [] if bootstrap else ["parent"]
                if arm in ("C", "M-raw", "M-match", "S-match", "R2", "Spend-on-training"):
                    required.append("candidates")
                if arm in ("M-raw", "M-match", "S-match", "Spend-on-training"):
                    required.append("old-probes")
                if arm in ("M-match", "S-match", "Spend-on-training"):
                    required.append("count")
                if arm == "F160":
                    required.append("continuation")
                if any(groups[k] is None for k in required):
                    continue
                try:
                    original = self.originals(seed, fork=arm=="Fork")
                    if original is not None:
                        for name in required:
                            original.update(groups[name])
                        self.deliver(job,lane,original)
                except (OSError, KeyError, ValueError, RuntimeError) as exc:
                    errors.append(f"{seed} {arm} {lane}: {exc}")
        if errors:
            raise RuntimeError("\n".join(errors))


TERMINAL = {"complete", "failed", "infra_failure", "numerical_failure", "cancelled", "blocked"}


def can_unseal(root, states):
    from maxrl.lag_ops import effective_selection

    selected = root / "selected.json"
    status = root / "summary.json"
    if not selected.is_file() or not status.is_file():
        return False
    plan = effective_selection(root, json.loads(selected.read_bytes()))
    summary = json.loads(status.read_bytes())
    return bool(plan.get("jobs") and plan.get("mode") != "tonight"
                and summary.get("terminal") is True and summary.get("mode") == plan["mode"]
                and all(states.get(job["id"],{}).get("status") in TERMINAL for job in plan["jobs"])
                and all(row["status"] in TERMINAL for row in states.values()))


def collect_results(runner, final):
    if final and not can_unseal(runner.root, runner.states):
        raise ValueError("Sealed endpoint export requires a terminal frozen study plan")
    errors = []
    for job, state in runner.states.items():
        if not state.get("handle") and not state.get("attempts") and state["status"] != "complete":
            continue
        try:
            collect_job(runner, job, state, final)
        except (OSError, KeyError, ValueError, RuntimeError) as exc:
            errors.append(f"{job} result collection: {exc}")
    if errors:
        raise RuntimeError("\n".join(errors))


def collect_job(runner, job, state, final):
    # Use static index paths. The dispatcher sees neither metrics nor responses.
    lane = state["lane"]
    if lane not in runner.targets:
        if final and state["status"] == "complete":
            raise ValueError(f"Cannot collect completed job from unconfigured lane {lane}")
        return
    remote = runner.targets[lane]
    root = runner.workspace
    complete = state["status"] == "complete"
    hashes = {}

    def obtain(key, required=False):
        path = root / key_path(key)
        if not path.is_file():
            try:
                runner.collect(remote, key, destination=root)
            except FileNotFoundError:
                if required:
                    raise
                return None
        hashes[key] = sha(path)
        return path

    for attempt in state.get("attempts",[]):
        n = attempt["attempt"]
        remote_receipt = obtain(f"control/{job}/{n}/receipt.json")
        if remote_receipt and json.loads(remote_receipt.read_bytes())["request_sha256"] != attempt["request_sha256"]:
            raise ValueError("Cloud receipt differs from controller attempt")
    if state["status"] == "blocked":
        return

    prefix = f"jobs/{job}"
    if job == "smoke":
        obtain(prefix+"/smoke.json", complete)
        return
    delivery = root / "result-receipts" / (job + (".final.json" if final else ".json"))
    if delivery.is_file():
        return
    manifest = obtain(prefix+"/manifest.json", complete)
    if manifest is None:
        return
    spec = json.loads(manifest.read_bytes())
    frozen = json.loads((root/"manifests"/(job+".json")).read_bytes())
    if spec != frozen:
        raise ValueError("Collected a different run manifest")
    mk = hashlib.sha256(canonical(spec).rstrip(b"\n")).hexdigest()
    arm = spec["arm"]
    sorting = spec["task"] == "sorting"
    tuning = sorting and spec["seed"] == 17
    obtain(prefix+"/hardware.json", complete)
    endpoint = None
    if complete:
        endpoint = json.loads(obtain(prefix+"/complete.json", True).read_bytes())
        if endpoint["manifest_key"] != mk:
            raise ValueError("Completion receipt has a different manifest")
    if arm == "Calibrate":
        obtain(prefix+"/calibration.json", complete)
    elif arm != "Old-probes":
        end = (32 if tuning else 64) if sorting else {"R2":64, "F160":160}.get(arm,32)
        start = 33 if arm == "F160" else 1
        # A retained parent can be published without any new pre-fork steps.
        retained = arm=="Fork" and "retained96" in spec["inputs"]
        if not retained:
            for step in range(start,end+1):
                path = obtain(f"{prefix}/steps/{step:06d}/metrics.json", complete)
                if not path:
                    break
                rec = json.loads(path.read_bytes())
                if rec["manifest_key"] != mk or rec["step"] != step:
                    raise ValueError("Unrelated optimizer-step record")
        if arm == "Fork":
            validations = (0,)
        elif arm == "F160":
            validations = (40,80,120,160)
        elif tuning:
            validations = (0,16,24,32)
        else:
            stride = 16 if sorting or arm == "R2" else 8
            validations = range(0,end+1,stride)
        for step in validations:
            path = obtain(f"{prefix}/validation/{step:06d}.json", complete)
            if not path:
                break
            if json.loads(path.read_bytes())["step"] != step:
                raise ValueError("Incorrect validation step")
        if final and complete and not tuning and arm!="Fork":
            path = obtain(prefix+"/sealed/test.json", True)
            evaluation = json.loads(path.read_bytes())
            if (evaluation["checkpoint_id"] != endpoint["checkpoint_id"] or evaluation["step"] != end
                    or len(evaluation["rows"]) != 256):
                raise ValueError("Sealed endpoint does not match the completed checkpoint")
            if not sorting:
                obtain(prefix+"/sealed/test.jsonl", True)
    if complete:
        write_once(delivery, canonical({"job":job,"lane":lane,"manifest_key":mk,"files":hashes,
                                       "terminal_collection":final}))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--collect-results", action="store_true", help="only collect report inputs")
    p.add_argument("--final", action="store_true", help="permit sealed results after the entire queue ends")
    args=p.parse_args()
    root=args.root.resolve()
    config=root/"relay.json"
    if not config.exists():
        return
    cfg=json.loads(config.read_bytes())
    if any(v["kind"]=="modal" for v in cfg["lanes"].values()) and importlib.util.find_spec("modal") is None:
        exe=shutil.which("modal")
        if not exe:
            raise RuntimeError("Modal CLI and SDK are unavailable")
        python=Path(exe).open().readline().strip().removeprefix("#!")
        subprocess.run([python, "-m", "scripts.lag_ops_relay", *sys.argv[1:]],cwd=REPO,check=True)
        return
    with (root/"relay.lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        runner = Relay(root,cfg)
        if args.final and not args.collect_results:
            p.error("--final requires --collect-results")
        if not args.collect_results:
            runner.tick()
        collect_results(runner,args.final)


if __name__=="__main__":
    main()
