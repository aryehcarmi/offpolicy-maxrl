"""Publish frozen input handoffs and relay worker artifacts through private lane stores."""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from scripts.lag_ops_relay import (
    Disk,
    ModalVolume,
    S3,
    Relay,
    canonical,
    collect_job,
    key_path,
    sha,
    write_once,
)


def _digest(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Expected a SHA-256 digest")
    return value


def _json(path):
    return json.loads(path.read_bytes())


def _manifest_hash(spec):
    return hashlib.sha256(canonical(spec).rstrip(b"\n")).hexdigest()


def _lane_job(key):
    if not re.fullmatch(r"(cd-10[1-5]-[A-Za-z0-9-]+|sort-[A-Za-z0-9-]+)", key):
        raise ValueError("Unrecognized job name")
    return key


def _jobs_key(key):
    parts = Path(key_path(key)).parts
    if len(parts) >= 3 and parts[0] == "jobs":
        return _lane_job(parts[1])
    if len(parts) == 4 and parts[0] == "control" and parts[2] in ("1", "2") and parts[3] == "receipt.json":
        return _lane_job(parts[1])
    raise ValueError("Unrecognized returned artifact")


def _proof(key):
    return "artifacts/outputs/sha256/" + hashlib.sha256(key.encode()).hexdigest() + ".json"


class ExchangeEndpoint:
    """Hub-side Relay destination. Remote workers only write their own result namespace."""

    def __init__(self, cfg, lane):
        from scripts.lag_portable_store import Store

        self.store = Store(cfg.get("store", cfg))
        self.lane = lane

    def upload(self, key, path, expected):
        _digest(expected)
        if key.startswith("ready/"):
            record = _json(path)
            if record["lane"] != self.lane or key != f"ready/{self.lane}/{_lane_job(record['job'])}.json":
                raise ValueError("Handoff was addressed to a different lane")
            self.store.write_json("artifacts/inputs/" + key, record)
            return
        self.store.common().put_file("objects/" + expected, path, expected)

    def download(self, key, out):
        job = _jobs_key(key)
        proof = self.store.read_json(_proof(key))
        if (proof["lane"], proof["job"], proof["key"]) != (self.lane, job, key):
            raise ValueError("Returned file has the wrong lane, job or path")
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "file"
            self.store.get_file("artifacts/outputs/" + key, f, _digest(proof["sha256"]))
            with f.open("rb") as source:
                shutil.copyfileobj(source, out, 1 << 20)


def setup_files(workspace, repo):
    split = repo / "data/manifest.json"
    hashes = {
        "data/manifest.json": sha(split),
        "panels/countdown-final.json": sha(workspace / "panels/countdown-final.json"),
    }
    pinned = "abdb27fbeeefdae2c9f6cce441811af401e07937f9b6bd4693f8a5cabb556186"
    if hashes["data/manifest.json"] != pinned:
        raise ValueError("Unexpected historical split")
    for row in _json(split)["panels"].values():
        hashes["data/" + key_path(row["file"])] = _digest(row["sha256"])
    return hashes


def publish_setup(runner, lane):
    from scripts.lag_ops_relay import REPO

    endpoint = runner.targets[lane]
    files = setup_files(runner.workspace, REPO)
    key = hashlib.sha256(canonical(runner.cfg["lanes"][lane])).hexdigest()
    mark = runner.root / "relay-stage" / key / "setup.json"
    record = {"version": 1, "lane": lane, "files": files}
    if mark.exists():
        if _json(mark) != record:
            raise ValueError("Frozen setup changed")
        return
    for path, expected in files.items():
        source = runner.path(path)
        if sha(source) != expected:
            raise ValueError(f"Source changed: {path}")
        endpoint.upload(path, source, expected)
    endpoint.store.write_json("artifacts/inputs/setup.json", record)
    write_once(mark, canonical(record))


def allowed_input(job, spec, key):
    parts = Path(key_path(key)).parts
    if parts[0] == "data" and len(parts) == 2:
        return parts[1].endswith((".jsonl", ".json"))
    if key == "panels/countdown-final.json":
        return True
    if spec["task"] == "countdown":
        if parts[0] in ("banks", "source") and len(parts) > 2:
            return parts[1] == str(spec["seed"])
        if parts[0] == "jobs" and len(parts) > 2:
            return (
                parts[1] in {f"cd-{spec['seed']}-{arm}" for arm in ("Fork", "C", "F32")}
                and "sealed" not in parts
            )
    return False


def native_endpoint(cfg):
    if cfg["kind"] == "disk":
        return Disk(cfg)
    if cfg["kind"] == "modal":
        return ModalVolume(cfg)
    if cfg["kind"] == "s3":
        return S3(cfg)
    raise ValueError("Recipient needs its own native disk, S3 or Modal endpoint")


class Recipient:
    def __init__(self, config, lane):
        from scripts.lag_portable_store import Store

        self.root = Path(config).resolve().parent
        settings = _json(Path(config))
        if lane not in settings["lanes"] or lane not in {"a2", "a3", "m3"}:
            raise ValueError("This kit does not supervise the requested lane")
        self.lane = lane
        self.store = Store(settings["stores"][lane])
        self.workspace = self.root.parent
        self.work = self.workspace / "transfer-cache" / lane

    def manifest(self, job):
        return _json(self.workspace / "manifests" / (_lane_job(job) + ".json"))

    def native(self):
        return native_endpoint(_json(self.root / "relay.json")["lanes"][self.lane])

    def object(self, expected):
        expected = _digest(expected)
        dest = self.workspace / "transfer-cache" / "objects" / expected
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            self.store.common().get_file("objects/" + expected, dest, expected)
        if sha(dest) != expected:
            raise ValueError(f"Cached object digest mismatch: {expected}")
        return dest

    def install_setup(self):
        rec = self.store.read_json("artifacts/inputs/setup.json")
        if rec["version"] != 1 or rec["lane"] != self.lane:
            raise ValueError("Setup addressed to another lane")
        files = rec["files"]
        if (
            "panels/countdown-final.json" not in files
            or files.get("data/manifest.json")
            != "abdb27fbeeefdae2c9f6cce441811af401e07937f9b6bd4693f8a5cabb556186"
        ):
            raise ValueError("Unrecognized study setup")
        for key, expected in files.items():
            if not allowed_input("", {"task": "setup"}, key):
                raise ValueError("Unexpected setup artifact")
            self._link_local(self.object(expected), self.workspace / key, expected)
        split = _json(self.workspace / "data/manifest.json")
        if any(files.get("data/" + row["file"]) != row["sha256"] for row in split["panels"].values()):
            raise ValueError("Incomplete dataset installation")
        write_once(self.work / "setup.json", canonical(rec))
        return True

    @staticmethod
    def _link_local(src, target, expected):
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if sha(target) != expected:
                raise ValueError(f"Conflicting immutable artifact {target}")
            return
        try:
            os.link(src, target)
        except FileExistsError:
            if sha(target) != expected:
                raise ValueError(f"Conflicting immutable artifact {target}")

    def _native_file(self, native, key):
        dest = self.work / "native" / key_path(key)
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f:
                temp = Path(f.name)
                try:
                    native.download(key, f)
                    f.flush()
                    os.link(temp, dest)
                finally:
                    temp.unlink(missing_ok=True)
        return dest

    def _f32_files(self, native, job):
        prefix = "jobs/" + job
        spec = self.manifest(job)
        if _json(self._native_file(native, prefix + "/manifest.json")) != spec:
            raise ValueError("Unrelated F32 continuation manifest")
        files = {}

        def add(suffix):
            key = prefix + "/" + suffix
            path = self._native_file(native, key)
            files[key] = sha(path)
            return _json(path)

        add("manifest.json")
        try:
            final = add("continuation-ready.json")
        except FileNotFoundError:
            final = add("complete.json")
        mk = _manifest_hash(spec)
        if final["manifest_key"] != mk or final["step"] != 32:
            raise ValueError("Incorrect F32 endpoint")
        for step in range(1, 33):
            rec = add(f"steps/{step:06d}/metrics.json")
            if rec["step"] != step or rec["manifest_key"] != mk:
                raise ValueError("Invalid F32 history")
        base = "steps/000032/checkpoint"
        inventory = add(base + "-sha256.json")
        if not any(k.endswith((".safetensors", ".bin")) for k in inventory):
            raise ValueError("Missing F32 weights")
        for name, expected in inventory.items():
            key = prefix + "/" + base + "/" + key_path(name)
            files[key] = _digest(expected)
        marker = add(base + "/maxrl_checkpoint.json")
        if files[prefix + "/" + base + "/maxrl_checkpoint.json"] != inventory.get("maxrl_checkpoint.json"):
            raise ValueError("F32 checkpoint metadata failed verification")
        if (
            marker["checkpoint_id"] != rec["checkpoint_id"]
            or marker["checkpoint_id"] != final["checkpoint_id"]
        ):
            raise ValueError("F32 weight identity differs from its endpoint")
        return files

    def _handoff(self, job, spec, native):
        def read(which):
            rec = self.store.read_json(f"artifacts/inputs/ready/{self.lane}/{which}.json")
            if (rec["lane"], rec["job"], rec["seed"], rec["manifest_sha256"]) != (
                self.lane,
                which,
                spec["seed"],
                _manifest_hash(self.manifest(which)),
            ):
                raise ValueError("Handoff does not match the frozen job")
            return rec

        try:
            return read(job), {}
        except FileNotFoundError:
            if spec["arm"] not in ("F160", "Refresh-once"):
                raise
            parent = f"cd-{spec['seed']}-F32"
            rec = read(parent)
            # F160 can continue locally when the hub is offline. Its F32 checkpoint
            # already lives on this lane; a different seed can never fill this slot.
            own = self._f32_files(native, parent) if spec["arm"] == "F160" else {}
            return {**rec, "job": job, "manifest_sha256": _manifest_hash(spec)}, own

    def install(self, job):
        if job == "setup":
            return self.install_setup()
        spec = self.manifest(job)
        native = self.native()
        if spec["task"] == "sorting":
            # All sorting dependencies share m3's Volume. Recalibration and tuning
            # are avoided by the local job prerequisites in the frozen plan.
            if self.lane != "m3":
                raise ValueError("Sorting assigned outside m3")
            return True
        cfg = _json(self.root / "relay.json")["lanes"][self.lane]
        target = hashlib.sha256(canonical(cfg)).hexdigest()
        ready = self.work / "installed" / target / (job + ".json")
        if ready.exists():
            if _json(ready)["manifest_sha256"] != _manifest_hash(spec):
                raise ValueError("Previously installed a different manifest")
            return True
        rec, already = self._handoff(job, spec, native)
        files = dict(rec["files"])
        files.update(already)
        if "panels/countdown-final.json" not in files or "data/manifest.json" not in files:
            raise ValueError("Incomplete Countdown handoff")
        required = spec["inputs"]
        for name in ("source_run", "parent_validation"):
            if name in required:
                rel = Path(required[name]).relative_to("/countdown/lag-window-v1").as_posix()
                if rel not in files:
                    raise ValueError(f"Handoff missing {name}")
        for key, expected in files.items():
            if not allowed_input(job, spec, key):
                raise ValueError(f"Out-of-scope input for {job}: {key}")
            _digest(expected)
            if key in already:
                continue
            stamp = self.work / "installed" / target / "files" / hashlib.sha256(key.encode()).hexdigest()
            if stamp.exists():
                if stamp.read_text() != expected:
                    raise ValueError(f"Previously installed a different {key}")
            else:
                native.upload(key, self.object(expected), expected)
                write_once(stamp, expected.encode())
        merged = {**rec, "files": files}
        # The worker reads this receipt on every fresh EC2 instance.
        payload = self.work / "payloads" / target / (job + ".json")
        write_once(payload, canonical(merged))
        native.upload(f"ready/{self.lane}/{job}.json", payload, sha(payload))
        write_once(ready, canonical(merged))
        return True

    def _publish(self, job, key, path, expected=None):
        if _jobs_key(key) != job:
            raise ValueError("Mismatched returned job")
        expected = _digest(expected or sha(path))
        stamp = self.work / "returned" / hashlib.sha256(key.encode()).hexdigest()
        if stamp.exists():
            if stamp.read_text() != expected:
                raise ValueError(f"Previously returned a different {key}")
            return
        self.store.put_file("artifacts/outputs/" + key, path, expected)
        self.store.write_json(_proof(key), {"lane": self.lane, "job": job, "key": key, "sha256": expected})
        write_once(stamp, expected.encode())

    def export(self, job, final):
        spec = self.manifest(job)
        if final:
            marker = self.store.read_json("control/terminal.json")
            if marker.get("terminal") is not True or marker.get("lane") != self.lane:
                raise ValueError("Final export requires the hub's terminal release for this lane")
            plan = self.store.read_json("control/plan.json")
            if _digest(marker["plan_sha256"]) != _manifest_hash(plan):
                raise ValueError("Terminal release does not match the signed-in lane's frozen plan")
        native = self.native()
        endpoint = "jobs/" + job + "/complete.json"
        try:
            rec = _json(self._native_file(native, endpoint))
            complete = rec["manifest_key"] == _manifest_hash(spec)
            if not complete:
                raise ValueError("Wrong completed job")
        except FileNotFoundError:
            complete = False
        # collect_job reads the exact existing evaluation format and skips sealed
        # objects whenever final=False. The dispatcher only receives status.
        view = object.__new__(Relay)
        view.root = self.root
        view.workspace = self.workspace
        view.targets = {self.lane: native}
        attempts = []
        for n in (1, 2):
            key = f"control/{job}/{n}/receipt.json"
            try:
                path = self._native_file(native, key)
            except FileNotFoundError:
                continue
            record = _json(path)
            if record["attempt"] != n or record["job"] != job:
                raise ValueError("Wrong attempt receipt")
            attempts.append(record)
            self._publish(job, key, path)
        state = {"lane": self.lane, "status": "complete" if complete else "running", "attempts": attempts}
        collect_job(view, job, state, final)
        # Publish an F32 checkpoint as soon as its 32nd update is durable. The
        # hub can stage it for the prescribed sibling even if evaluation continues.
        if spec["arm"] == "F32":
            try:
                history = self._f32_files(native, job)
            except FileNotFoundError:
                if complete:
                    raise
            else:
                for key, expected in history.items():
                    self._publish(job, key, self._native_file(native, key), expected)
        if spec["arm"] == "C":
            key = f"jobs/{job}/schedule-ready.json"
            try:
                file = self._native_file(native, key)
            except FileNotFoundError:
                pass
            else:
                self._publish(job, key, file)
        directory = self.workspace / "jobs" / job
        public = []
        for sub in (
            "manifest.json",
            "hardware.json",
            "calibration.json",
            "validation/*.json",
            "steps/*/metrics.json",
        ):
            public.extend(directory.glob(sub))
        if final and complete:
            public.extend((directory / "sealed").glob("test.json*"))
        if complete:
            public.append(directory / "complete.json")
        for path in public:
            if path.is_file():
                self._publish(job, path.relative_to(self.workspace).as_posix(), path)


def publish_analysis(root):
    from scripts.lag_ops_relay import REPO, can_unseal, transport_endpoint
    from scripts.lag_portable_store import Store

    root = Path(root).resolve()
    relay = _json(root / "relay.json")
    target = transport_endpoint(relay, "a3") if "a3" in relay["lanes"] else {}
    if target.get("kind") != "exchange":
        return
    states = _json(root / "state.json")
    if not can_unseal(root, states):
        raise ValueError("Final analysis inputs require a terminal frozen study plan")
    workspace = root.parent
    provenance = _json(workspace / "paper/provenance.json")
    if provenance.get("sealed_endpoints_read") is not True:
        raise ValueError("The paper must be regenerated from the final endpoint collection")
    historical = REPO / "results/matrix/metrics.csv"
    if sha(historical) != provenance.get("metrics_csv_sha256"):
        raise ValueError("Historical metrics differ from final analysis provenance")
    from maxrl.lag_ops import effective_selection

    plan_sha = _manifest_hash(effective_selection(root, _json(root / "selected.json")))
    cached = workspace / "portable-analysis-release" / plan_sha
    if not cached.exists():
        cached.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cached.parent) as tmp:
            stage = Path(tmp) / "bundle"
            stage.mkdir()
            paths = [(historical, "historical/metrics.csv")]
            paths.extend(
                (p, "paper/" + p.relative_to(workspace / "paper").as_posix())
                for p in (workspace / "paper").rglob("*")
                if p.is_file()
            )
            for job in states:
                if job == "smoke":
                    continue
                _lane_job(job)
                proofs = {}
                if states[job]["status"] == "complete":
                    receipt = _json(workspace / "result-receipts" / (job + ".final.json"))
                    if (
                        receipt["job"] != job
                        or receipt["lane"] != states[job]["lane"]
                        or receipt["terminal_collection"] is not True
                    ):
                        raise ValueError(f"Missing verified terminal collection for {job}")
                    proofs = receipt["files"]
                folder = workspace / "jobs" / job
                for glob in (
                    "complete.json",
                    "hardware.json",
                    "validation/*.json",
                    "steps/*/metrics.json",
                    "sealed/test.json",
                    "calibration.json",
                ):
                    for path in folder.glob(glob):
                        if path.is_file():
                            rel = path.relative_to(workspace).as_posix()
                            if states[job]["status"] == "complete" and sha(path) != proofs.get(rel):
                                raise ValueError(
                                    f"Final analysis input differs from terminal collection: {rel}"
                                )
                            paths.append((path, rel))
            for source, rel in paths:
                if source.is_symlink() or not source.is_file():
                    raise ValueError(f"Invalid report source: {rel}")
                dest = stage / key_path(rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
            # Keep account measurements for reproducibility without exporting
            # controller paths, profile names, credentials or operational requests.
            safe_state = {}
            for job, rec in states.items():
                keys = ("attempt", "lane", "status")
                safe_state[job] = {k: rec[k] for k in keys if k in rec}
                safe_state[job].setdefault("attempt", 0)
                safe_state[job]["attempts"] = [
                    {
                        k: r[k]
                        for k in (
                            "attempt",
                            "error",
                            "estimated_usd",
                            "finished_at",
                            "gpu_hours",
                            "hardware",
                            "hourly_usd",
                            "job",
                            "request_sha256",
                            "started_at",
                            "status",
                        )
                        if k in r
                    }
                    for r in rec.get("attempts", [])
                ]
            write_once(stage / "controller/state.json", canonical(safe_state))
            write_once(
                stage / "controller/config.json",
                canonical({"base_commit": _json(root / "config.json")["base_commit"]}),
            )
            billing = _json(root / "billing.json") if (root / "billing.json").is_file() else {}
            write_once(
                stage / "controller/billing.json",
                canonical(
                    {
                        "accounts": {
                            k: {
                                f: v
                                for f, v in d.items()
                                if f in ("as_of", "source", "status", "metered_usd", "matched_lines")
                            }
                            for k, d in billing.get("accounts", {}).items()
                        }
                    }
                ),
            )
            write_once(
                stage / "release.json", canonical({"lane": "a3", "terminal": True, "plan_sha256": plan_sha})
            )
            try:
                stage.rename(cached)
            except OSError:
                if not cached.is_dir():
                    raise
    store = Store(target.get("store", target))
    manifest = store.put_tree("artifacts/inputs/analysis", cached)
    release = {**_json(cached / "release.json"), "tree_sha256": _manifest_hash(manifest)}
    store.write_json("artifacts/inputs/analysis-release.json", release)
    return release


def fetch_analysis(config, lane, out):
    if lane != "a3":
        raise ValueError("Final analysis bundle is addressed to a3")
    recipient = Recipient(config, lane)
    release = recipient.store.read_json("artifacts/inputs/analysis-release.json")
    if release.get("lane") != lane or release.get("terminal") is not True:
        raise ValueError("Analysis release is not terminal")
    _digest(release["plan_sha256"])
    manifest = recipient.store.read_json("artifacts/inputs/analysis/manifest.json")
    if _digest(release["tree_sha256"]) != _manifest_hash(manifest):
        raise ValueError("Analysis tree differs from the terminal release")
    recipient.store.get_tree("artifacts/inputs/analysis", out)
    if _json(Path(out) / "release.json") != {k: release[k] for k in ("lane", "terminal", "plan_sha256")}:
        raise ValueError("Downloaded a different final study plan")
    return release


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["recipient", "publish-analysis", "fetch-analysis", "publish-setup"])
    p.add_argument("--root", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--lane")
    p.add_argument("--job")
    p.add_argument("--direction", choices=["install", "export"])
    p.add_argument("--final", action="store_true")
    a = p.parse_args()
    if a.action in ("publish-analysis", "publish-setup"):
        if not a.root:
            p.error("--root is required")
        if a.action == "publish-analysis":
            publish_analysis(a.root)
        else:
            cfg = _json(a.root / "relay.json")
            isolated = {**cfg, "lanes": {k: v for k, v in cfg["lanes"].items() if v["kind"] == "exchange"}}
            runner = Relay(a.root, isolated)
            for lane in isolated["lanes"]:
                publish_setup(runner, lane)
        return
    if not a.config or not a.lane:
        p.error("--config and --lane are required")
    if a.action == "fetch-analysis":
        if not a.out:
            p.error("--out is required")
        fetch_analysis(a.config, a.lane, a.out)
        return
    if not a.job or not a.direction:
        p.error("--job and --direction are required")
    config = a.config.resolve()
    relay = config.parent / "relay.json"
    if a.job != "setup" and relay.exists():
        cfg = _json(relay)["lanes"].get(a.lane, {})
        if cfg.get("kind") == "modal" and not importlib.util.find_spec("modal"):
            sdk = shutil.which("modal")
            if not sdk:
                raise RuntimeError("Modal CLI is unavailable for the native worker")
            with open(sdk) as f:
                interpreter = f.readline().strip().removeprefix("#!")
            result = subprocess.run(
                [interpreter, "-m", "scripts.lag_portable_artifacts", *sys.argv[1:]],
                cwd=Path(__file__).resolve().parents[1],
            )
            sys.exit(result.returncode)
    recipient = Recipient(config, a.lane)
    recipient.work.mkdir(parents=True, exist_ok=True)
    job = "setup" if a.job == "setup" else _lane_job(a.job)
    with (recipient.work / (job + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if a.direction == "install":
            try:
                recipient.install(job)
            except FileNotFoundError:
                sys.exit(75)
        else:
            recipient.export(job, a.final)


if __name__ == "__main__":
    main()
