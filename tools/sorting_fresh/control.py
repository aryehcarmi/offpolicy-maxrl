"""The additional sorting requests share the existing worker and training settings."""
import hashlib
import json
import math
from datetime import datetime, timedelta

SEEDS = (201, 202, 203)
ARMS = ("C", "Fresh", "SNIS", "M-match", "Oracle-match", "Oracle-shuffle")
STEPS = (0, 16, 32, 48, 64)
LABEL = "added Dec 7, exploratory"
SERIES = "Fresh 1e-6"
RATES = {"C": 1e-6, "SNIS": 1e-6, "Fresh": 1e-6}
ROOT = "sorting-fresh-1e-6"
QUEUE = f"artifacts/inputs/{ROOT}/queue.json"
OUTPUTS = f"artifacts/outputs/{ROOT}"
LOCAL_QUEUE = f"controller/{ROOT}.json"


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


RATE_KEY = f"exploratory/{ROOT}/rates-{digest(RATES)}.json"


def job_id(seed):
    return f"sort-{seed}-Fresh-1e-6"


def manifest_for(original, seed):
    if (original["arm"], original["seed"], original["task"], original["lr"]) != ("Fresh", seed, "sorting", None):
        raise ValueError("Unexpected source Fresh manifest")
    if seed not in SEEDS or set(original["inputs"]) != {"calibration", "tuning"}:
        raise ValueError("Unexpected Fresh seed or inputs")
    return {**original, "inputs": {**original["inputs"], "rates": "/countdown/lag-window-v1/" + RATE_KEY}}


def queue_for(plan, registration):
    if plan["lane"] != "m3" or registration["lane"] != "m3" or plan["code_sha256"] != registration["code_sha256"]:
        raise ValueError("Sorting lane or worker release mismatch")
    parents = {f"sort-{seed}-{arm}" for seed in (204, 205) for arm in ARMS}
    if len(set(plan["order"]) & parents) != 12:
        raise ValueError("Both six-arm blocks must already be in the primary queue")
    requests = []
    for seed in SEEDS:
        job = f"sort-{seed}-Fresh"
        source = plan["requests"][job]
        if source["job"] != job or source["attempt"] != 1 or source["code_sha256"] != plan["code_sha256"]:
            raise ValueError("Unexpected primary request")
        requests.append({**source, "job": job_id(seed), "manifest": manifest_for(source["manifest"], seed)})
    return dict(label=LABEL, lane="m3", account_fingerprint=registration["account_fingerprint"],
                rates=RATES, updates=64, requests=requests,
                after_complete={k: digest(plan["requests"][k]["manifest"]) for k in sorted(parents)})


def completed_parents(queue, status):
    done = set()
    if status["lane"] != queue["lane"]:
        raise ValueError("Wrong lane status")
    for name, identity in queue["after_complete"].items():
        row = status["jobs"].get(name)
        if not row or row["state"]["status"] != "complete":
            continue
        req = row["request"]
        receipt = row["state"]["attempts"][-1]
        if (req["job"] != name or digest(req["manifest"]) != identity or receipt["status"] != "complete"
                or receipt["request_sha256"] != digest(req)):
            raise ValueError(f"Completion receipt differs from the protected run {name}")
        done.add(name)
    return done


def launch_capacity(plan, reg, status, claims, receipts, requests, now):
    if reg["status"] != "verified" or reg["code_sha256"] != plan["code_sha256"]:
        return 0
    active = sum(r["state"]["status"] in ("submitting", "submitted", "running") for r in status["jobs"].values())
    slots = min(reg["slots"], plan["slots"]) - active - len(claims.keys() - receipts.keys())
    prices = [r["hourly_usd"] for r in requests]
    if any(p != reg["hourly_usd"] or not math.isfinite(p) or p <= 0 for p in prices):
        raise ValueError("Unexpected worker price")
    spent = sum(r["state"].get("accounted_usd", 0) for r in status["jobs"].values())
    extra = sum(r["estimated_usd"] for r in receipts.values())
    reserved = sum(r["timeout_seconds"] * r["hourly_usd"] / 3600 for r in requests if r["job"] not in receipts)
    billing = status["billing"]
    if billing.get("metered_usd") is None:
        return 0
    cap = min(plan["credit_cap_usd"], reg["credit_cap_usd"])
    external = max(plan["external_commitment_usd"], reg["external_commitment_usd"])
    if max(spent + extra, billing["metered_usd"]) + external + reserved > cap:
        return 0
    if any(now + timedelta(seconds=r["timeout_seconds"]) > datetime.fromisoformat(r["finish_by"])
           for r in requests if r["job"] not in claims):
        return 0
    return max(0, slots)
