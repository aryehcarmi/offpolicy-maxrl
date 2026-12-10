from datetime import timedelta

import pytest

from maxrl import lag_ops as ops


def prior_queue(root):
    existing = ops.graph("late", sorting=3)
    # In the actual freeze the sorting lane was authorized with a separate capacity addition.
    baseline = [j for j in existing if j.lane not in {"m3", "a2", "a3"}]
    selected = {"at": ops.NOON.isoformat(), "mode": "late", "jobs": [j.record() for j in baseline]}
    ops.write_json(root / "selected.json", selected)
    for lane in ("m3", "a3"):
        ops.write_json(root / "capacity-additions" / (lane + ".json"), {
            "lane": lane, "selection_sha256": ops.payload_hash(selected), "verified_at": ops.NOON.isoformat(),
            "jobs": [j.record() for j in existing if j.lane == lane],
        })
    ops.write_json(root / "aws-backfill.json", {
        "selection_sha256": ops.payload_hash(selected), "from_lane": "a2", "to_lane": "a1",
        "jobs": list(ops.AWS_BACKFILL_JOBS),
    })
    return selected


def test_release_appends_both_blocks_and_preserves_prior_queue(tmp_path):
    frozen = prior_queue(tmp_path)
    original = ops.effective_selection(tmp_path, frozen)
    local_files = {p: p.read_bytes() for p in tmp_path.rglob("*.json")}
    prior = [j["id"] for j in original["jobs"] if j["lane"] == "m3"]
    receipt = ops.sorting_extension_receipt(tmp_path, frozen, "a" * 64)
    assert receipt["prior_order"] == prior and len(prior) == 28
    assert receipt["finish_by"] == "2026-12-08T22:00:00-05:00"
    extension_path = tmp_path / "sorting-extension-m3.json"
    ops.write_json(extension_path, receipt)
    effective = ops.effective_selection(tmp_path, frozen)
    earlier, extension = effective["jobs"][:-12], effective["jobs"][-12:]
    assert earlier == original["jobs"]
    assert [(j["id"], j["lane"]) for j in earlier if j["id"] in ops.AWS_BACKFILL_JOBS] == [
        ("cd-103-F32", "a1"), ("cd-103-R2", "a1")]
    assert [r["id"] for r in extension] == [
        f"sort-{seed}-{arm}" for seed in (204,205)
        for arm in ("C", "Fresh", "SNIS", "M-match", "Oracle-match", "Oracle-shuffle")]
    assert all(row["lane"] == "m3" and row["finish_after"] == prior for row in extension)
    assert ops.effective_selection(tmp_path, frozen) == effective
    assert all(path.read_bytes() == saved for path, saved in local_files.items())

    for changes in ({"jobs":receipt["jobs"][:6]}, {"prior_order":prior[:-1]}, {"finish_by":ops.CUTOFF.isoformat()},
                    {"selection_sha256":"b"*64}, {"lane":"a3"}, {"prior_plan_sha256":"bad"}):
        ops.write_json(extension_path, {**receipt, **changes})
        with pytest.raises(ValueError):
            ops.effective_selection(tmp_path, frozen)


def test_protected_completion_barrier_and_budget(tmp_path):
    frozen = prior_queue(tmp_path)
    prior = [ops.Job(**row) for row in ops.effective_selection(tmp_path, frozen)["jobs"]]
    receipt = ops.sorting_extension_receipt(tmp_path, frozen, "f" * 64)
    ops.write_json(tmp_path / "sorting-extension-m3.json", receipt)
    all_jobs = [ops.Job(**row) for row in ops.effective_selection(tmp_path, frozen)["jobs"]]
    new = all_jobs[-12:]
    now = ops.NOON + timedelta(hours=4)
    lanes = {k: dict(slots=3, hourly_usd=1, credit_cap_usd=ops.CAPS[k]) for k in ops.LANES}
    states = {j.id: {"status":"complete","lane":j.lane} for j in prior}
    last = "sort-203-C"
    end = now + timedelta(hours=1)
    # Publication can still be in progress after a usable Count schedule exists.
    states[last] = {"status":"running","lane":"m3","heartbeat":{"schedule_ready":True},"reserved_until":end.isoformat()}
    before = ops.forecast(prior, lanes, states, now)
    after = ops.forecast(all_jobs, lanes, states, now)
    assert all(before["spans"][k] == after["spans"][k] for k in before["spans"])
    assert ops.dependency_ready(last, states)
    assert min(after["spans"][j.id][0] for j in new) == end
    assert not any(ops.readiness(j, states, lanes, now) for j in new)
    assert all(j.deadline == ops.PREFERRED for j in new) and all(j.deadline == ops.CUTOFF for j in prior)
    lanes["m3"]["credit_cap_usd"] = 2
    restricted = ops.forecast(all_jobs, lanes, states, now)
    assert restricted["reserved_usd"] == before["reserved_usd"]
    assert all(restricted["spans"][j.id] == (None, None) for j in new)
    assert restricted["spans"][last] == (now, end)
    lanes["m3"]["credit_cap_usd"] = ops.CAPS["m3"]
    states[last]["status"] = "failed"
    failed = ops.forecast(all_jobs, lanes, states, now)
    assert all(failed["spans"][j.id] == (None, None) for j in new)
    states[last]["status"] = "complete"
    assert ops.readiness(new[0], states, lanes, now)


def test_reject_extension_without_complete_predecessor_allocation(tmp_path):
    selected = {"mode":"late","at":ops.NOON.isoformat(),"jobs":[]}
    with pytest.raises(ValueError, match="earlier assignments"):
        ops.sorting_extension_receipt(tmp_path, selected, "a"*64)
