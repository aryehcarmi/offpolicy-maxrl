import pytest
from scripts.lag_tuning_grid import METHODS, RATES, UPDATES, tuning_grid


def test_validation_grid_uses_only_three_endpoints_per_cell():
    rows = [dict(split="validation", stage="tune", seed="17", experiment="controlled_matrix",
                 method=m.lower(), learning_rate=str(r), training_step=str(s),
                 measurement_status="complete", **{"pass@1": str(v)})
            for m in METHODS for r in RATES for s, v in zip(UPDATES, (.2, .3, .7), strict=True)]
    unrelated = [dict(rows[0], **{key: value, "pass@1": "unreadable"})
                 for key, value in (("split", "test"), ("seed", "101"), ("stage", "screen"), ("training_step", "48"))]
    grid = tuning_grid(rows + unrelated)
    assert len(grid) == 20
    assert all(row["mean_validation_pass1"] == pytest.approx(.4) for row in grid)
    with pytest.raises(ValueError, match="Missing"):
        tuning_grid(rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        tuning_grid(rows + [rows[0]])


def test_exploratory_points_require_three_actual_validation_scores_and_correct_binding():
    from scripts.lag_tuning_grid import EXPLORATORY, exploratory_points
    job, (rate, _) = next(iter(EXPLORATORY.items()))
    row = dict(job=job, method="count", seed=17, lr=rate, status="running", validation={"64":.29,"80":.32})
    summary = {"runs":{job:row}}
    points = exploratory_points(summary)
    assert all(p[3] is None for p in points) and points[0][1] != points[1][1]
    row["validation"]["96"] = .33
    assert exploratory_points(summary)[0][3] == pytest.approx((.29 + .32 + .33) / 3)
    row["seed"] = 101
    with pytest.raises(ValueError, match="registered"):
        exploratory_points(summary)


def test_collector_binds_claim_and_preserves_real_updates_on_terminal_failure():
    from scripts import lag_exploratory_report as r
    import json
    job, (lr, _) = next(iter(r.EXPLORATORY.items()))
    base = r.new_row(job, lr)
    receipt = {k:base[k] for k in ("job","lr","source_commit","method","seed")}
    receipt.update(profile=r.PROFILE, workspace="aryehcarmi", app=r.APP, volume=r.APP, call_id="fc-unit", tooling_sha256="abc")
    lines = lambda docs: b"".join(json.dumps(x).encode() + b"\n" for x in docs)
    config = {"method":"count","seed":17,"lr":None}
    diagnostic = dict(step=1, learning_rate=lr, gradient_norm=2, requested_displacement=2*lr,
                      realized_displacement=1.9*lr, successful_responses=0, largest_successful_log_weight=None,
                      largest_successful_weight=None)
    files = {
        f"claims/{job}.json": json.dumps(receipt).encode(),
        f"{job}/status.json": json.dumps({**receipt, "status":"failed"}).encode(),
        f"{job}/output/run.json": json.dumps({"config":{**config,"lr":lr}, "manifest_sha256":r.SPLIT_SHA}).encode(),
        f"{job}/output/metrics.jsonl": lines([{"split":"validation","step":0,"pass@1":.12},
                                             {"split":"train","step":1,"successful_weights":None,"gradient_norm":2}]),
        f"{job}/output/step-length.jsonl": lines([diagnostic]) + b'{"step":2',
        f"{job}/output/failure.json": json.dumps(dict(type="FloatingPointError",phase="training_update",
                                                      target_step=2,message="nonfinite")).encode(),
    }
    class Volume:
        def read_file(self, key):
            if key not in files:
                raise FileNotFoundError(key)
            return [files[key]]
    actual = r.observe(Volume(), receipt, base, {}, config, lambda _: "FAILURE")
    assert actual["status"] == "failed" and actual["failure"]["target_step"] == 2
    assert len(actual["updates"]) == 1 and actual["updates"][0]["weight_status"] == "no successful responses"
    assert actual["updates"][0]["realized_step_length"] == pytest.approx(1.9*lr)
    from scripts.lag_tuning_grid import exploratory_points
    assert exploratory_points({"runs":{job:actual}})[0][-1] is None
    files[f"claims/{job}.json"] = json.dumps({**receipt, "call_id":"fc-other"}).encode()
    with pytest.raises(ValueError, match="call_id"):
        r.observe(Volume(), receipt, r.new_row(job, lr), {}, config)


def test_collector_requires_all_96_measured_updates_and_actual_validation_for_success():
    import json
    from scripts import lag_exploratory_report as r
    job, (lr, _) = next(iter(r.EXPLORATORY.items()))
    def base():
        return r.new_row(job, lr)
    receipt = {k:base()[k] for k in ("job","lr","source_commit","method","seed")}
    receipt.update(profile=r.PROFILE, workspace="aryehcarmi", app=r.APP, volume=r.APP, call_id="fc-unit", tooling_sha256="test")
    def jsonl(records):
        return b"".join(json.dumps(i).encode() + b"\n" for i in records)
    diag = [dict(step=i, learning_rate=lr, gradient_norm=2, requested_displacement=2*lr,
                 realized_displacement=lr, successful_responses=1, largest_successful_log_weight=0.,
                 largest_successful_weight=1.) for i in range(1,97)]
    validation = [dict(split="validation",step=i,**{"pass@1":.25}) for i in range(0,97,16)]
    train = [dict(split="train",step=i,gradient_norm=2,successful_weights={"max":{"log_weight":0.}}) for i in range(1,97)]
    files = {
        f"claims/{job}.json":json.dumps(receipt).encode(),
        f"{job}/status.json":json.dumps({**receipt,"status":"complete"}).encode(),
        f"{job}/output/run.json":json.dumps({"config":{"lr":lr}, "manifest_sha256":r.SPLIT_SHA}).encode(),
        f"{job}/output/metrics.jsonl":jsonl(validation+train),
        f"{job}/output/step-length.jsonl":jsonl(diag[:-1]),
    }
    class Volume:
        def read_file(self,key): return [files[key]]
    first = r.observe(Volume(), receipt, base(), {}, {"lr":None}, lambda _: "SUCCESS")
    assert first["status"] == "awaiting final export" and len(first["updates"]) == 95
    files[f"{job}/output/step-length.jsonl"] = jsonl(diag)
    last = r.observe(Volume(), receipt, base(), first, {"lr":None}, lambda _: pytest.fail("unnecessary call graph"))
    assert last["status"] == "complete" and len(last["updates"]) == 96
