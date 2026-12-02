from maxrl.full_model_parallel_cost import measure


def test_calibration_uses_concurrent_hashed_io_and_cleans_up(tmp_path):
    result = measure(tmp_path, 4, sizes=(8192,16384), row_bytes=256, rows_per_block=8)
    rows = result["measurements"]
    assert [(r["lanes"],r["bytes_per_lane"]) for r in rows] == [(2,8192),(2,16384),(4,8192),(4,16384)]
    for op in ("read","write"):
        rates = [r[f"{op}_bytes_per_second"] for r in rows if r["lanes"]==4]
        assert result[f"aggregate_{op}_bytes_per_second"] == min(rates) > 0
    assert result["sha256_per_row"] and result["bulk_read_bytes"] == 2048
    assert list(tmp_path.iterdir()) == []
