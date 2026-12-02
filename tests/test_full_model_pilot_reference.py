import numpy as np
import pytest

from maxrl.full_model_panel import _pilot_rms_checks, _validate_basis_and_updates


def test_temporary_reference_is_diagnostic_and_eight_batch_reference_is_enforced():
    saved = np.array([[2., .25, .001], [.25, 3., -.2], [.001, -.2, 1.]])
    replay = saved.copy()
    replay[0, 2] = replay[2, 0] = .006
    grams = {"final_rmsnorm": replay}
    weights = {"assigned": np.array([[.4, .6]])}
    checks, temp = _pilot_rms_checks(grams, saved, weights)
    assert all(c["passed"] for c in checks)
    assert temp == {"replay": replay[:, -1].tolist(), "saved": saved[:, -1].tolist()}
    with pytest.raises(ArithmeticError, match="RMSNorm inner product"):
        _validate_basis_and_updates(grams, saved, weights, "batch 0")


def test_auxiliary_method_products_cannot_block_a_valid_basis_gram():
    # A method weighted across two opposite directions can have tiny norm even
    # when each contributing basis vector has unit norm.
    saved = np.array([[1., -.99998, 0.], [-.99998, 1., 0.], [0., 0., 1.]])
    replay = saved.copy()
    replay[0, 1] = replay[1, 0] = -.99997
    weights = {"shuffled": np.array([[.25, .75], [.5, .5]])}
    for checks in (_pilot_rms_checks({"final_rmsnorm": replay}, saved, weights)[0],
                   _validate_basis_and_updates({"final_rmsnorm": replay}, saved, weights, "batch 0")):
        assert checks[0]["enforced"] and checks[0]["passed"]
        assert all(not c["enforced"] for c in checks[1:])
        assert any(not c["passed"] for c in checks[1:])
    replay[0, 0] += .0011
    with pytest.raises(ArithmeticError, match="pilot candidate"):
        _pilot_rms_checks({"final_rmsnorm": replay}, saved, weights)
