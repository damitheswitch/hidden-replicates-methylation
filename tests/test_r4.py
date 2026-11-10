import numpy as np
from methylaudit import historical_r4


def test_r4_margin_either_direction_and_residual_floor():
    a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    b = np.array([[0.9, 0.1], [0.8995, 0.1005]], dtype=np.float32)
    p = historical_r4(a, a, b, b).query("i == 0 and j == 0").iloc[0]
    assert p.accept_b and not p.accept_a and p.r4
    assert not historical_r4(a, np.zeros_like(a), b, np.zeros_like(b)).r4.any()


def test_r4_singletons_and_invalid_inputs():
    import pytest

    a = np.array([[1.0, 0.0]], np.float32)
    assert historical_r4(a, a, a, a).r4.iloc[0]
    assert not historical_r4(a, a, np.array([[0.9, 0]], np.float32), a).r4.iloc[0]
    with pytest.raises(ValueError):
        historical_r4(a, a, np.array([[np.nan, 0]]), a)
