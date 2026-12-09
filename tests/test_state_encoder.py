import numpy as np
import pytest

from environment.state_encoder import (
    FEATURE_DIM,
    MASKS,
    N,
    N_STATES,
    PHASES,
    decode,
    encode,
    state_to_features,
)


def test_state_space_size_is_1152():
    assert N == 6
    assert PHASES == 4
    assert MASKS == 8
    assert N_STATES == 1152


def test_encode_decode_full_bijection():
    seen = set()
    for idx in range(N_STATES):
        r, c, phase, mask = decode(idx)
        assert encode(r, c, phase, mask) == idx
        seen.add((r, c, phase, mask))
    assert len(seen) == N_STATES


def test_encode_decode_bounds_validation():
    with pytest.raises(ValueError):
        encode(-1, 0, 0, 0)
    with pytest.raises(ValueError):
        encode(0, N, 0, 0)
    with pytest.raises(ValueError):
        encode(0, 0, PHASES, 0)
    with pytest.raises(ValueError):
        encode(0, 0, 0, MASKS)
    with pytest.raises(ValueError):
        decode(-1)
    with pytest.raises(ValueError):
        decode(N_STATES)


def test_state_to_features():
    vec = state_to_features((5, 0, 2, 0b101))
    assert vec.shape == (FEATURE_DIM,)
    assert vec.dtype == np.float32
    assert np.isclose(vec[0], 1.0)
    assert np.isclose(vec[1], 0.0)
    assert np.array_equal(vec[2:6], np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))
    assert np.array_equal(vec[6:9], np.array([1.0, 0.0, 1.0], dtype=np.float32))
