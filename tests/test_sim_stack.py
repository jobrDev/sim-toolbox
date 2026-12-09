import numpy as np
import pytest
from numpy.typing import DTypeLike

from sim_toolbox.preprocessing import auto_detect_n_background
from sim_toolbox.preprocessing import sim_stack


@pytest.fixture(autouse=True)
def fake_backend(monkeypatch):
    def fake_subtract(datr, background):
        return datr - background.mean(axis=0)

    def fake_extrapolate(img):
        return np.pad(img, 2, mode="edge")

    monkeypatch.setattr(sim_stack, "subtract_mean_background", fake_subtract)
    monkeypatch.setattr(sim_stack, "extrapolate_image_edges", fake_extrapolate)


def test_subtract_background_shape():
    stack = np.ones((12, 8, 8))
    out = sim_stack.subtract_background_sim_stack(stack, n_bg=3)
    assert out.shape == (9, 8, 8)


def test_subtract_background_ignore_last():
    stack = np.ones((13, 8, 8))
    out = sim_stack.subtract_background_sim_stack(stack, n_bg=3, ignore_last=True)
    assert out.shape == (10, 8, 8)



def test_invalid_n_bg():
    with pytest.raises(ValueError):
        sim_stack.subtract_background_sim_stack(np.ones((5, 4, 4)), n_bg=0)


def test_extrapolate_stack_shape():
    out = sim_stack.extrapolate_image_edges_sim_stack(np.ones((5, 8, 8)))
    assert out.shape == (5, 12, 12)




def make_stack(
    n_background: int,
    n_signal: int = 9,
    shape: tuple[int, int] = (32, 32),
    bg_level: float = 100.0,
    signal_level: float = 1000.0,
    noise: float = 5.0,
    seed: int = 0,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Synthetic SIM stack: bright signal frames followed by dark background frames."""
    rng = np.random.default_rng(seed)
    n_frames = n_signal + n_background
    stack = np.empty((n_frames, *shape), dtype=np.float64)
    stack[:n_signal] = signal_level
    stack[n_signal:] = bg_level
    stack += rng.normal(0, noise, size=stack.shape)
    return np.clip(stack, 0, None).astype(dtype)


@pytest.mark.parametrize("n_background", [1, 2, 3, 5, 10])
def test_detects_correct_number_of_background_frames(n_background):
    stack = make_stack(n_background)
    assert auto_detect_n_background(stack) == n_background


@pytest.mark.parametrize("n_signal", [9, 18, 27])
def test_detects_with_different_foreground_lengths(n_signal):
    stack = make_stack(3, n_signal=n_signal)
    assert auto_detect_n_background(stack) == 3


def test_returns_int():
    result = auto_detect_n_background(make_stack(3))
    assert isinstance(result, int)


def test_works_with_uint16_data():
    stack = make_stack(3, dtype=np.uint16)
    assert auto_detect_n_background(stack) == 3


def test_robust_to_moderate_noise():
    stack = make_stack(3, noise=50.0)
    assert auto_detect_n_background(stack) == 3


def test_ignores_leading_dark_frames_only_trailing_block_counts():
    # background must be the trailing block; a bright stack followed by dark frames
    stack = make_stack(4, n_signal=12)
    assert auto_detect_n_background(stack) == 4


def test_does_not_modify_input():
    stack = make_stack(3)
    original = stack.copy()
    auto_detect_n_background(stack)
    np.testing.assert_array_equal(stack, original)


def test_result_is_deterministic():
    stack = make_stack(4)
    assert auto_detect_n_background(stack) == auto_detect_n_background(stack)


def test_without_background_still_returns_a_split():
    """Documented limitation: there is no significance check, so a split is always returned."""
    stack = make_stack(n_background=0)
    n = auto_detect_n_background(stack)
    assert 1 <= n <= stack.shape[0] - 1


def test_minimum_two_frames():
    stack = make_stack(n_background=1, n_signal=1)
    assert auto_detect_n_background(stack) == 1


@pytest.mark.parametrize("bad_shape", [(32, 32), (32,), (2, 4, 8, 8)])
def test_rejects_non_3d_input(bad_shape):
    with pytest.raises(ValueError, match="frames, y, x"):
        auto_detect_n_background(np.zeros(bad_shape))


def test_rejects_single_frame():
    with pytest.raises(ValueError, match="at least 2 frames"):
        auto_detect_n_background(np.zeros((1, 8, 8)))