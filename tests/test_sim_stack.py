import numpy as np
import pytest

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
    assert out.shape == (9, 8, 8)


def test_invalid_n_bg():
    with pytest.raises(ValueError):
        sim_stack.subtract_background_sim_stack(np.ones((5, 4, 4)), n_bg=0)


def test_extrapolate_stack_shape():
    out = sim_stack.extrapolate_image_edges_sim_stack(np.ones((5, 8, 8)))
    assert out.shape == (5, 12, 12)

