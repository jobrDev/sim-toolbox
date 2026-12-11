import numpy as np
import pytest

from sim_toolbox.visualization.spectra import log_scale_fourier_mip


def test_zero_radius_is_plain_log():
    mip = np.array([[1.0, 10.0], [100.0, 0.0]])

    out = log_scale_fourier_mip(mip, dc_radius_frac=0)

    np.testing.assert_allclose(out, [[0, 1], [2, -12]], atol=1e-6)
    assert out.dtype == np.float32


# Even, odd and non-square shapes catch off-by-one and swapped-axis errors
@pytest.mark.parametrize("shape", [(20, 40), (21, 41), (40, 20)])
def test_suppressed_region_is_centered_ellipse(shape):
    h, w = shape
    cy, cx = h // 2, w // 2
    mip = np.full(shape, 100.0)
    mip[0, 0] = 10.0  # smallest value outside the ellipse -> fill value 1

    out = log_scale_fourier_mip(mip, dc_radius_frac=0.22)

    rows = np.flatnonzero(out[:, cx] == 1)
    cols = np.flatnonzero(out[cy, :] == 1)
    ry, rx = int(0.22 * h), int(0.22 * w)
    np.testing.assert_array_equal(rows, np.arange(cy - ry, cy + ry + 1))
    np.testing.assert_array_equal(cols, np.arange(cx - rx, cx + rx + 1))


def test_dc_peak_is_removed_and_sidebands_are_kept():
    mip = np.ones((64, 64))
    mip[32, 32] = 1e6  # DC
    mip[32, 48] = mip[32, 16] = 1e3  # first-order peaks

    out = log_scale_fourier_mip(mip, dc_radius_frac=0.05)

    assert out[32, 32] == pytest.approx(0)
    assert out[32, 48] == pytest.approx(3)
    assert out[32, 16] == pytest.approx(3)
    assert out.max() == pytest.approx(3)


def test_input_is_not_modified():
    mip = np.random.default_rng(0).random((16, 16))
    original = mip.copy()

    log_scale_fourier_mip(mip)

    np.testing.assert_array_equal(mip, original)


@pytest.mark.parametrize(
    "mip, radius, message",
    [
        (np.ones(8), 0.05, "2D"),
        (np.ones((2, 8, 8)), 0.05, "2D"),
        (np.ones((0, 8)), 0.05, "2D"),
        (np.ones((8, 8), dtype=complex), 0.05, "complex"),
        (np.full((8, 8), -1.0), 0.05, "non-negative"),
        (np.full((8, 8), np.nan), 0.05, "finite"),
        (np.full((8, 8), np.inf), 0.05, "finite"),
        (np.ones((8, 8)), -0.1, "dc_radius_frac"),
        (np.ones((8, 8)), np.nan, "dc_radius_frac"),
        (np.ones((8, 8)), 1.0, "whole image"),
    ],
)
def test_invalid_input_raises(mip, radius, message):
    with pytest.raises(ValueError, match=message):
        log_scale_fourier_mip(mip, dc_radius_frac=radius)