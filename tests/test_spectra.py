import numpy as np
import pytest

from sim_toolbox.visualization import spectra


@pytest.fixture
def fourier_mip():
    """Create a deterministic centered Fourier magnitude MIP."""
    return np.arange(1, 26, dtype=np.float32).reshape(5, 5)


@pytest.fixture
def mock_projection(monkeypatch, fourier_mip):
    """Replace Fourier projection with a deterministic test input."""
    monkeypatch.setattr(
        spectra,
        "max_spectrum_projection",
        lambda stack: fourier_mip.copy(),
    )
    return fourier_mip


# ---------------------------------------------------------------------
# Basic functionality
# ---------------------------------------------------------------------

def test_output_shape_and_dtype(mock_projection):
    stack = np.ones((3, 5, 5), dtype=np.float32)

    result = spectra.log_fourier_mip(stack)

    assert result.shape == (5, 5)
    assert result.dtype == np.float32


def test_log_scaling(mock_projection):
    stack = np.ones((3, 5, 5), dtype=np.float32)

    result = spectra.log_fourier_mip(stack, dc_radius_frac=0)

    expected = np.log10(mock_projection + 1e-12).astype(np.float32)

    np.testing.assert_allclose(result, expected)


def test_dc_suppression(mock_projection):
    stack = np.ones((3, 5, 5), dtype=np.float32)
    radius = 0.21

    result = spectra.log_fourier_mip(stack, dc_radius_frac=radius)

    # Construct expected DC suppression mask.
    h, w = mock_projection.shape
    fy = (np.arange(h) - h // 2) / h
    fx = (np.arange(w) - w // 2) / w
    dc_region = (
        fy[:, None] ** 2 + fx[None, :] ** 2 <= radius**2
    )

    expected = np.log10(mock_projection + 1e-12).astype(np.float32)
    expected[dc_region] = expected[~dc_region].min()

    np.testing.assert_allclose(result, expected)

    # All pixels inside the DC region should have the same value.
    assert np.all(result[dc_region] == result[~dc_region].min())


def test_dc_suppression_disabled(mock_projection):
    stack = np.ones((3, 5, 5), dtype=np.float32)

    result = spectra.log_fourier_mip(stack, dc_radius_frac=0)

    expected = np.log10(mock_projection + 1e-12).astype(np.float32)

    np.testing.assert_allclose(result, expected)


# ---------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "stack",
    [
        np.ones((5, 5)),          # 2D instead of 3D
        np.ones((2, 3, 4, 5)),    # 4D instead of 3D
        np.empty((0, 5, 5)),      # Empty stack
        np.empty((2, 0, 5)),      # Empty image dimension
    ],
)
def test_invalid_stack_shape(stack):
    with pytest.raises(ValueError, match="non-empty 3D"):
        spectra.log_fourier_mip(stack)


def test_complex_stack():
    stack = np.ones((2, 5, 5), dtype=np.complex64)

    with pytest.raises(ValueError, match="real-valued"):
        spectra.log_fourier_mip(stack)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_non_finite_stack(value):
    stack = np.ones((2, 5, 5), dtype=np.float32)
    stack[0, 0, 0] = value

    with pytest.raises(ValueError, match="finite"):
        spectra.log_fourier_mip(stack)


@pytest.mark.parametrize(
    "radius",
    [
        -0.1,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_invalid_dc_radius(radius):
    stack = np.ones((2, 5, 5), dtype=np.float32)

    with pytest.raises(ValueError, match="dc_radius_frac"):
        spectra.log_fourier_mip(stack, dc_radius_frac=radius)


def test_dc_radius_covers_entire_image():
    stack = np.ones((2, 5, 5), dtype=np.float32)

    with pytest.raises(ValueError, match="covers the whole image"):
        spectra.log_fourier_mip(stack, dc_radius_frac=1.0)
