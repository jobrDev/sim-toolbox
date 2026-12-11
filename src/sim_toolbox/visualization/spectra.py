import numpy as np
from microscopy_preprocessing import max_spectrum_projection


def log_fourier_mip(
    stack: np.ndarray, dc_radius_frac: float = 0.05
) -> np.ndarray:
    """Compute a log-scaled Fourier maximum intensity projection of a stack.

    Computes the Fourier magnitude spectrum of each frame, takes the
    pixel-wise maximum across all frames, applies logarithmic scaling, and
    suppresses the DC region for display.

    Pixels inside (or on) a circular region around zero frequency are set
    to the smallest log value found outside that region, preventing the DC
    peak from dominating the display contrast.

    Parameters
    ----------
    stack : np.ndarray
        Real image stack of shape (n_frames, height, width).
    dc_radius_frac : float
        Radius of the suppressed DC region as a fraction of image dimensions,
        i.e. in cycles per pixel. Use 0 to disable suppression. Keep it below
        the SIM pattern frequency, otherwise the first-order peaks may also
        be hidden.

    Returns
    -------
    np.ndarray
        Log10-scaled Fourier MIP, dtype float32, shape (height, width).

    Raises
    ------
    ValueError
        If the input stack is invalid, contains non-finite values, or if
        dc_radius_frac is negative, non-finite, or covers the entire image.
    """
    if stack.ndim != 3 or stack.size == 0:
        raise ValueError(
            f"stack must be a non-empty 3D array, got shape {stack.shape}"
        )
    if np.iscomplexobj(stack):
        raise ValueError("stack must be real-valued")
    if not np.all(np.isfinite(stack)):
        raise ValueError("stack must contain only finite values")
    if not np.isfinite(dc_radius_frac) or dc_radius_frac < 0:
        raise ValueError(
            f"dc_radius_frac must be >= 0, got {dc_radius_frac}"
        )

    # Compute Fourier magnitude maximum intensity projection.
    fourier_mip = max_spectrum_projection(stack)

    # Apply logarithmic scaling.
    log_mip = np.log10(fourier_mip + 1e-12).astype(np.float32)

    if dc_radius_frac == 0:
        return log_mip

    # Define circular DC suppression region in frequency coordinates.
    h, w = fourier_mip.shape
    fy = (np.arange(h) - h // 2) / h
    fx = (np.arange(w) - w // 2) / w
    dc_region = (
        fy[:, None] ** 2 + fx[None, :] ** 2 <= dc_radius_frac**2
    )

    if dc_region.all():
        raise ValueError(
            f"dc_radius_frac={dc_radius_frac} covers the whole image"
        )

    # Replace DC region with the minimum value outside it.
    log_mip[dc_region] = log_mip[~dc_region].min()

    return log_mip