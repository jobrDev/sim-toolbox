# sim_toolbox/visualization/spectra.py
import numpy as np


def log_scale_fourier_mip(
    fourier_mip: np.ndarray, dc_radius_frac: float = 0.05
) -> np.ndarray:
    """Log-scale a centered Fourier MIP and suppress the DC region for display.

    Pixels inside (or on) an ellipse around the zero frequency are set to the
    smallest log value found outside it, so that the DC peak does not dominate
    the display contrast.

    Parameters
    ----------
    fourier_mip : np.ndarray
        Real, non-negative magnitude or power MIP, shape (y, x), with the zero
        frequency at (y // 2, x // 2), as produced by `np.fft.fftshift`.
    dc_radius_frac : float
        Semi-axes of the suppressed ellipse as a fraction of image height and
        width, i.e. its radius in cycles per pixel. Use 0 to disable the
        suppression. Keep it below the SIM pattern frequency, otherwise the
        first-order peaks are hidden as well.

    Returns
    -------
    np.ndarray
        Log10-scaled image, dtype float32, shape (y, x).

    Raises
    ------
    ValueError
        If the input is not a non-empty 2D array of finite, real, non-negative
        values, if `dc_radius_frac` is negative or not finite, or if the
        ellipse covers the whole image.
    """
    if fourier_mip.ndim != 2 or fourier_mip.size == 0:
        raise ValueError(
            f"fourier_mip must be a non-empty 2D array, got shape {fourier_mip.shape}"
        )
    if np.iscomplexobj(fourier_mip):
        raise ValueError("fourier_mip is complex, pass np.abs(...) instead")
    if not np.all(np.isfinite(fourier_mip)) or np.any(fourier_mip < 0):
        raise ValueError("fourier_mip must be finite and non-negative")
    if not np.isfinite(dc_radius_frac) or dc_radius_frac < 0:
        raise ValueError(f"dc_radius_frac must be >= 0, got {dc_radius_frac}")

    log_mip = np.log10(fourier_mip + 1e-12).astype(np.float32)
    if dc_radius_frac == 0:
        return log_mip

    h, w = fourier_mip.shape
    fy = (np.arange(h) - h // 2) / h
    fx = (np.arange(w) - w // 2) / w
    dc_region = fy[:, None] ** 2 + fx[None, :] ** 2 <= dc_radius_frac**2

    if dc_region.all():
        raise ValueError(f"dc_radius_frac={dc_radius_frac} covers the whole image")

    log_mip[dc_region] = log_mip[~dc_region].min()
    return log_mip
