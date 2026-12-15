import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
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




def plot_illumination_vectors(k_vectors, fft_image=None, marker_size=150):
    """
    k_vectors: array of shape (n_planes, n_orientations, 2), last axis = (ky, kx),
               given in pixels relative to the FFT center (DC).
    fft_image: optional square 2D array (already Fourier transformed and
               fftshifted, DC at n//2). Drawn as background of the right plot.
    """
    k_vectors = np.asarray(k_vectors)
    n_planes, n_orient, _ = k_vectors.shape

    ky = k_vectors[..., 0]
    kx = k_vectors[..., 1]
    amplitude = np.hypot(ky, kx)  # shape (n_planes, n_orient)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left: amplitude per focal plane, one line per orientation
    planes = np.arange(n_planes)
    for o in range(n_orient):
        ax1.plot(planes, amplitude[:, o], marker="o", label=f"Orientation {o}")
    ax1.set_xlabel("Focal plane")
    ax1.set_ylabel("|k| (amplitude)")
    ax1.set_title("Vector amplitude per focal plane")
    ax1.set_xticks(planes)
    ax1.legend()
    ax1.grid(alpha=0.3)

    # Right: vector positions, image convention (y pointing down)
    k_min, k_max = amplitude.min(), amplitude.max()

    if fft_image is not None:
        fft_image = np.asarray(fft_image)
        cy, cx = fft_image.shape[0] // 2, fft_image.shape[1] // 2
        ax2.imshow(fft_image, cmap="gray")
        circle_colors = ("cyan", "yellow")
        ax2.set_xlabel("x (pixels)")
        ax2.set_ylabel("y (pixels)")
    else:
        cy, cx = 0, 0
        lim = k_max * 1.1
        ax2.set_xlim(-lim, lim)
        ax2.set_ylim(lim, -lim)  # y pointing down
        circle_colors = ("gray", "black")
        ax2.axhline(0, color="k", lw=0.5)
        ax2.axvline(0, color="k", lw=0.5)
        ax2.grid(alpha=0.3)
        ax2.set_xlabel("kx")
        ax2.set_ylabel("ky")

    colors = plt.cm.tab10(np.arange(n_orient))
    for o in range(n_orient):
        if fft_image is not None:
            # hollow rings so the peak stays visible in the center
            ax2.scatter(cx + kx[:, o], cy + ky[:, o], facecolors="none",
                        edgecolors=colors[o], s=marker_size, linewidths=1.5,
                        label=f"Orientation {o}")
            ax2.scatter(cx - kx[:, o], cy - ky[:, o], facecolors="none",
                        edgecolors=colors[o], s=marker_size, linewidths=1.0,
                        alpha=0.6)
        else:
            ax2.scatter(cx + kx[:, o], cy + ky[:, o], color=colors[o],
                        s=marker_size / 5, label=f"Orientation {o}")
            ax2.scatter(cx - kx[:, o], cy - ky[:, o], facecolors="none",
                        edgecolors=colors[o], s=marker_size / 5)

    # Circles for smallest and largest |k|
    ax2.add_patch(Circle((cx, cy), k_min, fill=False, color=circle_colors[0],
                             ls="--", lw=1, label=f"min |k| = {k_min:.2f}"))
    ax2.add_patch(Circle((cx, cy), k_max, fill=False, color=circle_colors[1],
                             ls="--", lw=1, label=f"max |k| = {k_max:.2f}"))

    ax2.set_aspect("equal")
    ax2.set_title("Vector positions (filled = measured, hollow = mirrored)")
    ax2.legend(fontsize=8)

    plt.tight_layout()
    plt.show()
