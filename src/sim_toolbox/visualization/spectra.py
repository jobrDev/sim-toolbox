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






def plot_sim_peaks(stack, k_vectors, planes=None, dc_radius_frac=0.05,
                   radius_frac=0.015, legend=False):
    """
    Circle given k-vectors on the Fourier spectrum of a raw SIM stack.

    Parameters
    ----------
    stack : ndarray, shape (n_images, N, N) or (n_planes, n_images, N, N)
    k_vectors : array-like, (ky, kx) offsets from the spectrum centre
        Shape (n_orientations, 2): one set for the whole stack.
        Shape (n_planes, n_orientations, 2): one set per focal plane.
    planes : sequence of int, optional
        Focal planes to show individually (needs per-plane k_vectors).
        By default one overview panel (maximum over all images) is drawn.
    dc_radius_frac : float
        Radius of the blocked DC region in cycles per pixel.
    radius_frac : float
        Circle radius as a fraction of the image size.
    legend : bool
        Show the legends.

    Returns
    -------
    matplotlib Figure
    """
    stack = np.asarray(stack)
    N = stack.shape[-1]
    images = stack.reshape(-1, N, N)

    k = np.asarray(k_vectors)
    per_plane_k = k.ndim == 3
    if not per_plane_k:
        k = k[None]
    n_planes, n_orientations = k.shape[:2]

    if planes is not None and not per_plane_k:
        raise ValueError("planes needs k_vectors of shape (n_planes, n_or, 2), "
                         f"got {np.shape(k_vectors)}")
    if len(images) % n_planes != 0:
        raise ValueError("number of images does not fit number of planes")

    # +k and -k are equivalent: align signs before taking the median
    dot = (k * k[n_planes // 2]).sum(axis=-1, keepdims=True)
    k = np.where(dot < 0, -k, k)
    k_median = np.rint(np.median(k, axis=0)).astype(int)

    def spectrum(block):
        # frame by frame keeps the memory use low
        mip = np.zeros((N, N))
        for image in block:
            mip = np.maximum(mip, np.abs(np.fft.fft2(image)))
        return np.fft.fftshift(mip)

    if planes is None:
        panels = [("maximum over all images", spectrum(images), k_median)]
    else:
        blocks = images.reshape(n_planes, -1, N, N)
        panels = [(f"plane {z}", spectrum(blocks[z]), k[z]) for z in planes]

    f = (np.arange(N) - N // 2) / N
    dc = f[:, None] ** 2 + f[None, :] ** 2 <= dc_radius_frac ** 2
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    show_drift = n_planes > 1
    n_cols = len(panels) + show_drift
    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 6),
                             squeeze=False, layout="constrained")

    for ax, (title, magnitude, vectors) in zip(axes[0], panels):
        image = np.log10(magnitude + 1e-12)
        image[dc] = image[~dc].min()
        ax.imshow(image, cmap="gray")
        for i, (ky, kx) in enumerate(vectors):
            ax.add_patch(Circle((N // 2 + kx, N // 2 + ky), radius_frac * N,
                                fill=False, edgecolor=colors[i % len(colors)],
                                linewidth=1.5,
                                label=f"orientation {i}: ({ky}, {kx})"))
        ax.set_title(title)
        if legend:
            ax.legend(loc="upper right", fontsize=8)
        ax.set_axis_off()

    if show_drift:
        ax = axes[0, -1]
        deviation = np.linalg.norm(k - k_median, axis=-1)
        for i in range(n_orientations):
            ax.plot(deviation[:, i], marker="o",
                    color=colors[i % len(colors)], label=f"orientation {i}")
        ax.set_xlabel("focal plane")
        ax.set_ylabel("distance from median k-vector (pixels)")
        ax.set_title("consistency over depth")
        if legend:
            ax.legend(fontsize=8)

    return fig
