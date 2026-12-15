import numpy as np



def approx_k_vectors(stack, otf_cutoff, n_phases=3, n_orientations=3):
    """
    Coarse (integer pixel) estimate of the illumination k-vectors.

    Parameters
    ----------
    stack : ndarray, shape (n_images, N, N) or (n_planes, n_images, N, N)
        Raw SIM images. Ordering: phase changes fastest, then orientation,
        then focal plane.
    Kotf : float
        OTF cut-off radius in Fourier pixels.
    n_phases : int
        Number of phase steps per orientation (at least 2).
    n_orientations : int
        Number of illumination orientations.

    Returns
    -------
    ndarray of int, as (ky, kx) offsets from the centre of the spectrum
        Shape (n_planes, n_orientations, 2), or (n_orientations, 2) if the
        stack holds a single focal plane.
    """
    stack = np.asarray(stack)
    if stack.ndim not in (3, 4) or stack.shape[-1] != stack.shape[-2]:
        raise ValueError("stack must be 3D or 4D with square images")
    N = stack.shape[-1]
    per_plane = n_orientations * n_phases
    if n_phases < 2 or stack.size == 0 or stack.size % (per_plane * N * N) != 0:
        raise ValueError("n_phases must be >= 2 and the number of images a "
                         "multiple of n_orientations * n_phases")

    k = np.arange(N) - N // 2
    KY, KX = np.meshgrid(k, k, indexing="ij")
    R = np.hypot(KX, KY)
    ring = (R > 0.5 * otf_cutoff) & (R <= otf_cutoff)
    half_plane = (KX > 0) | ((KX == 0) & (KY > 0))  # keeps one of +k / -k
    search = ring & half_plane

    vectors = []
    # one plane at a time keeps the memory use low
    for plane in stack.reshape(-1, per_plane, N, N):
        images = plane.reshape(n_orientations, n_phases, N, N).astype(float)

        # Remove the widefield part, keep the modulation
        modulation = images - images.mean(axis=1, keepdims=True)
    
        # FFT each image, THEN average the magnitudes over the phases
        spectra = np.fft.fftshift(np.fft.fft2(modulation), axes=(-2, -1))
        magnitude = np.abs(spectra).mean(axis=1)

        masked = np.where(search, magnitude, 0)
        peaks = masked.reshape(n_orientations, -1).argmax(axis=1)
        rows, cols = np.unravel_index(peaks, (N, N))
        vectors.append(np.stack([rows - N // 2, cols - N // 2], axis=1))

    vectors = np.stack(vectors)
    return vectors[0] if len(vectors) == 1 else vectors
