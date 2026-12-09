import numpy as np
from microscopy_preprocessing.background import subtract_mean_background
from microscopy_preprocessing.edge_damping import extrapolate_image_edges




def subtract_background_sim_stack(
    stack: np.ndarray, n_bg: int, ignore_last: bool = False
) -> np.ndarray:
    """Subtract the mean background from a SIM raw stack.

    The stack is expected as (frames, y, x), with the last `n_bg` frames being
    background images.

    Parameters
    ----------
    stack : np.ndarray
        Raw SIM stack, shape (n_frames, y, x).
    n_bg : int
        Number of background frames at the end of the stack (>= 1).
    ignore_last : bool
        If True, ignore the very last background frame before subtraction.

    Returns
    -------
    np.ndarray
        Background-subtracted measurement frames, shape (n_frames - n_bg, y, x).
    """
    if n_bg < 1:
        raise ValueError(f"n_bg must be >= 1, got {n_bg}")
    if stack.shape[0] <= n_bg:
        raise ValueError(
            f"Stack has {stack.shape[0]} frames, need more than n_bg={n_bg}"
        )

    measurements = stack[:-n_bg]
    backgrounds = stack[-n_bg:]

    if ignore_last:
        backgrounds = backgrounds[:-1]

    if backgrounds.shape[0] == 0:
        raise ValueError("No background frames remaining after ignoring last frame")

    return subtract_mean_background(datr=measurements, background=backgrounds)





def auto_detect_n_background(
    stack: np.ndarray,
    num_phases: int = 3,
    num_angles: int = 3,
) -> int:
    """
    Detect the number of trailing background (dark) frames in a SIM stack.

    Method: a single change point in the per-frame mean intensity, found by
    least squares. For every candidate split k, the sequence of frame means
    is divided into a left part m[:k] and a right part m[k:]. Each part is
    described by one constant level (its mean), and the cost is the summed
    squared deviation (SSE) of all frames from the level of their own part.
    The split with the smallest SSE is taken as the foreground/background
    boundary. Prefix sums make this O(n).

    Parameters
    ----------
    stack : np.ndarray
        3D array of shape (frames, height, width). Frames must be in
        acquisition order, with the background (dark) frames as one
        contiguous block at the end. For data with more dimensions
        (time, z, channel), reduce to this layout first.
    num_phases : int
        Number of SIM phases. Currently unused; reserved for a structure
        check (foreground length should be a multiple of
        num_phases * num_angles).
    num_angles : int
        Number of SIM angles. Currently unused, see num_phases.

    Returns
    -------
    int
        Number of background frames at the end of the stack.

    Raises
    ------
    ValueError
        If stack is not 3D or has fewer than 2 frames.

    Notes
    -----
    - Always returns a split, even if the stack contains no background.
      A significance check (step height vs. scatter) is not included.
    - Assumes exactly one change, and that the background is a single
      block at the end of the stack.
    """
    if stack.ndim != 3:
        raise ValueError(f"expected (frames, y, x), got shape {stack.shape}")

    n = stack.shape[0]
    if n < 2:
        raise ValueError("need at least 2 frames to find a split")

    # per-frame mean intensity (float64 avoids uint16 overflow/precision issues)
    m = stack.reshape(n, -1).mean(axis=1, dtype=np.float64)

    # centering doesn't change the SSE, but avoids cancellation errors in
    # sum(x^2) - (sum x)^2 / n when values are large compared to their spread
    m = m - m.mean()

    # prefix sums: c1[i] = sum of m[:i+1], c2[i] = sum of m[:i+1]**2
    c1 = np.cumsum(m)
    c2 = np.cumsum(m**2)

    k = np.arange(1, n)              # candidate splits: left = m[:k], right = m[k:]
    n_L, n_R = k, n - k

    sum_L, sum_R = c1[k - 1], c1[-1] - c1[k - 1]
    sq_L,  sq_R  = c2[k - 1], c2[-1] - c2[k - 1]

    # SSE = sum(x^2) - (sum x)^2 / n, for each side
    sse = (sq_L - sum_L**2 / n_L) + (sq_R - sum_R**2 / n_R)

    k_best = int(k[np.argmin(sse)])  # number of foreground frames
    return n - k_best


def extrapolate_image_edges_sim_stack(stack: np.ndarray) -> np.ndarray:
    """Apply `extrapolate_image_edges` to every frame of a stack.

    Parameters
    ----------
    stack : np.ndarray
        Image stack, shape (n_frames, y, x).

    Returns
    -------
    np.ndarray
        Edge-extrapolated stack, shape (n_frames, y', x').
    """
    return np.stack([extrapolate_image_edges(frame) for frame in stack])



