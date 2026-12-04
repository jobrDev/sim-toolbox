import numpy as np

# Adjust these imports to the actual package/module names of microscopy-preprocessing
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
        If True, drop the very last frame before splitting (e.g. a spurious
        extra frame at the end of the acquisition).

    Returns
    -------
    np.ndarray
        Background-subtracted measurement frames, shape (n_frames - n_bg, y, x).
    """
    if n_bg < 1:
        raise ValueError(f"n_bg must be >= 1, got {n_bg}")
    if ignore_last:
        stack = stack[:-1]
    if stack.shape[0] <= n_bg:
        raise ValueError(
            f"Stack has {stack.shape[0]} frames, need more than n_bg={n_bg}"
        )

    measurements = stack[:-n_bg]
    backgrounds = stack[-n_bg:]
    return subtract_mean_background(datr=measurements, background=backgrounds)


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