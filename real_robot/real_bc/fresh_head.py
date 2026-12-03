"""Previously documented candidate; defining it does not enable deployment."""
import numpy as np

from .features import finite_array

FRESH_HEAD_ALPHA = 0.5


def fresh_head_request(chunk, previous, abort_rad=0.25):
    """Smooth head zero against the last FINAL command; retain both jump checks.

    Caller still owns the existing clamp, floor projection and final recheck.
    This function neither advances robot state nor maintains a hidden command.
    """
    chunk = np.asarray(chunk, dtype=np.float64)
    if chunk.ndim != 2 or chunk.shape[1] != 7 or not len(chunk) or not np.isfinite(chunk).all():
        raise ValueError("fresh_head_requires_finite_H_by_7_chunk")
    previous = finite_array(previous, (7,), "previous final command")
    abort_rad = float(abort_rad)
    if not np.isfinite(abort_rad) or abort_rad <= 0:
        raise ValueError("abort_rad must be finite and positive")
    raw = chunk[0].copy()
    if np.any(np.abs(raw[:6] - previous[:6]) > abort_rad):
        raise ValueError("fresh_head_raw_joint_jump_over_%g_rad" % abort_rad)
    requested = FRESH_HEAD_ALPHA * raw + (1 - FRESH_HEAD_ALPHA) * previous
    if np.any(np.abs(requested[:6] - previous[:6]) > abort_rad):
        raise ValueError("fresh_head_smoothed_joint_jump_over_%g_rad" % abort_rad)
    return requested
