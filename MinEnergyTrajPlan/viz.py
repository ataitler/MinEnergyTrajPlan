import os
import numpy as np

# Make plotting resilient in headless environments.
# If there's no DISPLAY on *nix, force a non-interactive backend before importing pyplot.
if os.name != "nt" and not os.environ.get("DISPLAY"):
    try:
        import matplotlib
        matplotlib.use("Agg", force=True)
    except Exception:
        pass

import matplotlib.pyplot as plt


def visualize_ax(t, x1, x2, u, title="Min-energy trajectory", *, show: bool = True, save_path: str | None = None):
    """
    Plot (t,x1,x2,u).

    This is intentionally robust:
    - In headless environments it switches to a non-interactive backend (Agg).
    - Any failure in tight_layout/show won't crash the solver.
    - Returns (fig, ax) so callers can save/modify if they want.

    Parameters
    ----------
    show : bool
        Call plt.show() if possible. If it fails, the function will just return.
    save_path : str | None
        If provided, saves the figure to this path (png/pdf/etc supported by matplotlib).
    """
    t = np.asarray(t)
    x1 = np.asarray(x1)
    x2 = np.asarray(x2)
    u = np.asarray(u)

    fig, ax = plt.subplots(3, 1, sharex=True, figsize=(8, 8))

    ax[0].plot(t, x1)
    ax[0].set_ylabel("x1 (position)")
    ax[0].grid(True)

    ax[1].plot(t, x2)
    ax[1].set_ylabel("x2 (velocity)")
    ax[1].grid(True)

    ax[2].plot(t, u)
    ax[2].set_ylabel("u (control)")
    ax[2].set_xlabel("t")
    ax[2].grid(True)

    fig.suptitle(title)

    # layout + save + show are all best-effort
    try:
        plt.tight_layout()
    except Exception:
        pass

    if save_path:
        try:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        except Exception:
            pass

    if show:
        try:
            plt.show()
        except Exception:
            # Common in headless environments; do not crash.
            pass

    return fig, ax
