import numpy as np
import matplotlib.pyplot as plt


def visualize_ax(t, x1, x2, u, title="Min-energy trajectory"):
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
    plt.tight_layout()
    plt.show()
