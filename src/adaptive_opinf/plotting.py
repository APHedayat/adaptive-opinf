"""A few plotting helpers used by the demos."""
import matplotlib.pyplot as plt
import numpy as np


def plot_errors(t, curves, ax=None, title=None):
    """Error histories on a log scale. curves maps a label to an array over t
    (or to (array, style dict))."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 3.6))
    for label, c in curves.items():
        y, style = c if isinstance(c, tuple) else (c, {})
        ax.semilogy(t, y, label=label, **style)
    ax.set_xlabel("$t$")
    ax.set_ylabel(r"$\|q_k - q_k^{\mathrm{ref}}\|$")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    if title:
        ax.set_title(title)
    return ax


def plot_profiles(x, fields, steps, t, ylabel="$u$"):
    """1-D fields at a few time steps. fields maps a label to a trajectory (N, K)."""
    fig, axes = plt.subplots(1, len(steps), figsize=(4 * len(steps), 3), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), steps):
        for i, (label, Q) in enumerate(fields.items()):
            ax.plot(x, Q[:, k], label=label, lw=2.2 if i == 0 else 1.4, color="k" if i == 0 else None,
                    ls="-" if i == 0 else "--")
        ax.set_title(f"$t = {t[k]:.3g}$")
        ax.set_xlabel("$x$")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel(ylabel)
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_fields(fields, steps, t, shape, cmap="RdBu_r", symmetric=True):
    """2-D fields: one row per model, one column per time step. fields maps a
    label to a trajectory (N, K); each column is reshaped to `shape`."""
    ref = next(iter(fields.values()))
    vmax = np.abs(ref[:, steps]).max() if symmetric else ref[:, steps].max()
    vmin = -vmax if symmetric else ref[:, steps].min()
    fig, axes = plt.subplots(len(fields), len(steps), figsize=(2.6 * len(steps), 2.4 * len(fields)),
                             squeeze=False)
    for i, (label, Q) in enumerate(fields.items()):
        for j, k in enumerate(steps):
            ax = axes[i, j]
            ax.imshow(Q[:, k].reshape(shape), origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(f"$t = {t[k]:.3g}$")
            if j == 0:
                ax.set_ylabel(label)
    fig.tight_layout()
    return fig
