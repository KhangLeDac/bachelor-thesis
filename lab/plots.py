"""Plot helpers shared by the analysis scripts: S labels, saving, errorbar vs S, memory panels, stacked degree
bars, (lam, p) maps. Figure layouts and texts stay in the rq*/ scripts; these only draw.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.patches import Patch


def fmt_S(S: float) -> str:
    """'1e+04' / 'inf' (file names, ticks and labels of rq2 / rq3)."""
    return "inf" if np.isinf(S) else f"{S:.0e}"


def save(fig: Figure, path: Path, title: str | None = None, dpi: int = 130, fontsize: float | None = 9,
         verbose: bool = True) -> Path:
    """Create the parent folder, set the suptitle (if given; fontsize None = rcParams figure.titlesize),
    tight_layout, savefig, close, print 'saved <path>' (if verbose)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if title is not None:
        fig.suptitle(title, **({} if fontsize is None else {"fontsize": fontsize}))
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    if verbose:
        print(f"saved {path}")
    return path


def errorbar_vs_S(ax: Axes, shots: Sequence[float], mean: Sequence[float], err: Sequence[float], label: str,
                  inf_fmt: str = "{m:+.2f} +- {e:.2f}", **kw) -> None:
    """Errorbar line over the finite S (log axis is set by the caller); S = inf cannot be placed on a log axis,
    its value is appended to the legend label as '  (S = inf: <inf_fmt>)' with m = mean, e = err there."""
    fin = [(S, m, e) for S, m, e in zip(shots, mean, err) if np.isfinite(S)]
    inf = [(m, e) for S, m, e in zip(shots, mean, err) if not np.isfinite(S)]
    if inf:
        label += "  (S = inf: " + inf_fmt.format(m=inf[0][0], e=inf[0][1]) + ")"
    ax.errorbar([S for S, _, _ in fin], [m for _, m, _ in fin], yerr=[e for _, _, e in fin], label=label, **kw)


def memory_panels(ax: Axes, bx: Axes, curves: Sequence[tuple[str, np.ndarray, np.ndarray, dict]],
                  diffs: Sequence[tuple[np.ndarray, np.ndarray, dict]], crop_tol: float | None = 0.01) -> None:
    """Top (ax): memory functions m_d (d = 0, 1, ...) with sem, curves = [(label, m, m_sem, errorbar kw)];
    bottom (bx): paired differences, diffs = [(dm, dm_sem, errorbar kw)], and a zero line.
    crop_tol: crop the delay axis to the last delay where some curve still exceeds crop_tol (plus 2 delays of
    tail); None keeps the full axis. Labels and legend are set by the caller."""
    dl = np.arange(len(curves[0][1]))
    for lab, m, e, kw in curves:
        ax.errorbar(dl, m, yerr=e, capsize=2, ms=3, label=lab, **kw)
    for dm, e, kw in diffs:
        bx.errorbar(dl, dm, yerr=e, capsize=2, ms=3, **kw)
    if crop_tol is not None:
        alive = [d for d in dl if max(m[d] for _, m, _, _ in curves) > crop_tol]
        bx.set_xlim(-0.5, min(dl[-1], (alive[-1] if alive else dl[-1]) + 2) + 0.5)
    bx.axhline(0, color="gray", lw=0.8)


def stacked_groups(ax: Axes, shots: Sequence[float], groups: Sequence[tuple[str, np.ndarray, str | None]],
                   parts: Sequence[str], **legend_kw) -> None:
    """Grouped stacked bars per S: groups = [(label, vals (nS, len(parts)), hatch)], one bar per group and S
    (left to right in group order), stacked over parts (colour C<k> = part k). Legend: the parts, then one patch
    per group with its hatch. x ticks: fmt_S."""
    x = np.arange(len(shots))
    width = 0.8 / len(groups)
    for g, (_, vals, hatch) in enumerate(groups):
        bottom = np.zeros(len(shots))
        for k in range(len(parts)):
            ax.bar(x + (g - (len(groups) - 1) / 2) * width, vals[:, k], width, bottom=bottom, color=f"C{k}",
                   edgecolor="k", lw=0.5, hatch=hatch, label=parts[k] if g == 0 else None)
            bottom += vals[:, k]
    handles, _ = ax.get_legend_handles_labels()
    handles += [Patch(facecolor="white", edgecolor="k", hatch=h, label=lab) for lab, _, h in groups]
    ax.legend(handles=handles, **legend_kw)
    ax.set_xticks(x, [fmt_S(S) for S in shots])


def grid_map(ax: Axes, data: np.ndarray, lams: Sequence[float], ps: Sequence[float],
             star: tuple[int, int] | None = None, title: str = "") -> AxesImage:
    """(lam, p) map as imshow (lam on y, p on x, every 2nd / 3rd tick) with colour bar and an optional red star
    at the grid point star = (i, j)."""
    im = ax.imshow(data, origin="lower", aspect="auto", cmap="viridis")
    ax.figure.colorbar(im, ax=ax, fraction=0.046)
    ax.set_xticks(range(len(ps))[::3], [f"{p:g}" for p in ps[::3]])
    ax.set_yticks(range(len(lams))[::2], [f"{lam:g}" for lam in lams[::2]])
    ax.set_title(title, fontsize=9)
    if star is not None:
        ax.plot(star[1], star[0], "*", color="red", ms=10)
    return im
