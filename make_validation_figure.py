r"""
Two-panel validation figure for Case Study A (Section 5.2, fig:zema_lpu_vs_mc).

Panel 1 (left)  : analytical LPU vs. Monte Carlo estimates of u_physical, one point
                  per held-out test cycle, with the identity line and the
                  median relative difference annotated -- the Phase 5
                  "linearity assumption" check.
Panel 2 (right) : predicted consumed-lifetime fraction vs. the reference value over
                  the held-out cycles, with the +-k=2 expanded-uncertainty
                  band, and empirical coverage annotated -- the Phase 5
                  "empirical coverage" check.

Usage
-----
    python make_validation_figure.py \
        --csv case_study_A_results.csv \
        --out zema_lpu_vs_mc.pdf

Expects the CSV produced by case_study_A_analysis.py, with columns:
    y_true, y_hat, u_physical_lpu, u_physical_mc, u_training, u_c, covered_k2

Figure 4 of the paper:
    python make_validation_figure.py \
        --csv case_study_A_results_budget_first100_datasheet.csv \
        --out zema_lpu_vs_mc_budget_first100_datasheet.pdf

With no arguments it plots the original (superseded) budget. Text is typeset
with LaTeX, so a TeX distribution must be on the PATH. The PDF carries no
creation date: the same CSV and software versions give the same file.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

# Colorblind-friendly palette (Okabe-Ito)
C_POINT = "#0072B2"
C_IDENTITY = "#999999"
C_TRUTH = "#000000"
C_PRED = "#D55E00"
C_BAND = "#D55E00"


def load_results(csv_path: Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    cols = {name: data[name] for name in data.dtype.names}
    required = {"y_true", "y_hat", "u_physical_lpu", "u_physical_mc", "u_training", "u_c", "covered_k2"}
    have = {c.lower() for c in cols}
    missing = required - have
    if missing:
        raise ValueError(
            f"CSV is missing expected columns {missing}. "
            f"Found: {sorted(cols)}. Check case_study_A_analysis.py output header."
        )
    # normalise keys to lowercase for robust access regardless of np's casing
    return {k.lower(): v for k, v in cols.items()}


def make_figure(d: dict[str, np.ndarray], out_path: Path) -> None:
    y_true, y_hat = d["y_true"], d["y_hat"]
    u_lpu, u_mc, u_c = d["u_physical_lpu"], d["u_physical_mc"], d["u_c"]
    covered = d["covered_k2"].astype(bool)

    rel_diff = np.abs(u_lpu - u_mc) / u_mc
    median_rel_diff = np.median(rel_diff)
    coverage = covered.mean()

    # Drawn at final size: 153 mm wide (\textwidth of iopjournal), all text 8 pt,
    # Helvetica with Times mathematics as in the other figures (needs LaTeX).
    # Include with width=\linewidth, not 0.9\linewidth.
    plt.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": (r"\usepackage[T1]{fontenc}\usepackage{mathptmx}\usepackage{helvet}"
                                r"\renewcommand{\familydefault}{\sfdefault}\usepackage{amsmath}"),
        "font.family": "sans-serif",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(153 / 25.4, 70.5 / 25.4),
                                   gridspec_kw={"width_ratios": [1, 1.25]}, layout="constrained")
    box = dict(boxstyle="round,pad=0.3", fc="white", ec=C_IDENTITY, lw=0.6)

    # ---------------- Panel 1: LPU vs MC ----------------
    lo = min(u_lpu.min(), u_mc.min()) * 0.9
    hi = max(u_lpu.max(), u_mc.max()) * 1.1
    ax1.plot([lo, hi], [lo, hi], "--", color=C_IDENTITY, lw=1.0, zorder=1,
             label=r"identity ($u_{\mathrm{LPU}} = u_{\mathrm{MC}}$)")
    ax1.scatter(u_lpu, u_mc, s=6, color=C_POINT, alpha=0.6,
                edgecolors="none", zorder=2, label="held-out cycles")
    ax1.set_xlim(lo, hi)
    ax1.set_ylim(lo, hi)
    for axis in (ax1.xaxis, ax1.yaxis):
        axis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
    ax1.set_xlabel(r"$u_{\mathrm{physical}}$, analytical LPU")
    ax1.set_ylabel(r"$u_{\mathrm{physical}}$, Monte Carlo ($M = 10^4$)")
    ax1.set_title("(a) Analytical vs. Monte Carlo propagation")
    ax1.set_aspect("equal", adjustable="box")
    ax1.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2)
    ax1.text(
        0.96, 0.05, rf"median rel.\ diff.\ = {100 * median_rel_diff:.1f}\%",
        transform=ax1.transAxes, ha="right", va="bottom", bbox=box,
    )

    # ---------------- Panel 2: coverage over held-out cycles ----------------
    order = np.argsort(y_true)
    yt, yh, uc, out = y_true[order], y_hat[order], u_c[order], ~covered[order]
    x_axis = np.arange(len(yt))

    ax2.fill_between(x_axis, yh - 2 * uc, yh + 2 * uc, step="mid", linewidth=0,
                     color=C_BAND, alpha=0.3, label=r"$\hat{y} \pm 2u_c$")
    ax2.scatter(x_axis, yh, s=2.5, color=C_PRED, edgecolors="none", zorder=2,
                label=r"prediction $\hat{y}$")
    ax2.plot(x_axis, yt, color=C_TRUTH, lw=1.0, zorder=3, label=r"reference value $y_c$")
    if out.any():
        ax2.scatter(x_axis[out], yh[out], s=22, marker="s", facecolors="none",
                    edgecolors=C_POINT, linewidths=1.0, zorder=4,
                    label=rf"$y_c$ outside the interval ({out.sum()} cycle{'s' if out.sum() > 1 else ''})")
    y_lo, y_hi = (yh - 2 * uc).min(), (yh + 2 * uc).max()
    if y_lo >= -0.5 and y_hi <= 1.5:
        ax2.set_ylim(-0.75, 2.05)       # Figure 4
        ax2.set_yticks(np.arange(-0.5, 2.01, 0.5))
    else:                               # wider budgets: leave room for legend and box
        pad = y_hi - y_lo
        ax2.set_ylim(y_lo - 0.2 * pad, y_hi + 0.35 * pad)
    ax2.set_xlim(-15, len(yt) + 15)
    ax2.set_xlabel("held-out cycles, sorted by reference value")
    ax2.set_ylabel("consumed-lifetime fraction")
    ax2.set_title("(b) Prediction with $k = 2$ expanded uncertainty")
    ax2.legend(loc="upper left", frameon=False, handlelength=1.6, borderaxespad=0.2,
               labelspacing=0.3)
    ax2.text(
        0.97, 0.05, rf"empirical coverage = {100 * coverage:.1f}\% (target $\approx$ 95\%)",
        transform=ax2.transAxes, ha="right", va="bottom", bbox=box,
    )

    fig.savefig(out_path, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Wrote {out_path}")
    print(f"  median LPU-vs-MC relative difference : {median_rel_diff:.2%}")
    print(f"  empirical coverage @ k=2              : {coverage:.1%}  ({covered.sum()}/{len(covered)})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", type=Path, default=Path("case_study_A_results.csv"))
    p.add_argument("--out", type=Path, default=Path("zema_lpu_vs_mc.pdf"))
    args = p.parse_args()

    if not args.csv.exists():
        raise SystemExit(
            f"'{args.csv}' not found. Run case_study_A_analysis.py first "
            f"(it writes this CSV in the working directory), then re-run this script."
        )

    d = load_results(args.csv)
    make_figure(d, args.out)


if __name__ == "__main__":
    main()
