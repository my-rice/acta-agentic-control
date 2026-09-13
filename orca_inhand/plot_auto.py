"""Paper figures for the autonomous-run search journal: score vs iteration.

Same figures, styling and decision rule as the HITL arm's plot_exp04.py, so the
two arms can be read side by side; only the per-iteration changes and the y
range differ.

Reads results.tsv so the figures stay in sync with the record. Titles are
deliberately omitted -- the LaTeX caption carries them. Emitted at 175 mm
(*_2col.png): \\figure* in a two-column template, \\textwidth in one-column.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).parent
MM = 1 / 25.4

# --- palette: status trio validated against the light chart surface -----------
# green/amber/red as requested; worst CVD pair sits in the 6-8 floor band, so
# marker shape and the legend carry identity independently of hue.
C_KEEP, C_TIE, C_DISCARD, C_BASE = "#0f8f4a", "#eda100", "#e34948", "#52514e"
SURFACE = "#ffffff"
INK_2, MUTED = "#333333", "#7a7a7a"
GRID, AXIS = "#e2e2e2", "#b5b5b5"

# marker, facecolor, edgecolor, base size, edge linewidth
STYLE = {
    "keep":     ("o", C_KEEP, "white", 26, 0.6),
    "tie":      ("D", C_TIE, "white", 18, 0.6),
    "discard":  ("X", C_DISCARD, "white", 30, 0.6),
    "baseline": ("s", "white", C_BASE, 20, 1.1),
}

# What changed at each iteration, named as parameter + new value.
CHANGES = {
    0: "baseline",
    1: "reorient_reach L1 −2.0",
    2: "two-scale reorient kernel 0.45/0.10",
    3: "reorient_progress 0.1",
    4: "obs history, 3 frames",
    5: "8 minibatches",
    6: "8 epochs",
    7: "16 minibatches",
    8: "kernel mix 0.35 / 0.65",
    9: "kernel mix 0.65 / 0.35",
    10: "init_std 0.3",
    11: "desired_kl 0.02",
    12: "init_std 0.7",
    13: "gamma 0.97",
    14: "keep_held 1.0",
    15: "reorient weight 1.5",
    16: "noise-free actor obs",
    17: "keep_held 1.5",
    18: "keep_held 2.0",
    19: "noise-free obs + keep_held 1.5",
    20: "keep_held std 0.025",
}

# width key -> (figsize inches, base font pt, marker scale, legend cols)
LAYOUTS = {
    # Height budgets ~50 mm for the rotated change labels below the axes.
    "2col": ((175 * MM, 145 * MM), 8.0, 1.00, 2),
}


def paper_rc(base_pt):
    return {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_pt,
        "axes.labelsize": base_pt,
        "xtick.labelsize": base_pt - 0.5,
        "ytick.labelsize": base_pt - 0.5,
        "legend.fontsize": base_pt - 0.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "savefig.dpi": 300,
        "figure.dpi": 300,
    }


def load():
    with open(HERE / "results.tsv", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    return [
        dict(
            it=int(r["iter"]),
            score=float(r["reorient_score"]),
            sem=float(r["score_sem"]),
            status=r["status"].strip(),
        )
        for r in rows
    ]


def confirmed_best(rows):
    """Score of the confirmed best after each iteration (advances only on keep).

    Not a running minimum: a candidate scoring below the incumbent but inside
    the noise band is a tie, so the line stays put (see iteration 19).
    """
    ref, out = rows[0]["score"], []
    for r in rows:
        if r["status"] in ("keep", "baseline"):
            ref = r["score"]
        out.append(ref)
    return out


def style_axes(ax, rows, base_pt):
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, lw=0.5, ls="-", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=2, pad=1.5)
    ax.set_xticks([r["it"] for r in rows])
    ax.set_xticklabels(
        [f"{r['it']}  {CHANGES[r['it']]}" for r in rows],
        rotation=45, ha="right", rotation_mode="anchor",
        fontsize=base_pt - 0.5, color=INK_2,
    )
    ax.set_xlim(-0.8, len(rows) - 0.2)


def draw_points(ax, rows, mscale):
    for r in rows:
        m, fc, ec, s, lw = STYLE[r["status"]]
        ax.scatter([r["it"]], [r["score"]], marker=m, s=s * mscale,
                   facecolor=fc, edgecolor=ec, linewidth=lw * mscale ** 0.5,
                   zorder=5, clip_on=False)


def legend_handles(mscale, extra):
    ms = lambda v: v * mscale ** 0.5
    return [
        Line2D([], [], marker="o", color="none", markerfacecolor=C_KEEP,
               markeredgecolor="white", markersize=ms(5.6), label="keep (new best)"),
        Line2D([], [], marker="D", color="none", markerfacecolor=C_TIE,
               markeredgecolor="white", markersize=ms(4.6), label="tie (unresolved)"),
        Line2D([], [], marker="X", color="none", markerfacecolor=C_DISCARD,
               markeredgecolor="white", markersize=ms(6.0), label="discard"),
        Line2D([], [], marker="s", color="none", markerfacecolor="white",
               markeredgecolor=C_BASE, markeredgewidth=0.9, markersize=ms(5.0),
               label="baseline"),
        extra,
    ]


def save(fig, ax, handles, ncol, ylabel, base_pt, stem, width_key):
    ax.set_ylabel(ylabel, fontsize=base_pt, color=INK_2)
    ax.legend(handles=handles, frameon=False, loc="upper right", ncol=ncol,
              labelcolor=INK_2, handletextpad=0.3, columnspacing=1.0,
              borderaxespad=0.2, labelspacing=0.3)
    fig.tight_layout(pad=0.3)
    out = HERE / f"{stem}_{width_key}.png"
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out


# ---------------------------------------------------------------- figure 1 ---
def fig_trajectory(rows, width_key):
    figsize, base_pt, mscale, ncol = LAYOUTS[width_key]
    with plt.rc_context(paper_rc(base_pt)):
        fig, ax = plt.subplots(figsize=figsize)
        fig.patch.set_facecolor(SURFACE)
        style_axes(ax, rows, base_pt)

        xs = [r["it"] for r in rows]
        ax.plot(xs, [r["score"] for r in rows], "-", color=AXIS, lw=0.9, zorder=2)
        ax.step(xs, confirmed_best(rows), where="post", color=INK_2, lw=1.0,
                ls="--", dashes=(4, 2.5), zorder=3)

        base = rows[0]["score"]
        ax.axhline(base, color=MUTED, lw=0.6, ls=":", zorder=1)
        draw_points(ax, rows, mscale)

        # selective direct labels only: the reference and the confirmed best
        ax.annotate(f"baseline {base:.3f}", (len(rows) - 0.6, base),
                    fontsize=base_pt - 1, color=MUTED, va="bottom", ha="right")
        b = min(rows, key=lambda r: r["score"] if r["status"] == "keep" else 9)
        drop = 100 * (base - b["score"]) / base
        ax.annotate(f"best {b['score']:.3f} ($-${drop:.1f}%)", (b["it"], b["score"]),
                    textcoords="offset points", xytext=(0, -9),
                    fontsize=base_pt - 0.5, color=C_KEEP, va="top", ha="center")
        ax.set_ylim(0.164, 0.412)

        extra = Line2D([], [], color=INK_2, lw=1.0, ls="--", dashes=(4, 2.5),
                       label="confirmed best")
        return save(fig, ax, legend_handles(mscale, extra), ncol,
                    "val_reorient_score  (lower is better)", base_pt,
                    "auto_search", width_key)


# ---------------------------------------------------------------- figure 2 ---
def fig_decisions(rows, width_key):
    figsize, base_pt, mscale, ncol = LAYOUTS[width_key]
    with plt.rc_context(paper_rc(base_pt)):
        fig, ax = plt.subplots(figsize=figsize)
        fig.patch.set_facecolor(SURFACE)
        style_axes(ax, rows, base_pt)

        xs = [r["it"] for r in rows]
        ax.step(xs, confirmed_best(rows), where="post",
                color=MUTED, lw=0.9, ls="--", dashes=(4, 2.5), zorder=2)
        for r in rows:
            ax.errorbar([r["it"]], [r["score"]], yerr=[r["sem"]], fmt="none",
                        ecolor=AXIS, elinewidth=0.8, capsize=1.6, capthick=0.8,
                        zorder=4)
        draw_points(ax, rows, mscale)

        extra = Line2D([], [], color=MUTED, lw=0.9, ls="--", dashes=(4, 2.5),
                       label="confirmed best")
        return save(fig, ax, legend_handles(mscale, extra), ncol,
                    "val_reorient_score  (3-seed mean $\\pm$ s.e.)", base_pt,
                    "auto_decisions", width_key)


if __name__ == "__main__":
    rows = load()
    for width_key in LAYOUTS:
        for fn in (fig_trajectory, fig_decisions):
            print(fn(rows, width_key))
