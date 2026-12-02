"""Figures for the manuscript (manuscript/main.tex), drawn from committed comparison JSON only.

    uv run --with matplotlib python scripts/paper_figures.py

Fig. accuracy vs energy per answer on the Jetson, test_uq and test_ud, every grader in
results/estimates/compare-jetson-scientsbank-20261116-052730.json (docs/results/jetson-graders.md).
Fig. energy per answer and energy per extra correct answer, from the same file plus the thinking-on
rows of results/estimates/compare-thinking-scientsbank-20261120-142118.json (higher clocks, marked).
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

SRC = Path("results/estimates/compare-jetson-scientsbank-20261116-052730.json")
OUT = Path("docs/results/figures/jetson-three-graders.pdf")
# The three graders take categorical slots 1-3 (dataviz reference palette; 3 is the all-pairs cap for a scatter).
HERO = {"E2B tweaked (Oct 28 adapter)": ("E2B tweaked", "#2a78d6"),
        "E4B untouched": ("E4B untouched", "#eb6834"),
        "E2B untouched": ("E2B untouched", "#1baf7a")}
REF = "E4B Oct 28 adapter"
# Other E2B versions far enough from the adapter cluster to name; the rest stay unlabelled grey.
SHORT = {"E2B reason-first": "reason-first", "E2B adapter + kNN examples": "adapter + examples",
         "E2B + kNN examples": "untouched + examples"}
INK, MUTED, GREY, GRID = "#0b0b0b", "#52514e", "#a8a7a2", "#e4e3df"


def main() -> None:
    rows = json.loads(SRC.read_text())["rows"]
    for split in ("test_uq", "test_ud"):  # self-check: every hero and the reference ran on both splits
        names = {r["name"] for r in rows if r["split"] == split}
        assert set(HERO) | {REF} <= names, (split, set(HERO) | {REF} - names)

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": GRID,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=True)
    for ax, split, title in zip(axes, ("test_uq", "test_ud"), ("Unseen questions (test_uq)", "Unseen domains (test_ud)")):
        for r in (r for r in rows if r["split"] == split):
            x, y, name = r["j_per_answer"], r["accuracy"] * 100, r["name"]
            if name in HERO:
                label, color = HERO[name]
                ax.scatter(x, y, s=60, color=color, edgecolor="white", lw=1.5, zorder=4)
                left = label != "E2B untouched"  # left of the point: clear of the grey versions
                ax.annotate(label, (x, y), xytext=(-6 if left else 6, -3), ha="right" if left else "left",
                            textcoords="offset points", fontsize=8, color=INK, weight="bold")
            elif name == REF:
                ax.scatter(x, y, s=40, marker="D", facecolor="white", edgecolor=MUTED, lw=1.2, zorder=3)
                ax.annotate("E4B tweaked", (x, y), xytext=(6, 2), textcoords="offset points", fontsize=7, color=MUTED)
            else:
                ax.scatter(x, y, s=18, color=GREY, edgecolor="white", lw=0.8, zorder=2)
                if name in SHORT:
                    above = name == "E2B + kNN examples"
                    ax.annotate(SHORT[name], (x, y), xytext=(0, 5 if above else -9), textcoords="offset points",
                                fontsize=6.5, color=MUTED, ha="center")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([3, 4, 6, 10, 20, 40]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels(["3", "4", "6", "10", "20", "40"])
        ax.set_xlim(2.4, 55)
        ax.set_ylim(55, 83)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        ax.set_xlabel("Energy per answer (J, log scale)")
    axes[0].set_ylabel("3-way accuracy (%)")
    handles = [Line2D([], [], ls="", marker="o", ms=6, color=c, label=l) for l, c in HERO.values()]
    handles += [Line2D([], [], ls="", marker="D", ms=5, mfc="white", mec=MUTED, label="E4B tweaked (reference)"),
                Line2D([], [], ls="", marker="o", ms=4, color=GREY, label="other E2B versions")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(OUT)
    fig.savefig(OUT.with_suffix(".png"), dpi=200)
    print(OUT)


THINK = Path("results/estimates/compare-thinking-scientsbank-20261120-142118.json")
OUT_E = Path("docs/results/figures/jetson-energy.pdf")
# Rows top to bottom. A str is a group heading; a tuple is (plain label, name in its JSON, from the thinking file?, colour).
# Supervisor, 2026-12-02: make the figure easier to read. Same numbers; plain labels, groups, takeaway titles.
ENERGY_ROWS = [
    "The three graders",
    ("E2B untouched", "E2B untouched", False, "#1baf7a"),
    ("E2B tweaked (fine-tuned)", "E2B tweaked (Oct 28 adapter)", False, "#2a78d6"),
    ("E4B untouched (larger model)", "E4B untouched", False, "#eb6834"),
    ("E4B tweaked (reference)", "E4B Oct 28 adapter", False, MUTED),
    "Other ways to improve E2B",
    ("tweaked, short reason after label", "E2B label-first", False, GREY),
    ("tweaked, average of 5 adapters", "E2B soup (s0-s4)", False, GREY),
    ("tweaked, trained on 5 labels", "E2B 5-way s0", False, GREY),
    ("untouched + 4 similar examples", "E2B + kNN examples", False, GREY),
    ("untouched + 4 random examples", "E2B + random examples", False, GREY),
    ("tweaked + 4 similar examples", "E2B adapter + kNN examples", False, GREY),
    ("tweaked, reason before label", "E2B reason-first", False, GREY),
    "Thinking before answering*",
    ("E2B untouched, thinking", "E2B untouched", True, GREY),
    ("E2B tweaked, thinking", "Oct 28 adapter", True, GREY),
]
MAIN = {"E2B untouched", "E2B tweaked (fine-tuned)", "E4B untouched (larger model)", "E4B tweaked (reference)"}


def energy() -> None:
    """Two panels sharing rows: J per answer, and extra J per extra correct answer against untouched E2B."""
    off = {(r["name"], r["split"]): r for r in json.loads(SRC.read_text())["rows"]}
    on = {(r["name"], r["split"]): r for r in json.loads(THINK.read_text())["rows"] if r["thinking"]}
    base = {sp: off[("E2B untouched", sp)] for sp in ("test_uq", "test_ud")}
    rows = []  # (y, heading or None, label, j, per, think, colour)
    y = 0.0
    for item in ENERGY_ROWS:
        if isinstance(item, str):
            y -= 0.35 if rows else 0  # a little air above each group but the first
            rows.append((y, item, None, None, None, False, None))
            y -= 1
            continue
        label, name, think, colour = item
        rs = [(on if think else off)[(name, sp)] for sp in ("test_uq", "test_ud")]
        j = [r["j_per_answer"] for r in rs]
        per = [(r["j_per_answer"] - base[r["split"]]["j_per_answer"]) / (r["accuracy"] - base[r["split"]]["accuracy"])
               for r in rs] if name != "E2B untouched" or think else None
        rows.append((y, None, label, j, per, think, colour))
        y -= 1
    # self-check against the paper: adapter 9-11 J and E4B 31-41 J per extra correct answer
    per = {r[2]: r[4] for r in rows if r[2]}
    assert [round(x) for x in per["E2B tweaked (fine-tuned)"]] == [9, 11], per["E2B tweaked (fine-tuned)"]
    assert sorted(round(x) for x in per["E4B untouched (larger model)"]) == [31, 41], per["E4B untouched (larger model)"]

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.edgecolor": GRID, "hatch.color": "#ffffff",
                         "hatch.linewidth": 0.8, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": INK})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.16, 3.45), sharey=True)
    data = [r for r in rows if r[2]]
    for yy, _, label, j, p, think, colour in data:
        main = label in MAIN
        mean = sum(j) / 2
        a.barh(yy, mean, height=0.66, color=colour, hatch="////" if think else None, edgecolor="none")
        a.text(mean * 1.1, yy, f"{min(j):.1f}–{max(j):.1f} J" if max(j) - min(j) >= 0.1 else f"{mean:.1f} J",
               va="center", fontsize=7, color=INK if main else MUTED, weight="bold" if main else "normal")
        if p:
            dot = colour if colour != GREY else MUTED
            b.plot(p, [yy, yy], color=GRID, lw=3, solid_capstyle="round", zorder=1)
            b.scatter(p[0], yy, s=24, marker="o", color=dot, edgecolor="white", lw=0.6, zorder=3)
            b.scatter(p[1], yy, s=22, marker="s", color=dot, edgecolor="white", lw=0.6, zorder=3)
            b.text(max(p) * 1.45, yy, f"{min(p):,.0f}–{max(p):,.0f} J", va="center", fontsize=7,
                   color=INK if main else MUTED, weight="bold" if main else "normal")
        else:
            b.text(1.15, yy, "starting point", va="center", fontsize=7, color=MUTED, style="italic")
    for yy, head, *_ in rows:
        if head:  # group heading across the label column, plus a hairline across both panels
            a.annotate(head, (0, yy), xycoords=a.get_yaxis_transform(), xytext=(-118, 0), textcoords="offset points",
                       ha="left", va="center", fontsize=7.5, weight="bold", color=INK, annotation_clip=False)
            for ax in (a, b):
                ax.axhline(yy + 0.62, color=GRID, lw=0.6, zorder=0)
    a.set_yticks([r[0] for r in data], [r[2] for r in data])
    for t in a.get_yticklabels():
        t.set_color(INK if t.get_text() in MAIN else MUTED)
    a.set_ylim(min(r[0] for r in rows) - 0.6, 0.6)
    for ax, title, sub, xlabel, lim, ticks in (
            (a, "(a) Energy to grade one answer", "shorter is cheaper", "Joules per answer (log scale)",
             (2.5, 600), [3, 10, 30, 100, 300]),
            (b, "(b) Energy per extra correct answer", "the price of each accuracy gain over E2B untouched",
             "Extra joules per extra correct answer (log scale)", (1, 12000), [1, 10, 100, 1000, 10000])):
        ax.set_xscale("log")
        ax.set_xlim(*lim)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.set_title(title, loc="left", fontsize=8.5, color=INK, weight="bold", pad=13)
        ax.text(0, 1.012, sub, transform=ax.transAxes, fontsize=7, color=MUTED, va="bottom")
        ax.set_xlabel(xlabel)
    b.legend(handles=[Line2D([], [], ls="", marker="o", ms=4.5, color=MUTED, label="unseen questions"),
                      Line2D([], [], ls="", marker="s", ms=4.5, color=MUTED, label="unseen domains")],
             loc="upper right", frameon=False, fontsize=7, handletextpad=0.3)
    fig.text(0.01, 0.01, "*Thinking runs used higher GPU clocks (1,020 / 918 MHz) than the others (612 MHz), "
             "so their energy is approximate.", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0.0, 0.035, 1, 1), w_pad=1.2)
    fig.savefig(OUT_E)
    fig.savefig(OUT_E.with_suffix(".png"), dpi=200)
    print(OUT_E)


if __name__ == "__main__":
    main()
    energy()
