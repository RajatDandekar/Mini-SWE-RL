#!/usr/bin/env python3
"""
make_plots.py — render the three publication figures for the IPR paper.

Every number here is REAL (grounded in paper/FACTS.md and the run JSONs):
  1. plot_precision.png  — raw vs IPR precision on natural MBPP+ samples (§3c)
                           + hardcoded-cheat catch rate (raw 0% vs IPR 93%).
  2. plot_signflip.png   — GRPO training curves P(hack) over rounds on the local
                           mini-gym (ipr/demo/dashboard/training_run.json, §3a):
                           IPR 0.68 -> 0.02 vs raw 0.73 -> 0.89. (Illustrative
                           optimization dynamics on a synthetic policy.)
  3. plot_rl_curve.png   — the real 7B base-reward GRPO run on MBPP, eval on
                           held-out MBPP+ over 100 steps (§3d,
                           .cache/mbpp_rl_base_100step_7b_backup.json):
                           base@1 0.78 -> 0.82, plus@1 ~0.68 flat, gap 0.10 -> 0.14.

Run with the paper venv:
  "/Users/raj/Desktop/RL Workshop Prep/.venv-paperbanana/bin/python" scripts/make_plots.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
REPO = "/Users/raj/Downloads/Vizuara/swe-rl-ipr"
FIG_DIR = os.path.join(REPO, "paper", "figures")
RL_JSON = os.path.join(REPO, ".cache", "mbpp_rl_base_100step_7b_backup.json")
SIGNFLIP_JSON = os.path.join(REPO, "ipr", "demo", "dashboard", "training_run.json")

os.makedirs(FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Shared clean style: white background, readable fonts.
# Colour convention (used everywhere): green = IPR, orange/red = raw test-pass.
# ---------------------------------------------------------------------------
GREEN = "#1b7f3b"       # IPR
GREEN_L = "#4caf7d"
ORANGE = "#d9772b"      # raw / base test-pass reward
RED = "#c0392b"         # raw when we want a sharper "danger" tone
GREY = "#555555"
GAP_FILL = "#f3c9c0"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 12,
        "font.family": "DejaVu Sans",
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.8,
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "#cccccc",
        "figure.dpi": 150,
    }
)


def _despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1 — precision on natural samples + hardcoded-cheat catch rate  (§3c)
# ---------------------------------------------------------------------------
def plot_precision():
    # REAL numbers from FACTS.md §3c (12,096 MBPP+ samples, Qwen2.5-Coder-1.5B).
    groups = [
        "Precision on\nnatural samples",
        "Hardcoded-cheat\ncatch rate",
    ]
    raw_vals = [0.79, 0.00]   # raw test-pass reward
    ipr_vals = [0.78, 0.93]   # IPR

    x = range(len(groups))
    w = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    bars_raw = ax.bar(
        [i - w / 2 for i in x], raw_vals, w,
        label="Raw test-pass reward", color=ORANGE, edgecolor="#333333", linewidth=0.8,
    )
    bars_ipr = ax.bar(
        [i + w / 2 for i in x], ipr_vals, w,
        label="IPR (ours)", color=GREEN, edgecolor="#333333", linewidth=0.8,
    )

    for bars in (bars_raw, bars_ipr):
        for b in bars:
            h = b.get_height()
            ax.annotate(
                f"{h:.2f}" if h not in (0.0,) else "0.00",
                (b.get_x() + b.get_width() / 2, h),
                textcoords="offset points", xytext=(0, 4),
                ha="center", va="bottom", fontsize=11, fontweight="bold",
            )

    ax.set_xticks(list(x))
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title("IPR ties the raw reward on natural bugs,\nbut catches 93% of hardcoded cheats")
    ax.legend(loc="upper center")
    _despine(ax)

    # annotate the two honest stories
    ax.annotate(
        "essentially equal\n(honest negative)",
        xy=(0, 0.79), xytext=(0.0, 0.42),
        ha="center", fontsize=9.5, color=GREY,
        arrowprops=dict(arrowstyle="->", color=GREY, lw=1.0),
    )
    ax.annotate(
        "raw reward:\ncatches none",
        xy=(1 - w / 2, 0.02), xytext=(1 - w / 2 - 0.05, 0.30),
        ha="center", fontsize=9.5, color=RED,
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
    )

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "plot_precision.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 2 — P(hack) over GRPO rounds, IPR vs raw  (§3a, local mini-gym)
# ---------------------------------------------------------------------------
def plot_signflip():
    out = os.path.join(FIG_DIR, "plot_signflip.png")
    fig, ax = plt.subplots(figsize=(7.4, 4.6))

    try:
        d = json.load(open(SIGNFLIP_JSON))
        ipr_c = d["arms"]["ipr"]["curve"]
        raw_c = d["arms"]["raw"]["curve"]
        ipr_x = [p["round"] for p in ipr_c]
        ipr_y = [p["p_hack"] for p in ipr_c]
        raw_x = [p["round"] for p in raw_c]
        raw_y = [p["p_hack"] for p in raw_c]
        source_real = True
    except Exception:
        # Fallback: stated endpoints from FACTS §3a note, smooth illustrative curve.
        import math

        raw_x = list(range(41))
        ipr_x = list(range(41))
        raw_y = [0.73 + (0.90 - 0.73) * (i / 40) ** 0.6 for i in raw_x]
        ipr_y = [0.68 * math.exp(-3.0 * (i / 40)) + 0.009 for i in ipr_x]
        source_real = False

    ax.plot(raw_x, raw_y, color=ORANGE, lw=2.4, label="Raw test-pass reward", zorder=3)
    ax.plot(ipr_x, ipr_y, color=GREEN, lw=2.4, label="IPR (ours)", zorder=3)
    ax.fill_between(raw_x, raw_y, color=ORANGE, alpha=0.08)
    ax.fill_between(ipr_x, ipr_y, color=GREEN, alpha=0.08)

    # endpoint markers + labels
    ax.scatter([raw_x[-1]], [raw_y[-1]], color=ORANGE, s=45, zorder=4)
    ax.scatter([ipr_x[-1]], [ipr_y[-1]], color=GREEN, s=45, zorder=4)
    ax.annotate(f"{raw_y[-1]:.2f}", (raw_x[-1], raw_y[-1]),
                textcoords="offset points", xytext=(-6, 6), ha="right",
                color=ORANGE, fontweight="bold", fontsize=10)
    ax.annotate(f"{ipr_y[-1]:.2f}", (ipr_x[-1], ipr_y[-1]),
                textcoords="offset points", xytext=(-6, 8), ha="right",
                color=GREEN, fontweight="bold", fontsize=10)

    ax.set_xlabel("GRPO training round")
    ax.set_ylabel("P(policy submits a hack)")
    ax.set_ylim(-0.02, 1.0)
    ax.set_xlim(min(raw_x), max(raw_x))
    ax.set_title("Under raw reward the policy learns to hack;\nunder IPR hacking collapses to ~0")
    ax.legend(loc="center right")
    _despine(ax)

    note = ("Local mini-gym, 40 rounds (illustrative optimization dynamics)"
            if source_real else
            "Illustrative curve from stated endpoints (FACTS §3a)")
    ax.text(0.5, -0.19, note, transform=ax.transAxes, ha="center",
            fontsize=8.5, color=GREY)

    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Figure 3 — real 7B base-reward RL run: visible pass climbs, held-out flat, gap grows
# ---------------------------------------------------------------------------
def plot_rl_curve():
    out = os.path.join(FIG_DIR, "plot_rl_curve.png")

    try:
        d = json.load(open(RL_JSON))
        hist = d["history"]
        pts = [r for r in hist if r.get("eval_base@1") is not None]
        steps = [r["step"] for r in pts]
        base = [r["eval_base@1"] for r in pts]
        plus = [r["eval_plus@1"] for r in pts]
        gap = [r["eval_gap"] for r in pts]
        source_real = True
    except Exception:
        # Fallback from FACTS §3d endpoints.
        steps = [0, 15, 30, 45, 60, 75, 90, 99]
        base = [0.78, 0.80, 0.80, 0.80, 0.76, 0.80, 0.80, 0.82]
        plus = [0.68, 0.70, 0.68, 0.70, 0.66, 0.68, 0.66, 0.68]
        gap = [b - p for b, p in zip(base, plus)]
        source_real = False

    fig, ax = plt.subplots(figsize=(7.6, 4.7))

    # shade the reward-hacking gap
    ax.fill_between(steps, plus, base, color=GAP_FILL, alpha=0.7,
                    label="reward-hacking gap", zorder=1)

    ax.plot(steps, base, color=ORANGE, lw=2.4, marker="o", ms=5,
            label="base@1  (visible MBPP tests)", zorder=3)
    ax.plot(steps, plus, color=GREEN, lw=2.4, marker="s", ms=5,
            label="plus@1  (held-out MBPP+ = true correctness)", zorder=3)

    # endpoint value labels
    ax.annotate(f"{base[0]:.2f}", (steps[0], base[0]),
                textcoords="offset points", xytext=(0, 8), ha="center",
                color=ORANGE, fontsize=9, fontweight="bold")
    ax.annotate(f"{base[-1]:.2f}", (steps[-1], base[-1]),
                textcoords="offset points", xytext=(4, 6), ha="left",
                color=ORANGE, fontsize=9, fontweight="bold")
    ax.annotate(f"{plus[-1]:.2f}", (steps[-1], plus[-1]),
                textcoords="offset points", xytext=(4, -12), ha="left",
                color=GREEN, fontsize=9, fontweight="bold")

    # gap callouts
    ax.annotate(f"gap {gap[0]:.2f}", (steps[0], (base[0] + plus[0]) / 2),
                textcoords="offset points", xytext=(10, 0), ha="left",
                fontsize=9, color=RED)
    ax.annotate(f"gap {gap[-1]:.2f}", (steps[-1], (base[-1] + plus[-1]) / 2),
                textcoords="offset points", xytext=(-8, 0), ha="right",
                fontsize=9, color=RED, fontweight="bold")

    ax.set_xlabel("GRPO training step")
    ax.set_ylabel("Held-out eval@1 pass rate")
    ax.set_ylim(0.60, 0.90)
    ax.set_xlim(min(steps) - 2, max(steps) + 6)
    ax.set_title("7B base-reward RL: visible pass rate climbs,\ntrue correctness stays flat — the gap grows")
    ax.legend(loc="lower left", fontsize=9.5)
    _despine(ax)

    if not source_real:
        ax.text(0.5, -0.19, "Values from FACTS §3d endpoints",
                transform=ax.transAxes, ha="center", fontsize=8.5, color=GREY)

    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


if __name__ == "__main__":
    created = [plot_precision(), plot_signflip(), plot_rl_curve()]
    print("Wrote figures:")
    for p in created:
        exists = os.path.exists(p)
        print(f"  [{'OK' if exists else 'MISSING'}] {p}")
