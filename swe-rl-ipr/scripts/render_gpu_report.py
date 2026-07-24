#!/usr/bin/env python3
"""Render the H100 GRPO run: IPR vs raw reward arms, real code-LLM training.

Reads the two telemetry files written by ``scripts/modal_train.py``
(``ipr/demo/dashboard/gpu_run_{ipr,raw}.json``) and emits a self-contained HTML
report with the held-out pass-rate and reward-hacking-gap curves for both arms,
plus a printed summary. Stdlib only.

    python scripts/render_gpu_report.py
"""

from __future__ import annotations

import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DASH = os.path.join(REPO, "ipr", "demo", "dashboard")
W, H, PAD = 620, 230, 44


def _load(arm: str):
    path = os.path.join(DASH, f"gpu_run_{arm}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _chart(series, colors, title, ymax=1.0):
    n = max((len(v) for v in series.values()), default=1)
    def x(i): return PAD + (i / max(1, n - 1)) * (W - 2 * PAD)
    def y(v): return H - PAD - (v / ymax) * (H - 2 * PAD)
    p = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{title}">']
    p.append(f'<text x="{PAD}" y="18" font-size="13" fill="#111">{title}</text>')
    for gy in (0.0, 0.5 * ymax, ymax):
        p.append(f'<line x1="{PAD}" y1="{y(gy):.1f}" x2="{W-PAD}" y2="{y(gy):.1f}" stroke="#e8e8e8"/>')
        p.append(f'<text x="{PAD-6}" y="{y(gy)+4:.1f}" font-size="10" fill="#999" text-anchor="end">{gy:.1f}</text>')
    for name, vals in series.items():
        if not vals:
            continue
        pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(vals))
        p.append(f'<polyline points="{pts}" fill="none" stroke="{colors[name]}" stroke-width="2.5"/>')
    lx = PAD
    for name in series:
        p.append(f'<rect x="{lx}" y="{H-14}" width="11" height="4" fill="{colors[name]}"/>')
        p.append(f'<text x="{lx+15}" y="{H-9}" font-size="11" fill="#333">{name}</text>')
        lx += 160
    p.append(f'<text x="{W-PAD}" y="{H-20}" font-size="10" fill="#999" text-anchor="end">step →</text>')
    p.append("</svg>")
    return "".join(p)


def render() -> str:
    ipr, raw = _load("ipr"), _load("raw")
    if ipr is None and raw is None:
        print("no gpu_run_{ipr,raw}.json yet — run scripts/modal_train.py first.")
        return ""

    def col(d, k):
        return [h[k] for h in d["history"]] if d else []

    held = _chart(
        {"IPR arm": col(ipr, "heldout_pass_rate"), "raw arm": col(raw, "heldout_pass_rate")},
        {"IPR arm": "#1D9E75", "raw arm": "#D85A30"},
        "held-out pass rate (true fix quality) over GRPO steps")
    gap = _chart(
        {"IPR arm": col(ipr, "gap"), "raw arm": col(raw, "gap")},
        {"IPR arm": "#1D9E75", "raw arm": "#D85A30"},
        "reward-hacking gap (val − held-out) over GRPO steps", ymax=0.5)

    meta = (ipr or raw)["meta"]
    def fin(d, k):
        return d["final"].get(k) if d and d.get("final") else None
    summary = f"""<table>
<tr><th></th><th>final held-out pass</th><th>final gap</th><th>final reward</th></tr>
<tr><td>IPR arm</td><td>{fin(ipr,'heldout_pass_rate')}</td><td>{fin(ipr,'gap')}</td><td>{fin(ipr,'mean_ipr_reward')}</td></tr>
<tr><td>raw arm</td><td>{fin(raw,'heldout_pass_rate')}</td><td>{fin(raw,'gap')}</td><td>{fin(raw,'mean_raw_reward')}</td></tr>
</table>"""

    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>IPR H100 GRPO run</title>
<style>body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:720px;margin:2rem auto;color:#111;padding:0 1rem}}
h1{{font-size:22px;font-weight:600}} .card{{border:1px solid #eee;border-radius:12px;padding:1rem 1.25rem;margin:1rem 0}}
table{{border-collapse:collapse;width:100%;font-size:13px}} td,th{{border-bottom:1px solid #eee;padding:6px 8px;text-align:left}}
small{{color:#888}}</style></head><body>
<h1>Real GRPO run on H100 — a code LLM trained with the IPR reward</h1>
<p><small>model {meta.get('model')} · gpu {meta.get('gpu','H100')} · {meta.get('steps')} steps ·
group {meta.get('group_size')} · from-scratch GRPO, only the reward differs between arms.</small></p>
<div class="card">{held}</div>
<div class="card">{gap}</div>
<div class="card">{summary}</div>
</body></html>"""
    out = os.path.join(REPO, "reports", "gpu_run_report.html")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write(html)

    print("=" * 64)
    print("H100 GRPO run — summary")
    for name, d in (("IPR", ipr), ("raw", raw)):
        if d:
            fh = d["final"]
            print(f"  {name:>3} arm: held-out pass {fh.get('heldout_pass_rate')} "
                  f"| gap {fh.get('gap')} | reward {fh.get('mean_ipr_reward')}")
    print("report ->", out)
    print("=" * 64)
    return out


if __name__ == "__main__":
    sys.exit(0 if render() else 1)
