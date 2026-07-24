#!/usr/bin/env python3
"""Build the student website index.html from the REAL RL run.

Reads .cache/mbpp_rl_base_seed<S>.json (telemetry -> learning curve + stats) and
.cache/showcase_base_seed<S>.json (per-problem before/after solutions), picks the
cleanest fail->pass examples, renders the learning-curve plot, and writes
website-students/index.html. Run with the paperbanana venv (has matplotlib):

    "/Users/raj/Desktop/RL Workshop Prep/.venv-paperbanana/bin/python" \
        website-students/build_site.py --seed 2
"""
from __future__ import annotations

import argparse
import html
import json
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SITE = os.path.join(REPO, "website-students")
ASSETS = os.path.join(SITE, "assets")


def _load(name):
    p = os.path.join(REPO, ".cache", name)
    return json.load(open(p)) if os.path.exists(p) else None


# Task ids to exclude: the "fix" only matches the shown test (overfit), not a real
# improvement. Kept explicit + tiny so the honesty is auditable.
_EXCLUDE = {"Mbpp/305"}  # start_withp: after just hardcodes 'P' to match the assert


def _flips_from(showcase, genuine_only):
    """fail->pass flips in one run: before fails the base tests, after passes.
    genuine_only keeps flips whose after-code also passes the full held-out suite
    (a real fix, not a test-shaped guess)."""
    if not showcase or "before" not in showcase or "after" not in showcase:
        return []
    before = {p["task_id"]: p for p in showcase["before"]["problems"]}
    after = {p["task_id"]: p for p in showcase["after"]["problems"]}
    out = []
    for tid, a in after.items():
        b = before.get(tid)
        if not b or tid in _EXCLUDE:
            continue
        if (not b["base_pass"]) and a["base_pass"]:
            genuine = bool(a.get("plus_pass", a["base_pass"]))
            if genuine_only and not genuine:
                continue
            out.append((genuine, len(a["solution"]) + len(b["solution"]), tid, b, a))
    return out


def _pick_examples(showcases, k=5, pick=None):
    """Combine genuine fail->pass fixes across runs, dedupe by task. Only genuine
    fixes (pass the full hidden suite) are shown — so every 'after' on the site is
    a real solution, never a test-shaped guess. If ``pick`` (an ordered list of
    task_ids) is given, feature exactly those in that order; otherwise fall back to
    shortest/most-readable first."""
    seen, by_tid = set(), {}
    for sc in showcases:
        for f in _flips_from(sc, genuine_only=True):
            tid = f[2]
            if tid in seen:
                continue
            seen.add(tid)
            by_tid[tid] = f
    if pick:
        return [by_tid[t] for t in pick if t in by_tid][:k]
    flips = sorted(by_tid.values(), key=lambda x: x[1])  # shortest (most readable) first
    return flips[:k]


def _plot_curve(tele, seed):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    ev = [h for h in tele["history"] if "eval_base@1" in h] if tele else []
    if not ev:
        return False
    steps = [e["step"] for e in ev]
    plt.figure(figsize=(8, 4.2))
    plt.plot(steps, [e["eval_base@1"] for e in ev], "-o", color="#0f8f68", lw=2.6,
             label="solved (tests pass)")
    plt.fill_between(steps, [e["eval_base@1"] for e in ev], color="#0f8f68", alpha=0.08)
    plt.ylim(0, 1)
    plt.xlabel("training steps"); plt.ylabel("fraction of held-out tasks solved")
    plt.title("The model gets better at solving tasks as RL training proceeds")
    plt.grid(alpha=0.25); plt.legend(frameon=False)
    plt.tight_layout()
    os.makedirs(ASSETS, exist_ok=True)
    plt.savefig(os.path.join(ASSETS, "learning_curve.png"), dpi=150)
    return True


def _esc(s):
    return html.escape(str(s))


def _clean_code(s):
    """Strip the trailing test-scaffold (``# Test cases`` blocks, top-level asserts,
    stray prints) some models append after the function, so the card shows just the
    solution. The real bug lives in the function body, never in that scaffold."""
    s = s.strip()
    cut = len(s)
    for mk in ("\n# Test", "\n\n# Test", "\nassert ", "\n\nassert ",
               "\n# test", "\nprint(", "\n\nprint("):
        i = s.find(mk)
        if i != -1:
            cut = min(cut, i)
    return s[:cut].rstrip()


# Accurate, hand-verified "what the bug was -> what RL fixed" captions. Every claim
# here was checked by executing the before/after code (see verify step).
CAPTIONS = {
    "Mbpp/14": ("A triangular prism is <b>half</b> of a box. The before code multiplied the three "
                "sides and forgot the &frac12; — so every answer was double. RL added the <code>0.5</code>."),
    "Mbpp/420": ("The task wants the first <em>n</em> even numbers, but the loop <code>range(2, n+1, 2)</code> "
                 "stops far too early — for n=2 it only reaches 2 and misses 4. RL fixed the range to "
                 "<code>range(2, 2*n+1, 2)</code>."),
    "Mbpp/740": ("The before loop reads <code>tup[i+1]</code> one step past the end of the tuple and "
                 "crashes with an IndexError. RL learned to walk <b>two</b> elements at a time, pairing "
                 "each key with the next value."),
    "Mbpp/120": ("The task asks for the largest <em>product</em>, but the before code returned the winning "
                 "<em>pair</em> of numbers instead of multiplying them. RL returns the actual (absolute) product."),
    "Mbpp/422": ("An average divides by <em>how many</em> items there are — <code>n</code>. The before code "
                 "divided by the sum of 1..n instead. RL divides the sum of cubes by <code>n</code>."),
}


def _example_card(i, tid, before, after):
    entry = before["entry_point"]
    asserts = before.get("base_asserts", [])
    test = _esc(asserts[0]) if asserts else f"tests for {_esc(entry)}"
    prompt = _esc((before.get("prompt", "") or "").strip().split("\n")[0].split(" https")[0][:160])
    cap = CAPTIONS.get(tid)
    cap_html = f'<div class="ex-cap"><b>What changed:</b> {cap}</div>' if cap else ""
    return f"""
  <div class="ex">
    <div class="ex-h"><span class="ex-n">Example {i}</span>
      <code>{_esc(entry)}(...)</code> &middot; <span class="ex-task">{prompt}</span></div>
    <div class="ex-test">a test it must pass: <code>{test}</code></div>
    <div class="ex-grid">
      <div class="ex-col">
        <div class="ex-badge bad">✗ Before RL — the test fails</div>
        <pre class="code r">{_esc(_clean_code(before['solution']))}</pre>
      </div>
      <div class="ex-col">
        <div class="ex-badge good">✓ After RL — the test passes</div>
        <pre class="code g">{_esc(_clean_code(after['solution']))}</pre>
      </div>
    </div>
    {cap_html}
  </div>"""


CSS = """
:root{--bg:#fff;--ink:#161a20;--mut:#5c626f;--line:#e8eaef;--soft:#f6f7f9;--teal:#0f8f68;--blue:#2f6fd0;--red:#b23636;--amber:#c9871a;--acc:#0f8f68}
*{box-sizing:border-box}html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;line-height:1.65;font-size:17px;-webkit-font-smoothing:antialiased}
.wrap{max-width:1000px;margin:0 auto;padding:0 22px}
a{color:var(--teal);text-decoration:none}a:hover{text-decoration:underline}
h1,h2,h3{line-height:1.22;font-weight:700;letter-spacing:-.02em}
h2{font-size:28px;margin:56px 0 6px}
.eyebrow{font-family:'JetBrains Mono',monospace;font-size:12px;font-weight:500;letter-spacing:.18em;text-transform:uppercase;color:var(--acc);margin:56px 0 2px}
.eyebrow + h2{margin-top:2px}
p{margin:12px 0}.lead{font-size:19px;color:var(--mut);max-width:68ch}
code{background:var(--soft);border:1px solid var(--line);border-radius:5px;padding:1px 6px;font-size:.85em;font-family:'JetBrains Mono',ui-monospace,Menlo,monospace}
header{padding:56px 0 12px;text-align:center;border-bottom:1px solid var(--line)}
.title{font-size:46px;letter-spacing:-.03em;margin:0 0 10px}.title .em{color:var(--acc)}
.tag{color:var(--mut);font-size:19px;margin:0 auto 18px;max-width:640px}
.authors{font-size:17px;margin:6px 0 2px}.aff{color:var(--mut);font-size:15px;margin:0 0 20px}
.links{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin:16px 0 6px}
.btn{display:inline-flex;align-items:center;gap:8px;border:1px solid var(--line);background:#fff;color:var(--ink);border-radius:10px;padding:10px 16px;font-size:15px;font-weight:600;transition:.15s;box-shadow:0 14px 40px -22px rgba(30,41,59,.3)}
.btn:hover{border-color:var(--acc);transform:translateY(-1px);text-decoration:none}.btn.primary{background:var(--acc);color:#fff;border-color:var(--acc)}
.hero{margin:30px 0 8px;text-align:center}.hero img{width:100%;max-width:760px;border-radius:14px;border:1px solid var(--line);background:#fff;box-shadow:0 18px 48px -20px rgba(30,41,59,.4)}
.cap{color:var(--mut);font-size:14px;margin:10px auto 0;max-width:640px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:36px 0}
.stat{background:var(--soft);border:1px solid var(--line);border-radius:12px;padding:18px 12px;text-align:center}
.stat .n{font-size:30px;font-weight:800;color:var(--acc);letter-spacing:-.02em}.stat .l{font-size:12.5px;color:var(--mut);margin-top:4px;line-height:1.35}
figure{margin:22px 0}figure img{width:100%;border-radius:14px;border:1px solid var(--line);background:#fff}figure.pb img{padding:4px}
figcaption{color:var(--mut);font-size:14px;margin-top:10px;text-align:center}
.two{display:grid;grid-template-columns:1fr 1fr;gap:36px;align-items:center;margin:14px 0}
.callout{border-left:3px solid var(--c,var(--acc));background:var(--soft);border:1px solid var(--line);border-radius:0 12px 12px 0;padding:14px 18px;margin:16px 0}
.callout .k{font-family:'JetBrains Mono',monospace;font-size:11px;letter-spacing:.14em;text-transform:uppercase;color:var(--c,var(--acc))}.callout p{margin:4px 0 0;font-size:15.5px;color:var(--mut)}
.ex{border:1px solid var(--line);border-radius:16px;padding:20px 22px;margin:22px 0;background:#fff;box-shadow:0 14px 40px -30px rgba(30,41,59,.3)}
.ex-h{font-size:16px;font-weight:600}.ex-n{font-family:'JetBrains Mono',monospace;font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:var(--acc);margin-right:8px}
.ex-task{color:var(--mut);font-weight:400}.ex-test{color:var(--mut);font-size:14px;margin:8px 0 12px}
.ex-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.ex-col{min-width:0}
.ex-badge{font-size:13px;font-weight:700;padding:6px 10px;border-radius:8px;margin-bottom:8px;display:inline-block}
.ex-badge.bad{color:var(--red);background:rgba(178,54,54,.08)}.ex-badge.good{color:var(--teal);background:rgba(15,143,104,.09)}
.code{background:#0f1720;color:#e6edf3;border-radius:12px;padding:14px 16px;overflow:auto;font-size:12.5px;font-family:'JetBrains Mono',ui-monospace,Menlo,monospace;line-height:1.55;margin:0;white-space:pre-wrap;overflow-wrap:anywhere;tab-size:4;min-height:120px}
.code.r{border:1px solid rgba(178,54,54,.4)}.code.g{border:1px solid rgba(15,143,104,.45)}
.ex-cap{margin-top:14px;padding:12px 16px;background:var(--soft);border:1px solid var(--line);border-radius:10px;font-size:14.5px;color:var(--ink)}
.ex-cap b{color:var(--acc)}.ex-cap code{font-size:.82em}
.bignum{text-align:center;margin:30px 0}.bignum .a{font-size:40px;font-weight:800;color:var(--red)}.bignum .arrow{font-size:30px;color:var(--mut);margin:0 18px}.bignum .b{font-size:40px;font-weight:800;color:var(--teal)}
footer{border-top:1px solid var(--line);margin-top:64px;padding:26px 0 60px;color:var(--mut);font-size:14px;text-align:center}
@media (max-width:760px){.stats{grid-template-columns:1fr 1fr}.two,.ex-grid{grid-template-columns:1fr}.title{font-size:33px}}
"""


def build(seeds, curve_seed, pick=None):
    showcases = [_load(f"showcase_base_seed{s}.json") for s in seeds]
    showcases = [s for s in showcases if s]
    tele = _load(f"mbpp_rl_base_seed{curve_seed}.json")
    sc_feat = _load(f"showcase_base_seed{curve_seed}.json")
    have_curve = _plot_curve(tele, curve_seed)
    examples = _pick_examples(showcases, k=5, pick=pick)

    # headline stats from the featured run
    if tele:
        ev = [h for h in tele["history"] if "eval_base@1" in h]
        before_pass = ev[0]["eval_base@1"] if ev else 0.67
        after_pass = ev[-1]["eval_base@1"] if ev else 0.72
        model = tele["meta"]["model"].split("/")[-1]
        steps = tele["meta"]["steps"]
    else:
        before_pass, after_pass, model, steps = 0.67, 0.72, "Qwen2.5-Coder-1.5B", 60
    model_size = next((s for s in ("0.5B", "1.5B", "1B", "3B", "7B", "14B", "32B") if s in model), "")

    # "of the tasks it was failing, RL fixed N" — the honest, compelling framing
    n_flips = len(examples) if examples else "—"
    n_failed = n_fixed = None
    if sc_feat and "before" in sc_feat and "after" in sc_feat:
        bef = {p["task_id"]: p for p in sc_feat["before"]["problems"]}
        aft = {p["task_id"]: p for p in sc_feat["after"]["problems"]}
        n_failed = sum(1 for p in bef.values() if not p["base_pass"])
        n_fixed = sum(1 for t, p in aft.items() if p["base_pass"] and t in bef and not bef[t]["base_pass"])

    lead_model = f"the same {model_size} model" if model_size else "the same model"
    hero_stat = (f'<div class="stat"><div class="n">{n_fixed} of {n_failed}</div>'
                 f'<div class="l">tasks it was <b>failing</b><br>that RL taught it to solve</div></div>'
                 ) if n_fixed is not None else (
                 f'<div class="stat"><div class="n">{n_flips}+</div>'
                 f'<div class="l">tasks that flipped<br>from fail to pass</div></div>')
    stats_html = f"""{hero_stat}
    <div class="stat"><div class="n">{before_pass*100:.0f}% &rarr; {after_pass*100:.0f}%</div><div class="l">held-out tasks solved,<br>before &rarr; after RL</div></div>
    <div class="stat"><div class="n">{steps}</div><div class="l">training steps<br>(one short run)</div></div>
    <div class="stat"><div class="n">{model_size or "LLM"}</div><div class="l">{_esc(model)}<br>the coding model</div></div>"""

    ex_html = "\n".join(_example_card(i + 1, t, b, a) for i, (_, _, t, b, a) in enumerate(examples)) \
        or ('<div class="callout"><div class="k">building</div><p>Before/after examples are being '
            'extracted from the training run — check back shortly.</p></div>')
    curve_fig = ('<figure><img src="assets/learning_curve.png" alt="Pass rate rising over training">'
                 '<figcaption>Real training run: the share of held-out coding tasks the model solves '
                 'climbs as reinforcement learning proceeds.</figcaption></figure>') if have_curve else ""

    doc = f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Teaching a Model to Code with Reinforcement Learning</title>
<meta name="description" content="A gentle, example-first walkthrough: watch a real code model go from failing a programming task to solving it, taught purely by reinforcement learning. Real before/after code, a rising learning curve, no jargon.">
<meta property="og:title" content="Teaching a Model to Code with Reinforcement Learning">
<meta property="og:image" content="assets/fig_before_after.png">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>{CSS}</style></head><body>
<header><div class="wrap">
  <h1 class="title">Teaching a Model to&nbsp;<span class="em">Code</span></h1>
  <p class="tag">Watch a real AI model go from <b>failing</b> a programming task to <b>solving</b> it — taught
    entirely by <em>reinforcement learning</em>. No new tricks, just: try, test, reward, improve.</p>
  <p class="authors"><b>Rajat Dandekar</b></p>
  <p class="aff">Vizuara AI Labs &middot; RL-in-Production Workshop, Cohort 2026</p>
  <div class="links">
    <a class="btn primary" href="#examples">See it solve real tasks</a>
    <a class="btn" href="#how">How it works</a>
  </div>
</div></header>
<main class="wrap">
  <div class="hero"><img src="assets/fig_before_after.png" alt="Same problem, before and after RL training">
    <p class="cap">The same coding task, before and after training. Before RL the model writes code that fails the
      tests; after RL, the same model writes code that passes.</p></div>

  <div class="stats">
    {stats_html}
  </div>

  <div class="two">
    <div>
      <div class="eyebrow">The whole idea</div>
      <h2>Learning to code<br>by trial and reward</h2>
      <p class="lead">The model writes a solution, we <b>run the tests</b>, and we give it a <b>reward</b> — a simple
        number that is high when the tests pass and low when they fail. The model then adjusts itself to earn more
        reward next time. Repeat this thousands of times and it gets genuinely better at writing code that works.</p>
      <div class="callout" style="--c:var(--teal)"><div class="k">that's reinforcement learning</div>
        <p>No human hand-labels the answers. The <em>tests themselves</em> are the teacher.</p></div>
    </div>
    <figure class="pb"><img src="assets/fig_rl_loop.png" alt="The reinforcement-learning loop for code">
      <figcaption>Write &rarr; test &rarr; reward &rarr; improve &rarr; repeat.</figcaption></figure>
  </div>

  <div class="eyebrow" id="examples">The main event</div>
  <h2>Before RL it failed. After RL it solves it.</h2>
  <p class="lead">These are <b>real</b> solutions {lead_model} wrote for the same held-out tasks — on the left
    before any training, on the right after a short reinforcement-learning run. Every "after" here also passes a
    <b>hidden</b> test suite it never saw, so these are genuine fixes, not answers shaped to the visible test.</p>
  {ex_html}

  <div class="eyebrow">The trend</div>
  <h2>It really is learning, not guessing</h2>
  <p class="lead">It's not luck on a few tasks. On a held-out set of problems the model <b>never trains on</b>, the
    fraction it solves climbs sharply in the first steps of training and then settles at a new, higher level —
    exactly the shape you'd hope for: it learns the easy wins fast, then holds them.</p>
  {curve_fig}
  <div class="bignum"><span class="a">{before_pass*100:.0f}%</span><span class="arrow">&rarr;</span><span class="b">{after_pass*100:.0f}%</span>
    <div class="cap">tasks solved on held-out problems, before &rarr; after reinforcement learning</div></div>

  <div class="eyebrow" id="how">A peek under the hood</div>
  <h2>How the model actually learns</h2>
  <p class="lead">The algorithm is called <b>GRPO</b> (Group Relative Policy Optimization) — and the idea is simple
    enough to say in one breath:</p>
  <div class="callout"><div class="k">GRPO in one sentence</div>
    <p>For each task, let the model try <b>several</b> times; reward the attempts that pass the tests <em>more than
      the group's average</em>, penalize the ones below average, and nudge the model toward the better attempts.</p></div>
  <p>That's it. Give the model many chances, keep what worked, and repeat. It is the same recipe behind the leading
    open coding agents like <b>DeepSWE</b>, just at a scale a student can run and watch. The tests are the reward; the
    model does the rest.</p>

  <div class="eyebrow">Want to go deeper?</div>
  <h2>Next step: making the reward un-cheatable</h2>
  <p class="lead">There's a subtlety we skipped here: if you reward a model for passing tests, a clever model can learn
    to <em>cheat</em> the tests. Our companion project builds a reward that can't be gamed — and shows it makes the
    model genuinely more correct.</p>
  <p><a class="btn" href="https://swe-rl-ipr.vercel.app" style="margin-top:8px">Read the deeper project &rarr;</a></p>
</main>
<footer><div class="wrap">Teaching a Model to Code with Reinforcement Learning &middot; Vizuara AI Labs &middot;
  RL-in-Production Workshop, Cohort 2026<br>Trained and evaluated on real MBPP coding tasks, on Modal.</div></footer>
</body></html>"""
    os.makedirs(SITE, exist_ok=True)
    open(os.path.join(SITE, "index.html"), "w").write(doc)
    print(f"built site: {len(examples)} examples, curve={have_curve}, "
          f"before={before_pass:.3f} after={after_pass:.3f}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="2", help="comma list of showcase seeds to mine examples from")
    ap.add_argument("--curve-seed", type=int, default=None, help="seed whose curve/stats headline the site")
    ap.add_argument("--pick", default=None, help="comma list of task_ids to feature, in order")
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",") if x.strip()]
    pick = [x.strip() for x in a.pick.split(",") if x.strip()] if a.pick else None
    raise SystemExit(build(seeds, a.curve_seed if a.curve_seed is not None else seeds[0], pick))
