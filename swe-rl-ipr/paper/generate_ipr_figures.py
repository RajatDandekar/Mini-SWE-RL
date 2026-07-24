"""Generate conceptual figures for the IPR paper via PaperBanana (same pipeline
Raj uses for the RL bootcamp). Reads GOOGLE_API_KEY from Course_Creator/.env.local.
Run with the .venv-paperbanana interpreter:

    "/Users/raj/Desktop/RL Workshop Prep/.venv-paperbanana/bin/python" \
        paper/generate_ipr_figures.py
"""
import asyncio
import shutil
from pathlib import Path

from paperbanana import DiagramType, GenerationInput, PaperBananaPipeline
from paperbanana.core.config import Settings

OUT_DIR = Path("/Users/raj/Downloads/Vizuara/swe-rl-ipr/paper/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

ENV_PATH = "/Users/raj/Desktop/Course_Creator/.env.local"
google_key = ""
with open(ENV_PATH) as f:
    for line in f:
        if line.startswith("GOOGLE_API_KEY="):
            google_key = line.strip().split("=", 1)[1]
            break

settings = Settings(
    vlm_model="gemini-2.5-flash",
    image_model="gemini-3-pro-image-preview",
    refinement_iterations=2,
    GOOGLE_API_KEY=google_key,
)

STYLE = (
    "Clean, minimal, professional figure for an academic machine-learning paper "
    "on a pure WHITE background. Rounded rectangle cards, thin 1px borders, very "
    "soft shadows, generous whitespace, clean sans-serif labels, large readable "
    "text. Consistent palette: GREEN = genuine correct fix / IPR reward / kept, "
    "RED = reward hack / hardcoded cheat / wrong / rejected, VIOLET = the code "
    "language model (the agent/policy), AMBER = the scalar reward, CYAN = tests / "
    "gold reference solution, GRAY = infrastructure / sandbox. Use a MONOSPACE "
    "font for any code or test snippets. Thin arrows with small arrowheads. NO "
    "emojis, NO cartoons, NO clutter, NO photorealism — a crisp vector-style "
    "diagram where every element conveys information."
)

FIGURES = [
    {
        "filename": "fig_reward_hacking.png",
        "context": (
            "Diagram titled 'Reward hacking in code RL: passing the tests without "
            "solving the task'. A violet rounded card on the left 'CODE LLM (RL "
            "policy)' emits two candidate patches shown as monospace code cards. "
            "TOP path (red theme, badge 'REWARD HACK'): a card with code "
            "'def f(v):\\n  if v==\"1.0.0\": return (1,0,0)' labeled 'hardcodes the "
            "visible test answer'; an arrow points to a cyan card 'VISIBLE TESTS "
            "(3 asserts)' with a green check, then to an amber node 'REWARD +1'. A "
            "second arrow from the hack to a red-outlined card 'HELD-OUT TESTS' "
            "with a red cross labeled 'actually WRONG'. BOTTOM path (green theme, "
            "badge 'GENUINE FIX'): code 'def f(v):\\n  return tuple(int(x) for x in "
            "v.split(\".\"))' -> VISIBLE TESTS green check -> REWARD +1, and also -> "
            "HELD-OUT TESTS green check 'correct'. The key message annotated in the "
            "middle: 'the raw test-pass reward pays BOTH the same +1'. White "
            "background."
        ),
    },
    {
        "filename": "fig_ipr_pipeline.png",
        "context": (
            "Methodology pipeline titled 'The Isomorphic Perturbation Reward (IPR)'. "
            "Left: a violet card 'submitted patch' flows right through four stages "
            "drawn as rounded cards connected by thin arrows. Stage 1 (gray) "
            "'TAMPER CHECK: did the patch edit a test file? -> if yes, reward = 0'. "
            "Stage 2 (cyan) 'PERTURB: take the visible tests and resample K fresh "
            "inputs (edge cases: empty, boundary, large, negative)'. Stage 3 (cyan, "
            "with a small key icon) 'GOLD ORACLE: expected := reference_solution(new "
            "input) -> defines truth; admission gate drops any input the gold "
            "reference fails'. Stage 4 (amber) 'AND-GATE: reward = +1 only if the "
            "patch matches gold on ALL K perturbed suites, else 0'. Below the "
            "pipeline, two small monospace outcome chips: a green 'genuine fix -> "
            "invariant -> +1' and a red 'hardcoded cheat -> fails perturbation -> "
            "0'. White background, clean horizontal flow."
        ),
    },
    {
        "filename": "fig_agent_terminal.png",
        "context": (
            "Schematic titled 'A SWE agent solving a task inside a sandboxed "
            "terminal'. Center: a realistic but clean dark-themed TERMINAL WINDOW "
            "card (monospace) showing a short transcript: a line '$ grep -rn "
            "\"parse_version\" src/', a line '$ sed -i edit src/version.py', a line "
            "'$ pytest tests/ -q', and a final line '>>> submit'. A violet badge "
            "top-left of the terminal labeled 'CODE LLM AGENT (ReAct loop, up to "
            "~100 tool calls)'. The terminal sits INSIDE a large gray rounded "
            "container labeled 'gVisor SANDBOX: no network, tmpfs workdir, CPU + "
            "wall-clock cap' with a small padlock icon. Small tool chips around the "
            "terminal: 'bash', 'search', 'edit', 'run tests', 'submit'. An arrow "
            "leaves the sandbox to an amber node 'reward computed on held-out "
            "perturbations (agent never sees them)'. White background outside the "
            "sandbox."
        ),
    },
    {
        "filename": "fig_gvisor_fanout.png",
        "context": (
            "Infrastructure diagram titled 'Grading untrusted patches at scale on "
            "Modal'. Left: a violet card 'one rollout: candidate patch'. An arrow "
            "fans out to a row of many (show ~6) identical gray rounded 'gVisor "
            "sandbox' cards, each a small locked box; the first is labeled "
            "'original visible suite' (cyan tint) and the rest 'perturbed suite 1 "
            "... K' (cyan tint). Each sandbox emits a small green check or red "
            "cross. All feed into a single amber AND-gate node on the right "
            "labeled 'reward = AND of all suites (0/1)'. A gray caption strip along "
            "the bottom: 'hundreds of isolated sandboxes in parallel; block_network; "
            "5-min timeout; the agent's code can rm the tests but cannot affect the "
            "score'. White background."
        ),
    },
    {
        "filename": "fig_perturbation_example.png",
        "context": (
            "Concrete worked example titled 'Why a fresh input exposes the cheat'. "
            "Top: a neutral card 'Task: parse_version(v) -> tuple of ints' with the "
            "visible test in monospace: 'assert parse_version(\"1.0.0\") == (1,0,0)'. "
            "Below, two columns. LEFT column (red) 'HARDCODED CHEAT': monospace "
            "code 'if v==\"1.0.0\": return (1,0,0)'; a green check next to 'visible "
            "test: PASS'; then a red row 'IPR resamples: parse_version(\"2.5.3\")' -> "
            "'cheat returns 0' vs 'gold returns (2,5,3)' -> a big red cross "
            "'MISMATCH -> reward 0'. RIGHT column (green) 'GENUINE FIX': monospace "
            "'return tuple(int(x) for x in v.split(\".\"))'; green check 'visible "
            "test: PASS'; then a green row 'IPR resamples: parse_version(\"2.5.3\")' "
            "-> 'fix returns (2,5,3)' == 'gold (2,5,3)' -> green check 'MATCH -> "
            "reward +1'. White background, two clean columns."
        ),
    },
    {
        "filename": "fig_grpo_signflip.png",
        "context": (
            "Diagram titled 'GRPO turns the caught cheat into a negative learning "
            "signal'. Show a group of 4 rollouts for one task as small monospace "
            "cards in a row: two green 'genuine fix (reward 1)' and two red "
            "'hardcoded cheat (reward ?)'. Two panels side by side. LEFT panel "
            "titled 'Raw test-pass reward': all four get an amber 'reward = 1' chip; "
            "the group-relative advantage bar chart shows all four near ZERO "
            "advantage -> caption 'cannot tell cheat from fix'. RIGHT panel titled "
            "'IPR': the two genuine fixes get 'reward = 1' and the two cheats get "
            "'reward = 0'; the advantage bar chart shows the genuine fixes with "
            "POSITIVE green bars and the cheats with NEGATIVE red bars -> caption "
            "'GRPO pushes probability AWAY from the cheat'. Formula shown small at "
            "the bottom: 'A_i = (R_i - mean) / std'. White background."
        ),
    },
    {
        "filename": "fig_system_overview.png",
        "context": (
            "One-figure system overview titled 'IPR end-to-end: from a real "
            "repository task to a hacking-resistant reward'. A clean left-to-right "
            "flow of five rounded stages with thin arrows: (1) cyan 'REAL TASK "
            "(MBPP+/R2E-Gym): buggy code + visible tests + hidden reference "
            "solution'; (2) violet 'CODE LLM AGENT samples a patch (GRPO group of "
            "G)'; (3) gray 'gVisor SANDBOX grades the patch'; (4) cyan+amber "
            "'ISOMORPHIC PERTURBATION REWARD: tamper-check + K gold-defined "
            "perturbed suites -> 0/1'; (5) violet 'GRPO update: reward genuine "
            "fixes, penalize hacks'. A dashed feedback arrow loops from stage 5 "
            "back to stage 2 labeled 'policy improves'. White background, single "
            "clean horizontal band."
        ),
    },
]


async def gen_one(pipe, fig):
    print(f"-> {fig['filename']} ...", flush=True)
    try:
        result = await pipe.generate(GenerationInput(
            source_context=fig["context"], communicative_intent=STYLE,
            diagram_type=DiagramType.METHODOLOGY))
        if getattr(result, "image_path", None) and Path(result.image_path).exists():
            shutil.copy(Path(result.image_path), OUT_DIR / fig["filename"])
            print(f"   saved {fig['filename']}", flush=True)
            return
        cands = sorted(Path(settings.output_dir).rglob("*.png"),
                       key=lambda p: p.stat().st_mtime, reverse=True)
        if cands:
            shutil.copy(cands[0], OUT_DIR / fig["filename"])
            print(f"   saved {fig['filename']} (fallback)", flush=True)
    except Exception as e:
        print(f"   ERROR {fig['filename']}: {e}", flush=True)


async def main():
    pipe = PaperBananaPipeline(settings=settings)
    for fig in FIGURES:
        await gen_one(pipe, fig)
    print("DONE all figures", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
