"""Two simple, student-friendly concept figures via PaperBanana."""
import asyncio, shutil
from pathlib import Path
from paperbanana import DiagramType, GenerationInput, PaperBananaPipeline
from paperbanana.core.config import Settings

OUT = Path("/Users/raj/Downloads/Vizuara/swe-rl-ipr/website-students/assets")
OUT.mkdir(parents=True, exist_ok=True)
key = ""
for line in open("/Users/raj/Desktop/Course_Creator/.env.local"):
    if line.startswith("GOOGLE_API_KEY="):
        key = line.strip().split("=", 1)[1]; break
settings = Settings(vlm_model="gemini-2.5-flash", image_model="gemini-3-pro-image-preview",
                    refinement_iterations=2, GOOGLE_API_KEY=key)

STYLE = ("Clean, minimal, friendly figure for a BEGINNER audience on a pure WHITE background. Big rounded "
         "cards, thin borders, soft shadows, lots of whitespace, large clear sans-serif labels, a MONOSPACE "
         "font for any code. Simple, warm palette: BLUE = the AI coding model, GREEN = correct/passing/reward, "
         "RED = wrong/failing, AMBER = the reward number. Thin arrows with small arrowheads. NO emojis, NO "
         "cartoons, NO clutter, NO jargon — an approachable explainer diagram a student can read in seconds.")

FIGS = [
    {"filename": "fig_rl_loop.png", "context": (
        "A friendly explainer titled 'How the model learns to code by trial and reward'. Draw a clean CYCLE of four "
        "big rounded cards connected by curved arrows going clockwise. (1) BLUE card 'AI MODEL' labeled 'writes a "
        "solution'. Arrow to (2) a card 'RUN THE TESTS' showing a tiny monospace snippet 'assert f(2)==4' with a "
        "green check or red cross. Arrow to (3) an AMBER card 'REWARD' labeled '+1 if the tests pass, 0 if they "
        "fail'. Arrow to (4) a card 'LEARN' labeled 'do more of what earned reward'. A final arrow loops back to "
        "the AI MODEL, labeled 'try again, a little better'. A short caption strip at the bottom: 'Repeat "
        "thousands of times — the model gets better at writing code that actually passes.' White background.")},
    {"filename": "fig_before_after.png", "context": (
        "A simple two-panel before/after titled 'Same problem, before and after training'. At the top, a neutral "
        "card 'Task: write a function that returns the second-largest number in a list'. BELOW, two large side-by-"
        "side cards. LEFT (red theme) titled 'BEFORE reinforcement learning' with a red badge 'TESTS FAIL': a "
        "monospace code block with a subtle bug (e.g. returns the largest, or crashes on ties) and a red cross "
        "'x 3 tests failing'. RIGHT (green theme) titled 'AFTER reinforcement learning' with a green badge 'TESTS "
        "PASS': a corrected monospace code block and a green check 'all tests passing'. A bold arrow between them "
        "labeled 'reinforcement learning'. White background, two clean big cards.")},
]

async def one(pipe, f):
    print("->", f["filename"], flush=True)
    try:
        r = await pipe.generate(GenerationInput(source_context=f["context"],
              communicative_intent=STYLE, diagram_type=DiagramType.METHODOLOGY))
        p = getattr(r, "image_path", None)
        if p and Path(p).exists():
            shutil.copy(p, OUT / f["filename"]); print("  saved", f["filename"], flush=True); return
        c = sorted(Path(settings.output_dir).rglob("*.png"), key=lambda x: x.stat().st_mtime, reverse=True)
        if c: shutil.copy(c[0], OUT / f["filename"]); print("  saved (fallback)", flush=True)
    except Exception as e:
        print("  ERR", e, flush=True)

async def main():
    pipe = PaperBananaPipeline(settings=settings)
    for f in FIGS: await one(pipe, f)
    print("DONE", flush=True)

asyncio.run(main())
