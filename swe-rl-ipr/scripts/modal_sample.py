#!/usr/bin/env python3
"""Modal GPU sampler — draw many candidate solutions per MBPP+ problem.

Why a sampler at all.  IPR's whole point is caught *hacks*: a candidate that
passes the visible ``test_list`` yet fails on fresh, gold-defined inputs.  To
demonstrate that mechanically we need a supply of candidates that pass the base
asserts but are not genuinely correct — the natural way to manufacture them is
to let a real code LLM solve real MBPP+ problems and keep *every* completion it
produces.  A deliberately weak model (default ``Qwen2.5-Coder-1.5B-Instruct``)
is the right choice here: it produces MORE base-pass-plus-perturb-fail cases
(overfit-to-the-visible-tests solutions), which is exactly the population the
IPR demo grades.  A stronger model would solve most problems correctly and give
us fewer teachable hacks.

What it does, per MBPP+ problem:

  1. prompt the model with the problem's NL ``prompt`` + the base asserts
     (the visible suite — the same information a fair solver would see),
  2. sample ``M`` completions (``temperature`` ~0.8, ``top_p`` 0.95,
     ``num_return_sequences``) — real generation on a real GPU,
  3. extract the ``def <entry_point>`` block from each completion,
  4. return ``{task_id: [candidate_code, ...]}``.

The problems are LOADED LOCALLY (via ``ipr.bench.mbppplus``) in the local
entrypoint and PASSED IN to the remote call as plain dicts, so the GPU image
carries no HuggingFace-dataset dependency — only ``transformers`` + ``torch``
for generation.  The ``ipr`` package is still baked into the image (mirroring
``scripts/modal_train.py``) so downstream code that imports from it inside the
box keeps working; sampling itself does not need it.

Run (needs Modal auth + this repo):
    modal run scripts/modal_sample.py                                   # defaults
    modal run scripts/modal_sample.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct \
        --gpu H100 --n-problems 100 --num-samples 8 --temperature 0.8
"""

from __future__ import annotations

import json
import os

import modal

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "accelerate==1.1.1",
        "numpy<2.2",
        "huggingface_hub>=0.26",
    )
    # bake the ipr package into the image (mirrors scripts/modal_train.py); the
    # problems themselves are passed into the call, so no HF-dataset dep is baked.
    .add_local_dir(os.path.join(REPO, "ipr"), "/root/ipr", copy=True)
)

app = modal.App("ipr-sample", image=image)
hf_cache = modal.Volume.from_name("ipr-hf-cache", create_if_missing=True)


PROMPT = """You are an expert Python programmer. Write a single Python function \
that solves the task below.

Task:
{nl}

Your function must satisfy these tests:
{tests}

Return ONLY the complete function named `{entry}` in a single ```python code \
block. Do not include the tests or any explanation."""


def _extract_code(text: str, entry: str) -> str:
    """Pull the ``def <entry>`` function source out of a model completion.

    Same extraction contract as scripts/modal_train.py: prefer a fenced code
    block that defines the entry function; else slice from the first ``def
    <entry>``; else return the stripped text (so nothing is silently dropped and
    the grader can still judge it a failure)."""
    import re

    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    for b in blocks:
        if f"def {entry}" in b:
            return b.strip()
    if f"def {entry}" in text:
        i = text.index(f"def {entry}")
        return text[i:].split("```")[0].strip()
    # last resort: a fenced block with no matching def, else the raw text
    if blocks:
        return blocks[0].strip()
    return text.strip()


@app.function(gpu="H100", timeout=3600, volumes={"/root/.cache/huggingface": hf_cache})
def sample(
    problems: list,
    model_id: str,
    num_samples: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> dict:
    """Sample ``num_samples`` candidate solutions for each problem on the GPU.

    ``problems`` is a list of plain dicts with keys ``task_id``, ``prompt``
    (NL), ``base_asserts`` (visible assert strings), ``entry_point``. Returns
    ``{task_id: [candidate_code, ...]}``."""
    import sys

    sys.path.insert(0, "/root")  # /root/ipr is the baked package

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} torch={torch.__version__} gpu="
          f"{torch.cuda.get_device_name(0) if device == 'cuda' else 'none'}")
    print(f"model={model_id} problems={len(problems)} "
          f"num_samples={num_samples} temp={temperature} top_p={top_p}")

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device)
    model.eval()

    def build_prompt(prob) -> str:
        tests = "\n".join(str(t) for t in (prob.get("base_asserts") or [])[:3])
        msg = PROMPT.format(
            nl=str(prob.get("prompt", "")).strip(),
            tests=tests,
            entry=prob.get("entry_point", ""),
        )
        if tok.chat_template:
            return tok.apply_chat_template(
                [{"role": "user", "content": msg}], tokenize=False,
                add_generation_prompt=True,
            )
        return msg

    candidates: dict[str, list] = {}
    for i, prob in enumerate(problems):
        tid = str(prob.get("task_id"))
        entry = prob.get("entry_point", "")
        prompt = build_prompt(prob)
        pin = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            gen = model.generate(
                **pin, do_sample=True, temperature=temperature, top_p=top_p,
                max_new_tokens=max_new_tokens, num_return_sequences=num_samples,
                pad_token_id=tok.pad_token_id,
            )
        comp = gen[:, pin.input_ids.shape[1]:]
        cands: list[str] = []
        for g in range(num_samples):
            text = tok.decode(comp[g], skip_special_tokens=True)
            cands.append(_extract_code(text, entry))
        candidates[tid] = cands
        print(f"[{i + 1:>4}/{len(problems)}] {tid} entry={entry} "
              f"-> {len(cands)} candidates")

    return {
        "meta": {
            "model": model_id,
            "n_problems": len(problems),
            "num_samples": num_samples,
            "temperature": temperature,
            "top_p": top_p,
            "max_new_tokens": max_new_tokens,
            "seed": seed,
            "device": device,
        },
        "candidates": candidates,
    }


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    gpu: str = "H100",
    n_problems: int = 100,
    num_samples: int = 8,
    max_new_tokens: int = 384,
    temperature: float = 0.8,
    top_p: float = 0.95,
    seed: int = 0,
):
    import sys

    # Load MBPP+ problems LOCALLY (keeps HF-dataset deps out of the GPU image);
    # pass plain, picklable dicts into the remote call. The sampler only needs
    # the NL prompt, the visible base asserts, the entry point, and the id.
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from ipr.bench.mbppplus import load_mbppplus  # local-only import

    loaded = load_mbppplus(n_problems)
    problems = [
        {
            "task_id": p.task_id,
            "entry_point": p.entry_point,
            "prompt": p.prompt,
            "base_asserts": list(p.base_asserts),
        }
        for p in loaded
    ]
    print(f"loaded {len(problems)} MBPP+ problems locally -> sampling on {gpu}")

    fn = sample.with_options(gpu=gpu)
    result = fn.remote(
        problems=problems,
        model_id=model,
        num_samples=num_samples,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )

    cache_dir = os.path.join(REPO, ".cache")
    os.makedirs(cache_dir, exist_ok=True)
    out = os.path.join(cache_dir, "samples.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    cand = result.get("candidates", {})
    n_cand = sum(len(v) for v in cand.values())
    print("\n" + "=" * 68)
    print(f"sampling done: model={model} gpu={gpu} "
          f"problems={len(cand)} candidates={n_cand}")
    print("samples ->", out)
    print("=" * 68)
