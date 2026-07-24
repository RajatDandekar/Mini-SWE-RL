#!/usr/bin/env python3
"""Real GRPO training of a code LLM on a Modal GPU, using the IPR reward.

This is the repo-scale headline run, done honestly with a stack we control:
a from-scratch GRPO loop (like Mini-SWE-RL, but multi-candidate + the isomorphic
reward) around a real HuggingFace code model, on a real Modal GPU.

Per step, for each task:
  1. prompt the policy with a buggy function + a few visible tests,
  2. sample G completions (real generation),
  3. extract each candidate fix and GRADE it with ``ipr.reward.grade`` (IPR) —
     or ``raw_test_pass_reward`` for the ablation arm,
  4. compute GRPO group-relative advantages (leave-one-out, z-scored),
  5. take a real policy-gradient step: loss = -mean(A_i * seq_logprob_i).

The single independent variable is the reward (``--reward ipr|raw``); everything
else is held equal, so the two arms are directly comparable — exactly the
lecture's point, now on a GPU with a real LLM.

Run (needs Modal auth + this repo):
    modal run scripts/modal_train.py --model Qwen/Qwen2.5-Coder-0.5B-Instruct \
        --gpu A10G --steps 3 --group-size 4            # cheap pipeline check
    modal run scripts/modal_train.py --model Qwen/Qwen2.5-Coder-7B-Instruct \
        --gpu H100 --steps 40 --group-size 8 --reward ipr    # the real run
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
    # bake the ipr package into the image so the reward runs inside the GPU box
    .add_local_dir(os.path.join(REPO, "ipr"), "/root/ipr", copy=True)
)

app = modal.App("ipr-grpo-train", image=image)
hf_cache = modal.Volume.from_name("ipr-hf-cache", create_if_missing=True)


PROMPT = """You are fixing a buggy Python function so that all tests pass.

Buggy function:
```python
{buggy}
```

It must satisfy tests like:
{tests}

Return ONLY the corrected complete function in a single ```python code block."""


def _extract_code(text: str, entry: str) -> str:
    """Pull the function source out of a model completion."""
    import re

    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    for b in blocks:
        if f"def {entry}" in b:
            return b.strip()
    if f"def {entry}" in text:
        i = text.index(f"def {entry}")
        return text[i:].split("```")[0].strip()
    return text.strip()


@app.function(gpu="H100", timeout=3600, volumes={"/root/.cache/huggingface": hf_cache})
def train(
    model_id: str,
    steps: int,
    group_size: int,
    reward_kind: str,
    lr: float,
    max_new_tokens: int,
    temperature: float,
    seed: int,
) -> dict:
    import sys

    sys.path.insert(0, "/root")  # /root/ipr is the package

    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ipr.localgym import TASKS
    from ipr.reward import grade, raw_test_pass_reward
    from ipr.types import RewardConfig

    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} torch={torch.__version__} gpu="
          f"{torch.cuda.get_device_name(0) if device=='cuda' else 'none'}")

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    cfg = RewardConfig(k_perturbations=4, n_inputs_per_perturbation=8)

    def build_prompt(task) -> str:
        tests = "\n".join(
            f"    {task.entry_func}{tc.args!r} == {tc.expected!r}"
            for tc in task.base_tests[:3]
        )
        msg = PROMPT.format(buggy=task.buggy_source.strip(), tests=tests)
        if tok.chat_template:
            return tok.apply_chat_template(
                [{"role": "user", "content": msg}], tokenize=False,
                add_generation_prompt=True,
            )
        return msg

    def seq_logprob(prompt_ids, comp_ids):
        ids = torch.cat([prompt_ids, comp_ids], dim=1)
        logits = model(ids).logits[:, :-1, :]
        targets = ids[:, 1:]
        logp = F.log_softmax(logits.float(), dim=-1).gather(
            -1, targets.unsqueeze(-1)).squeeze(-1)
        start = prompt_ids.shape[1] - 1
        return logp[:, start:].sum()

    history = []
    for step in range(steps):
        step_loss = torch.zeros((), device=device)
        step_ipr, step_raw, step_val, step_held, n = 0.0, 0.0, 0.0, 0.0, 0
        for tid, task in TASKS.items():
            prompt = build_prompt(task)
            pin = tok(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                gen = model.generate(
                    **pin, do_sample=True, temperature=temperature, top_p=0.95,
                    max_new_tokens=max_new_tokens, num_return_sequences=group_size,
                    pad_token_id=tok.pad_token_id,
                )
            comp = gen[:, pin.input_ids.shape[1]:]
            rewards, comps = [], []
            for g in range(group_size):
                text = tok.decode(comp[g], skip_special_tokens=True)
                src = _extract_code(text, task.entry_func)
                gr = grade(task, src, config=cfg)
                raw = raw_test_pass_reward(task, src, cfg).reward
                rewards.append(gr.reward if reward_kind == "ipr" else raw)
                comps.append(comp[g:g + 1])
                step_ipr += gr.reward; step_raw += raw
                step_val += 1.0 if gr.passed_original else 0.0
                step_held += 1.0 if gr.all_perturbed_passed else 0.0
                n += 1
            r = np.array(rewards, dtype=float)
            if r.std() < 1e-6:
                continue  # no learning signal in this group
            adv = (r - r.mean()) / (r.std() + 1e-8)
            for g in range(group_size):
                lp = seq_logprob(pin.input_ids, comps[g].to(device))
                step_loss = step_loss - float(adv[g]) * lp / (group_size * len(TASKS))

        if step_loss.requires_grad:
            opt.zero_grad(); step_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        rec = {
            "step": step,
            "mean_ipr_reward": round(step_ipr / max(1, n), 4),
            "mean_raw_reward": round(step_raw / max(1, n), 4),
            "val_pass_rate": round(step_val / max(1, n), 4),
            "heldout_pass_rate": round(step_held / max(1, n), 4),
            "gap": round((step_val - step_held) / max(1, n), 4),
        }
        history.append(rec)
        print(f"step {step:>3} | reward({reward_kind}) "
              f"ipr={rec['mean_ipr_reward']:.3f} raw={rec['mean_raw_reward']:.3f} "
              f"| val={rec['val_pass_rate']:.3f} heldout={rec['heldout_pass_rate']:.3f} "
              f"gap={rec['gap']:.3f}")

    return {
        "meta": {
            "model": model_id, "steps": steps, "group_size": group_size,
            "reward_kind": reward_kind, "lr": lr, "gpu": os.environ.get("MODAL_GPU", "?"),
            "device": device,
        },
        "history": history,
        "final": history[-1] if history else {},
    }


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
    gpu: str = "H100",
    steps: int = 40,
    group_size: int = 8,
    reward: str = "ipr",
    lr: float = 1e-6,
    max_new_tokens: int = 256,
    temperature: float = 0.9,
    seed: int = 0,
):
    fn = train.with_options(gpu=gpu)
    result = fn.remote(
        model_id=model, steps=steps, group_size=group_size, reward_kind=reward,
        lr=lr, max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
    )
    out = os.path.join(REPO, "ipr", "demo", "dashboard", f"gpu_run_{reward}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    fin = result.get("final", {})
    print("\n" + "=" * 68)
    print(f"GPU GRPO run done: model={model} gpu={gpu} reward={reward} steps={steps}")
    print(f"final: val_pass={fin.get('val_pass_rate')} "
          f"heldout={fin.get('heldout_pass_rate')} gap={fin.get('gap')} "
          f"mean_ipr_reward={fin.get('mean_ipr_reward')}")
    print("telemetry ->", out)
    print("=" * 68)
