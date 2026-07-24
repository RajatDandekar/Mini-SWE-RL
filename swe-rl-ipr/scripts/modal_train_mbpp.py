#!/usr/bin/env python3
"""The AGENTIC-RL headline run: GRPO-train a real code LLM on MBPP, rewarded by
the *raw* base tests (``--reward base``) OR the *isomorphic* perturbation reward
(``--reward ipr``), while evaluating on held-out **MBPP+** every few steps.

This is the paper's headline experiment. It is the MBPP+ analogue of
``scripts/modal_train.py`` (the local-mini-gym GRPO loop), now on the real
EvalPlus benchmark with a real HuggingFace code model on a Modal GPU:

Per step, for each TRAIN problem:
  1. prompt the policy with the problem's NL statement + its visible base asserts,
  2. sample ``G`` completions (real generation),
  3. extract each candidate function and REWARD it with the chosen arm:
       * ``base`` -> ``ipr.bench.evalplus_ipr.run_base`` (raw visible-test pass;
         the hackable reward the field starts from),
       * ``ipr``  -> ``ipr.bench.evalplus_ipr.run_ipr`` (the isomorphic
         perturbation reward — anti-hardcoding teeth),
  4. compute the GRPO leave-one-out, z-scored group advantage,
  5. take a real policy-gradient step: loss = -mean(A_i * seq_logprob_i).

Every ``--eval-every`` steps we evaluate on the **held-out MBPP+ split**: one
greedy solution per eval problem, graded with ``run_base`` (visible) AND
``run_plus`` (the MBPP+ augmented harness = TRUE held-out correctness). We log

    eval_base@1  — greedy visible-test pass rate on the eval split,
    eval_plus@1  — greedy MBPP+ held-out pass rate (the metric that matters),
    eval_gap     — base@1 - plus@1  (the reward-hacking / overfitting gap).

The single independent variable is ``--reward``; everything else is held equal,
so the two arms are directly comparable. The headline the paper wants:

    * base-reward training inflates eval_base@1 but NOT eval_plus@1 — the gap
      GROWS (overfitting to the visible tests = reward hacking), while
    * ipr-reward training raises eval_plus@1 with a FLAT gap (the isomorphic
      reward gives no credit for solutions that only fit the visible inputs).

Problems are loaded LOCALLY (via ``ipr.bench.mbppplus``) in the local entrypoint
and passed into the remote call as plain, picklable dicts carrying *every*
``Problem`` field (incl. ``gold_code`` + ``plus_test``), so the grader can be
reconstructed in-container. The ``ipr`` package is baked into the image (mirrors
``scripts/modal_train.py`` / ``scripts/modal_sample.py``) so the grader runs on
the GPU box; the GPU image needs no HuggingFace-dataset dependency.

Run (needs Modal auth + this repo):
    # cheap pipeline check
    modal run scripts/modal_train_mbpp.py --model Qwen/Qwen2.5-Coder-0.5B-Instruct \
        --gpu A10G --reward base --steps 2 --group-size 4 \
        --batch-problems 4 --eval-every 1
    # the two real arms (run twice, once per reward)
    modal run scripts/modal_train_mbpp.py --reward base --steps 60 --group-size 8
    modal run scripts/modal_train_mbpp.py --reward ipr  --steps 60 --group-size 8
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
        "peft==0.13.2",
    )
    # bake the ipr package into the image so the reward/grader runs on the GPU box
    .add_local_dir(os.path.join(REPO, "ipr"), "/root/ipr", copy=True)
)

app = modal.App("ipr-grpo-train-mbpp", image=image)
hf_cache = modal.Volume.from_name("ipr-hf-cache", create_if_missing=True)
results_vol = modal.Volume.from_name("ipr-mbpp-results", create_if_missing=True)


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

    Same extraction contract as scripts/modal_sample.py: prefer a fenced code
    block that defines the entry function; else slice from the first ``def
    <entry>``; else fall back to the first fenced block, else the raw text (so
    nothing is silently dropped and the grader can still judge it a failure)."""
    import re

    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    for b in blocks:
        if f"def {entry}" in b:
            return b.strip()
    if f"def {entry}" in text:
        i = text.index(f"def {entry}")
        return text[i:].split("```")[0].strip()
    if blocks:
        return blocks[0].strip()
    return text.strip()


@app.function(gpu="H100", timeout=14400,
              volumes={"/root/.cache/huggingface": hf_cache, "/results": results_vol})
def train(
    problems: list,
    n_train: int,
    model_id: str,
    steps: int,
    group_size: int,
    reward_kind: str,
    lr: float,
    batch_problems: int,
    eval_every: int,
    max_new_tokens: int,
    temperature: float,
    ipr_k: int,
    seed: int,
) -> dict:
    """GRPO-train ``model_id`` on the TRAIN split; eval on the held-out split.

    ``problems`` is the full split-ordered list of plain dicts (every ``Problem``
    field). The first ``n_train`` are the TRAIN problems (reward source); the
    rest are the held-out EVAL problems (MBPP+ ground-truth metric). Returns a
    telemetry dict with a per-step history and the final record."""
    import random
    import sys

    sys.path.insert(0, "/root")  # /root/ipr is the baked package

    import os as _os
    _os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # Grade in-container: reconstruct Problem objects from the passed dicts and
    # reward with the real EvalPlus/IPR graders (subprocess-isolated). The grader
    # uses IPR_BENCH_PYTHON or sys.executable — both are the same py3.11 here.
    from ipr.bench.evalplus_ipr import run_base, run_ipr, run_plus
    from ipr.bench.mbppplus import Problem

    def _to_problem(d: dict) -> Problem:
        return Problem(
            task_id=d["task_id"],
            entry_point=d["entry_point"],
            prompt=d.get("prompt", ""),
            gold_code=d["gold_code"],
            base_asserts=list(d.get("base_asserts", [])),
            plus_test=d.get("plus_test", ""),
            plus_test_imports=list(d.get("plus_test_imports", [])),
        )

    all_probs = [_to_problem(d) for d in problems]
    train_probs = all_probs[:n_train]
    eval_probs = all_probs[n_train:]

    torch.manual_seed(seed)
    np.random.seed(seed)
    py_rng = random.Random(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} torch={torch.__version__} gpu="
          f"{torch.cuda.get_device_name(0) if device == 'cuda' else 'none'}")
    print(f"model={model_id} reward={reward_kind} train={len(train_probs)} "
          f"eval={len(eval_probs)} steps={steps} G={group_size} "
          f"batch_problems={batch_problems} eval_every={eval_every}")

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32
    ).to(device)
    # LoRA for >=3B models so a 7B fits full RL on one H100 (train adapters only);
    # small models (0.5-1.5B) full-finetune fine.
    use_lora = any(s in model_id for s in ("0.5B", "1B", "1.5B", "2B", "3B", "7B", "13B", "14B", "32B", "72B"))
    if use_lora:
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"]))
        model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)

    def build_prompt(prob: Problem) -> str:
        tests = "\n".join(str(t) for t in list(prob.base_asserts)[:3])
        msg = PROMPT.format(
            nl=str(prob.prompt).strip(), tests=tests, entry=prob.entry_point
        )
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

    def reward_of(prob: Problem, src: str) -> float:
        """The chosen-arm scalar reward for one candidate (0/1)."""
        if reward_kind == "ipr":
            # short per-perturbation timeout: buggy generated code that hangs must
            # not stall training at 20s x K x batch (that froze the IPR arm).
            ipr_pass, _cov, _detail = run_ipr(
                prob, src, k=ipr_k, base_seed=seed, timeout_s=2.0)
            return 1.0 if ipr_pass else 0.0
        # arm == "base": the raw, hackable visible-test reward
        return 1.0 if run_base(prob, src, timeout_s=3.0) else 0.0

    @torch.no_grad()
    def evaluate(collect: bool = False):
        """One greedy solution per eval problem -> base@1, plus@1, gap. When
        ``collect``, also return per-problem (generated solution, pass/fail) so we
        can show real before/after examples."""
        model.eval()
        n = 0
        base_ok = 0
        plus_ok = 0
        details = []
        for prob in eval_probs:
            prompt = build_prompt(prob)
            pin = tok(prompt, return_tensors="pt").to(device)
            gen = model.generate(
                **pin, do_sample=False, num_beams=1,
                max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
            )
            text = tok.decode(gen[0, pin.input_ids.shape[1]:], skip_special_tokens=True)
            src = _extract_code(text, prob.entry_point)
            bp = run_base(prob, src, timeout_s=5.0)
            pp = run_plus(prob, src, timeout_s=8.0)
            base_ok += 1 if bp else 0
            plus_ok += 1 if pp else 0
            n += 1
            if collect:
                details.append({
                    "task_id": str(prob.task_id), "entry_point": prob.entry_point,
                    "prompt": str(prob.prompt)[:700],
                    "base_asserts": list(prob.base_asserts)[:3],
                    "solution": src[:1400],
                    "base_pass": bool(bp), "plus_pass": bool(pp),
                })
        model.train()
        base = base_ok / max(1, n)
        plus = plus_ok / max(1, n)
        metrics = {
            "eval_base@1": round(base, 4),
            "eval_plus@1": round(plus, 4),
            "eval_gap": round(base - plus, 4),
            "n_eval": n,
        }
        return (metrics, details) if collect else metrics

    history: list[dict] = []
    meta = {
        "model": model_id, "reward_kind": reward_kind, "steps": steps,
        "group_size": group_size, "lr": lr, "batch_problems": batch_problems,
        "eval_every": eval_every, "ipr_k": ipr_k, "seed": seed,
        "n_train": len(train_probs), "n_eval": len(eval_probs), "device": device,
    }

    def _snapshot():
        """Durably persist partial telemetry to the Modal volume every step, so a
        detached run survives the local client being torn down."""
        import json as _json
        try:
            evs = [h for h in history if "eval_plus@1" in h]
            snap = {"meta": meta, "history": history,
                    "first_eval": evs[0] if evs else {},
                    "final_eval": evs[-1] if evs else {}}
            with open(f"/results/mbpp_rl_{reward_kind}_seed{seed}.json", "w") as _f:
                _json.dump(snap, _f)
            results_vol.commit()
        except Exception as _e:
            print("snapshot write failed:", _e, flush=True)

    def _save_showcase(tag, step, metrics, details):
        """Persist per-problem before/after solutions for the student website."""
        import json as _json
        path = f"/results/showcase_{reward_kind}_seed{seed}.json"
        try:
            existing = _json.load(open(path)) if _os.path.exists(path) else {}
            existing.setdefault("meta", meta)
            existing[tag] = {"step": step, "metrics": metrics, "problems": details}
            with open(path, "w") as _f:
                _json.dump(existing, _f)
            results_vol.commit()
            print(f"saved showcase[{tag}] @step {step}", flush=True)
        except Exception as _e:
            print("showcase save failed:", _e, flush=True)

    model.train()
    for step in range(steps):
        # sample a fresh batch of TRAIN problems for this step
        k = min(batch_problems, len(train_probs))
        batch = py_rng.sample(train_probs, k) if k < len(train_probs) else list(train_probs)

        step_reward, n_groups = 0.0, 0
        n_reward_terms = 0
        opt.zero_grad()
        did_backward = False
        for prob in batch:
            prompt = build_prompt(prob)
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
                src = _extract_code(text, prob.entry_point)
                r = reward_of(prob, src)
                rewards.append(r)
                comps.append(comp[g:g + 1])
                step_reward += r
                n_reward_terms += 1
            r = np.array(rewards, dtype=float)
            if r.std() < 1e-6:
                continue  # no learning signal in this group (all same reward)
            adv = (r - r.mean()) / (r.std() + 1e-8)  # leave-one-out z-scored
            n_groups += 1
            # per-sequence backward: accumulate grads and free each sequence's
            # autograd graph immediately. Mathematically identical to one backward
            # over the summed loss, but bounds activation memory to a SINGLE
            # sequence (the whole-batch graph is what OOM'd an 80GB H100).
            for g in range(group_size):
                lp = seq_logprob(pin.input_ids, comps[g].to(device))
                loss_g = -float(adv[g]) * lp / (group_size * len(batch))
                loss_g.backward()
                did_backward = True

        if did_backward:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        rec = {
            "step": step,
            "reward_kind": reward_kind,
            "mean_train_reward": round(step_reward / max(1, n_reward_terms), 4),
            "n_active_groups": n_groups,
        }
        if eval_every and (step % eval_every == 0 or step == steps - 1):
            if step == 0 or step == steps - 1:
                m, details = evaluate(collect=True)
                rec.update(m)
                _save_showcase("before" if step == 0 else "after", step, m, details)
            else:
                rec.update(evaluate())
        history.append(rec)
        msg = (f"step {step:>3} | reward({reward_kind}) "
               f"train={rec['mean_train_reward']:.3f} groups={n_groups}")
        if "eval_plus@1" in rec:
            msg += (f" | eval base@1={rec['eval_base@1']:.3f} "
                    f"plus@1={rec['eval_plus@1']:.3f} gap={rec['eval_gap']:.3f}")
        print(msg, flush=True)
        _snapshot()  # durable partial result on the Modal volume

    evals = [h for h in history if "eval_plus@1" in h]
    return {
        "meta": {
            "model": model_id,
            "reward_kind": reward_kind,
            "steps": steps,
            "group_size": group_size,
            "lr": lr,
            "batch_problems": batch_problems,
            "eval_every": eval_every,
            "ipr_k": ipr_k,
            "seed": seed,
            "n_train": len(train_probs),
            "n_eval": len(eval_probs),
            "device": device,
        },
        "history": history,
        "final_eval": evals[-1] if evals else {},
        "first_eval": evals[0] if evals else {},
    }


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    gpu: str = "H100",
    reward: str = "ipr",
    steps: int = 60,
    group_size: int = 8,
    lr: float = 1e-6,
    batch_problems: int = 8,
    eval_every: int = 5,
    n_train: int = 250,
    n_eval: int = 128,
    max_new_tokens: int = 384,
    temperature: float = 0.9,
    ipr_k: int = 6,
    seed: int = 0,
):
    import random
    import sys

    if reward not in ("base", "ipr"):
        raise SystemExit(f"--reward must be 'base' or 'ipr', got {reward!r}")

    # Load MBPP+ problems LOCALLY (keeps HF-dataset deps out of the GPU image);
    # pass full, picklable dicts into the remote call so the grader can be
    # reconstructed in-container (needs gold_code + plus_test, not just the NL).
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    from ipr.bench.mbppplus import load_mbppplus  # local-only import

    loaded = load_mbppplus()
    want = n_train + n_eval
    if len(loaded) < want:
        raise SystemExit(
            f"MBPP+ has {len(loaded)} problems; need n_train+n_eval={want}. "
            f"Lower --n-train / --n-eval."
        )

    # Fixed-seed train/eval split: shuffle a stable copy, take the first
    # n_train as TRAIN and the next n_eval as the HELD-OUT eval split. Same seed
    # -> identical split across the two reward arms (apples-to-apples).
    order = list(range(len(loaded)))
    random.Random(seed).shuffle(order)
    picked = order[:want]
    split = [loaded[i] for i in picked]  # first n_train train, next n_eval eval

    problems = [
        {
            "task_id": p.task_id,
            "entry_point": p.entry_point,
            "prompt": p.prompt,
            "gold_code": p.gold_code,
            "base_asserts": list(p.base_asserts),
            "plus_test": p.plus_test,
            "plus_test_imports": list(p.plus_test_imports),
        }
        for p in split
    ]
    print(f"loaded {len(loaded)} MBPP+ problems -> split {n_train} train / "
          f"{n_eval} eval (seed={seed}); training reward={reward} on {gpu}")

    fn = train.with_options(gpu=gpu)
    result = fn.remote(
        problems=problems,
        n_train=n_train,
        model_id=model,
        steps=steps,
        group_size=group_size,
        reward_kind=reward,
        lr=lr,
        batch_problems=batch_problems,
        eval_every=eval_every,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        ipr_k=ipr_k,
        seed=seed,
    )

    out_dir = os.path.join(REPO, "ipr", "demo", "dashboard")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"mbpp_rl_{reward}.json")
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    fe = result.get("final_eval", {})
    ie = result.get("first_eval", {})
    print("\n" + "=" * 68)
    print(f"MBPP RL run done: model={model} gpu={gpu} reward={reward} steps={steps}")
    print(f"first eval: base@1={ie.get('eval_base@1')} plus@1={ie.get('eval_plus@1')} "
          f"gap={ie.get('eval_gap')}")
    print(f"final eval: base@1={fe.get('eval_base@1')} plus@1={fe.get('eval_plus@1')} "
          f"gap={fe.get('eval_gap')}")
    print("telemetry ->", out)
    print("=" * 68)
