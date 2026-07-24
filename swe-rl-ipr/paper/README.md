# paper/ — Isomorphic Perturbation Rewards (the write-up)

The paper scaffold for **Isomorphic Perturbation Rewards: Recovering Held-Out
Test Rigor for Code RL from the Reference Solution Alone**.

It is a self-contained generic `\documentclass{article}` — no NeurIPS/ICLR
`.sty` file is required, so it compiles anywhere `pdflatex` + `bibtex` are
installed. When a specific workshop template is chosen, only the preamble of
`main.tex` and the `\bibliographystyle` line need to change.

## Files

| File | What it is |
|---|---|
| `main.tex` | The paper: abstract + §1 Intro, §2 Related Work, §3 Method, §4 Experiments, §5 Limitations, §6 Conclusion. |
| `references.bib` | Bibliography. The five load-bearing arXiv IDs were verified real (see `../../swe-rl-production-lecture/PROBLEM_STATEMENT.md`); one unverified entry is labelled as such and kept out of load-bearing claims. |
| `tables/reward_precision.tex` | §4.1 table — **placeholder** (all cells `--`). |
| `tables/downstream_grpo.tex` | §4.2 table — **placeholder** (all cells `--`). |
| `figures/gap_vs_loc.tex` | §4.2 headline figure — **placeholder / schematic** TikZ curve, clearly labelled "not measured". |

## Build

```bash
cd paper
pdflatex main
bibtex   main
pdflatex main
pdflatex main   # second pass resolves \cite / \ref
# -> main.pdf
```

Or, if you have `latexmk`:

```bash
cd paper
latexmk -pdf main.tex
```

## Honesty policy (read before filling in numbers)

- **No invented results.** Every result cell is currently a dash and every
  plotted point is a dashed *schematic* line explicitly marked "not measured".
  Do **not** hand-type numbers into the `tables/` or `figures/` inputs.
- **Regenerate, don't edit.** Fill the placeholders by having the `ipr`
  evaluation harness emit the `tables/*.tex` and `figures/*.pdf` artifacts, so
  the paper can never drift from the code.
- **Keep the source of each number explicit.** The local mini-gym produces
  stub-policy trajectories; the repo-scale 7–14B numbers require the Modal +
  H100 run (`ipr modal-plan`). Never present a mini-gym stub number as a
  repo-scale result. See `../FINDINGS.md` for what has actually been executed.
- **Own the deltas.** The novelty framing in §2/§5 deliberately cites the three
  prior papers a reviewer would raise, up front. Keep it that way.
