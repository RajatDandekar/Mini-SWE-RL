"""Pull real repository tasks from HuggingFace over plain HTTP (stdlib only).

Two datasets, both reachable without auth via the datasets-server ``/rows`` API:

  * ``princeton-nlp/SWE-bench_Verified`` — real GitHub issues with a real
    ``test_patch`` (the pytest code that grades the fix) and a gold ``patch``.
    The ``test_patch`` is exactly what ``ipr.adapters.pytest_ast`` consumes.
  * ``R2E-Gym/R2E-Gym-Subset`` — real Docker-backed tasks carrying
    ``num_non_test_lines`` (a real task-size / LOC signal for the gap curve) and
    a gold ``parsed_commit_content``.

Nothing here needs the ``datasets`` package, network auth, or a GPU. If the
network is unavailable, callers fall back to ``ipr.localgym``.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from time import sleep

_ROWS_API = "https://datasets-server.huggingface.co/rows"
_UA = {"User-Agent": "ipr-swe-rl/1.0 (+https://github.com/RajatDandekar/Mini-SWE-RL)"}


@dataclass
class RealTask:
    """A real repository repair task, normalized across datasets."""

    task_id: str
    source: str                 # "swebench_verified" | "r2e_gym"
    repo: str
    problem_statement: str
    test_patch: str             # unified diff of the test file(s) (SWE-bench)
    gold_patch: str             # unified diff of the fix
    fail_to_pass: list = field(default_factory=list)
    loc: int = 0                # task-size signal (LOC changed / non-test lines)
    docker_image: str = ""

    def test_files(self) -> dict[str, str]:
        """Reconstruct the post-patch content of each *test* file in the diff."""
        return {p: s for p, s in reconstruct_new_files(self.test_patch).items()}


def _get_json(url: str, tries: int = 4, timeout: float = 30.0) -> dict:
    last: Exception | None = None
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.load(r)
        except Exception as e:  # network flakiness / rate limits -> backoff
            last = e
            sleep(1.0 * (i + 1))
    raise RuntimeError(f"HF datasets-server unreachable: {last}")


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict]:
    q = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split,
         "offset": offset, "length": length}
    )
    return _get_json(f"{_ROWS_API}?{q}").get("rows", [])


# --------------------------------------------------------------------------- #
# unified-diff -> reconstructed new-file content
# --------------------------------------------------------------------------- #
def reconstruct_new_files(diff_text: str) -> dict[str, str]:
    """Reconstruct the *new* (post-patch) body of every file in a unified diff.

    We take context lines (' ') and additions ('+') and drop removals ('-').
    For an added test file this yields the exact new file; for a modified file it
    yields the changed regions stitched together — imperfect but almost always
    still ``ast.parse``-able enough to recover the literal-I/O assertions, which
    is all the adapter needs."""
    files: dict[str, list[str]] = {}
    cur: str | None = None
    for line in (diff_text or "").splitlines():
        if line.startswith("+++ "):
            path = line[4:].strip()
            if path.startswith("b/"):
                path = path[2:]
            cur = None if path == "/dev/null" else path
            files.setdefault(cur, []) if cur else None
        elif line.startswith("--- ") or line.startswith("diff --git") or line.startswith("index "):
            continue
        elif line.startswith("@@"):
            continue
        elif cur is not None:
            if line.startswith("+"):
                files[cur].append(line[1:])
            elif line.startswith("-"):
                continue
            elif line.startswith(" "):
                files[cur].append(line[1:])
            elif line == "":
                files[cur].append("")
    return {p: "\n".join(lines) + "\n" for p, lines in files.items() if lines}


def _loc_from_patch(patch: str) -> int:
    """Added non-test source lines — a cheap task-size proxy for SWE-bench."""
    n = 0
    for line in (patch or "").splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            if "/test" not in line and "test_" not in line:
                n += 1
    return n


def _gold_from_parsed(parsed_commit_content: str) -> str:
    """Best-effort extraction of the gold new-file content from R2E's parsed
    commit JSON (used only for provenance; the real grader is the Docker image)."""
    try:
        obj = json.loads(parsed_commit_content) if isinstance(parsed_commit_content, str) else parsed_commit_content
        diffs = obj.get("file_diffs", []) if isinstance(obj, dict) else []
        return "\n\n".join(
            d.get("new_file_content", "") for d in diffs if isinstance(d, dict)
        )[:20000]
    except Exception:
        return ""


# --------------------------------------------------------------------------- #
# dataset loaders -> RealTask
# --------------------------------------------------------------------------- #
def load_swebench_verified(n: int = 5, offset: int = 0) -> list[RealTask]:
    out: list[RealTask] = []
    for r in fetch_rows("princeton-nlp/SWE-bench_Verified", "default", "test", offset, n):
        row = r["row"]
        f2p = row.get("FAIL_TO_PASS")
        if isinstance(f2p, str):
            try:
                f2p = json.loads(f2p)
            except Exception:
                f2p = [f2p]
        out.append(RealTask(
            task_id=row["instance_id"],
            source="swebench_verified",
            repo=row.get("repo", ""),
            problem_statement=str(row.get("problem_statement", ""))[:4000],
            test_patch=row.get("test_patch", ""),
            gold_patch=row.get("patch", ""),
            fail_to_pass=f2p or [],
            loc=_loc_from_patch(row.get("patch", "")),
        ))
    return out


def load_r2e_subset(n: int = 5, offset: int = 0) -> list[RealTask]:
    out: list[RealTask] = []
    for r in fetch_rows("R2E-Gym/R2E-Gym-Subset", "default", "train", offset, n):
        row = r["row"]
        out.append(RealTask(
            task_id=str(row.get("commit_hash", "r2e"))[:16] or "r2e",
            source="r2e_gym",
            repo=row.get("repo_name", ""),
            problem_statement=str(row.get("problem_statement", ""))[:4000],
            test_patch="",
            gold_patch=_gold_from_parsed(row.get("parsed_commit_content", "")),
            fail_to_pass=[],
            loc=int(row.get("num_non_test_lines") or 0),
            docker_image=row.get("docker_image", ""),
        ))
    return out


def ingest(cache_dir: str, n_swebench: int = 5, n_r2e: int = 5) -> dict:
    """Pull real tasks from both datasets and cache them as JSON.

    Returns a summary dict; never raises on network failure — it records the
    error and returns ``{"ok": False, ...}`` so callers degrade to localgym."""
    os.makedirs(cache_dir, exist_ok=True)
    summary: dict = {"ok": True, "sources": {}}
    for name, loader, k in (
        ("swebench_verified", load_swebench_verified, n_swebench),
        ("r2e_gym", load_r2e_subset, n_r2e),
    ):
        try:
            tasks = loader(k)
            path = os.path.join(cache_dir, f"{name}.json")
            with open(path, "w") as f:
                json.dump([t.__dict__ for t in tasks], f, indent=2)
            summary["sources"][name] = {
                "n": len(tasks),
                "path": path,
                "repos": sorted({t.repo for t in tasks}),
                "loc_range": [min((t.loc for t in tasks), default=0),
                              max((t.loc for t in tasks), default=0)],
            }
        except Exception as e:
            summary["ok"] = False
            summary["sources"][name] = {"error": str(e)[:200]}
    return summary
