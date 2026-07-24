"""Real task ingestion for IPR.

``hf_http`` pulls real R2E-Gym and SWE-bench Verified rows straight from the
HuggingFace datasets-server over HTTP (standard library only — no ``datasets``
wheel, no auth), so the pipeline can be exercised on genuine repository tasks
without the heavy dependency stack. Falls back cleanly to ``ipr.localgym`` when
offline."""

from .hf_http import (
    RealTask,
    ingest,
    load_r2e_subset,
    load_swebench_verified,
    reconstruct_new_files,
)

__all__ = [
    "RealTask",
    "ingest",
    "load_r2e_subset",
    "load_swebench_verified",
    "reconstruct_new_files",
]
