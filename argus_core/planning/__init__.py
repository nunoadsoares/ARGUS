# torna o submódulo planning importável e expõe as APIs principais
from .local_patch import (
    spec_from_threat_row,
    find_patch_window,
    build_local_subgraph,
    estimate_segment_time,
    merge_core_with_patch,
    prepare_patch_window,
    choose_best_patch_candidate,
)

from .planner_manager import run_local_patch_planners

__all__ = [
    "spec_from_threat_row",
    "find_patch_window",
    "build_local_subgraph",
    "estimate_segment_time",
    "merge_core_with_patch",
    "prepare_patch_window",
    "choose_best_patch_candidate",
    "run_local_patch_planners",
]
