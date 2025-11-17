"""
Executa planners “incrementais” no subgrafo da janela.
Implementação KISS:
 - APULSE_LTA  → apulse_min_risk_with_time_budget (risco-log com orçamento)
 - DSTAR_LITE  → D* Lite minimal (risco-log), com fallback p/ A* (tempo + pequena penalização risco)
 - LTA_STAR    → LTA* minimal (risco-log), com fallback p/ A* min risco
"""

from __future__ import annotations
from typing import Dict, Any, Tuple, List
import math
import time
import networkx as nx

try:
    import config
except Exception:
    class _Cfg:
        TIME_STEP_SECONDS = 10
        PLANNERS_ENABLED = {"DSTAR_LITE": True, "LTA_STAR": True, "APULSE_LTA": True}
    config = _Cfg()  # type: ignore

# custo log coerente com o CORE
from ..multi_objective_model import _calculate_log_cost
from ..apulse import apulse_min_risk_with_time_budget

# planners “verdadeiros”
from . import lta_star, dstar_lite


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────
def _risk_log_along_path(G: nx.Graph, path: List[int]) -> float:
    """Soma do custo log nos nós destino do caminho (coerente com o CORE)."""
    if not path or len(path) < 2:
        return 0.0
    total = 0.0
    for n in path[1:]:
        r = float(G.nodes[n].get("risk", 0.0))
        r = min(1.0 - 1e-9, max(0.0, r))  # clamp anti-inf
        total += _calculate_log_cost(r)
    return total


def _time_along_path(G: nx.Graph, path: List[int]) -> float:
    if not path or len(path) < 2:
        return 0.0
    total = 0.0
    for u, v in zip(path[:-1], path[1:]):
        total += float(G.edges[u, v].get("time", 0.0))
    return total


# ── Fallbacks A* (mantidos para robustez) ───────────────────────────────────
def _astar_min_time_with_risk_penalty(G: nx.Graph, start: int, goal: int, risk_lambda: float = 0.25) -> List[int]:
    """Fallback ao “D* Lite”: minimizar tempo + pequena penalização de risco."""
    vmax = 0.0
    for _, _, d in G.edges(data=True):
        t = d.get("time", None)
        dist = d.get("distance", None)
        if t and t > 1e-9 and dist and dist > 1e-9:
            vmax = max(vmax, dist / t)
    if vmax <= 0:
        vmax = 1.0

    def weight(u, v, d):
        time = float(d.get("time", float("inf")))
        rlog = _calculate_log_cost(min(1.0 - 1e-9, max(0.0, float(G.nodes[v].get("risk", 0.0)))))
        return time + risk_lambda * rlog

    def h(n1, n2):
        x1, y1 = G.nodes[n1]["pos"]; x2, y2 = G.nodes[n2]["pos"]
        return math.hypot(x1 - x2, y1 - y2) / vmax

    try:
        return nx.astar_path(G, start, goal, heuristic=h, weight=weight)
    except nx.NetworkXNoPath:
        return []


def _astar_min_risk(G: nx.Graph, start: int, goal: int) -> List[int]:
    """Fallback ao LTA*: A* que minimiza risco-log acumulado."""
    def w(u, v, d):
        return _calculate_log_cost(min(1.0 - 1e-9, max(0.0, float(G.nodes[v].get("risk", 0.0)))))
    try:
        return nx.astar_path(G, start, goal, weight=w)
    except nx.NetworkXNoPath:
        return []


# ─────────────────────────────────────────────────────────────────────────────
# API
# ─────────────────────────────────────────────────────────────────────────────
def run_local_patch_planners(
    G_patch: nx.Graph,
    entry_node: int,
    exit_node: int,
    budget_override_s: float | None = None,
) -> Dict[str, Dict[str, Any]]:

    results: Dict[str, Dict[str, Any]] = {}
    if G_patch is None or G_patch.number_of_nodes() == 0:
        return results

    enabled = getattr(config, "PLANNERS_ENABLED", {"APULSE_LTA": True, "DSTAR_LITE": True, "LTA_STAR": True})

    # ── APULSE_LTA → risco-log min com orçamento de tempo ────────────────────
    if enabled.get("APULSE_LTA", True):
        t0 = time.time()
        try:
            step = int(getattr(config, "TIME_STEP_SECONDS", 10))
            budget = float(budget_override_s) if budget_override_s is not None else float("inf")
            ap = apulse_min_risk_with_time_budget(
                G_patch,
                start=entry_node,
                goal=exit_node,
                budget_seconds=budget,
                risk_attr="risk",
                time_attr="time",
                time_step_seconds=step,
                verbose=False,
            )
            elapsed = time.time() - t0
            if ap.ok and ap.path_nodes:
                rlog = _risk_log_along_path(G_patch, ap.path_nodes)
                results["APULSE_LTA"] = {
                    "ok": True,
                    "path": ap.path_nodes,
                    "time_s": float(ap.total_time),
                    "risk_log": float(rlog),
                    "elapsed_wall_s": elapsed,
                    "note": "native",
                }
            else:
                results["APULSE_LTA"] = {"ok": False, "elapsed_wall_s": elapsed, "note": "native_failed"}
        except Exception:
            elapsed = time.time() - t0
            results["APULSE_LTA"] = {"ok": False, "elapsed_wall_s": elapsed, "note": "native_exception"}

    # ── DSTAR_LITE → nativo; fallback A* (tempo + penalização risco) ─────────
    if enabled.get("DSTAR_LITE", True):
        t_total0 = time.time()
        used_fallback = False
        elapsed_native = 0.0
        try:
            t_native0 = time.time()
            ds = dstar_lite.plan_path(G_patch, entry_node, exit_node, budget_s=budget_override_s)
            elapsed_native = time.time() - t_native0
            if ds.get("ok"):
                results["DSTAR_LITE"] = {
                    "ok": True,
                    "path": ds["path"],
                    "time_s": float(ds["total_time"]),
                    "risk_log": float(ds["total_risk_log"]),
                    "elapsed_wall_s": time.time() - t_total0,
                    "note": "native",
                }
            else:
                used_fallback = True
        except Exception:
            used_fallback = True

        if used_fallback:
            t_fb0 = time.time()
            path = _astar_min_time_with_risk_penalty(G_patch, entry_node, exit_node, risk_lambda=0.25)
            elapsed_fb = time.time() - t_fb0
            elapsed_total = (time.time() - t_total0)
            if path:
                t = _time_along_path(G_patch, path)
                rlog = _risk_log_along_path(G_patch, path)
                if (budget_override_s is None) or (t <= float(budget_override_s)):
                    results["DSTAR_LITE"] = {
                        "ok": True, "path": path, "time_s": t, "risk_log": rlog,
                        "elapsed_wall_s": elapsed_total, "note": "fallback_astar_time+risk"
                    }
                else:
                    results["DSTAR_LITE"] = {"ok": False, "elapsed_wall_s": elapsed_total, "note": "fallback_budget_exceeded"}
            else:
                results["DSTAR_LITE"] = {"ok": False, "elapsed_wall_s": elapsed_total, "note": "fallback_no_path"}

    # ── LTA_STAR → nativo; fallback A* (min risco-log) ───────────────────────
    if enabled.get("LTA_STAR", True):
        t_total0 = time.time()
        used_fallback = False
        try:
            lt = lta_star.plan_path(G_patch, entry_node, exit_node, budget_s=budget_override_s)
            if lt.get("ok"):
                results["LTA_STAR"] = {
                    "ok": True,
                    "path": lt["path"],
                    "time_s": float(lt["total_time"]),
                    "risk_log": float(lt["total_risk_log"]),
                    "elapsed_wall_s": time.time() - t_total0,
                    "note": "native",
                }
            else:
                used_fallback = True
        except Exception:
            used_fallback = True

        if used_fallback:
            t_fb0 = time.time()
            path = _astar_min_risk(G_patch, entry_node, exit_node)
            elapsed_total = (time.time() - t_total0)
            if path:
                t = _time_along_path(G_patch, path)
                rlog = _risk_log_along_path(G_patch, path)
                if (budget_override_s is None) or (t <= float(budget_override_s)):
                    results["LTA_STAR"] = {
                        "ok": True, "path": path, "time_s": t, "risk_log": rlog,
                        "elapsed_wall_s": elapsed_total, "note": "fallback_astar_min_risk"
                    }
                else:
                    results["LTA_STAR"] = {"ok": False, "elapsed_wall_s": elapsed_total, "note": "fallback_budget_exceeded"}
            else:
                results["LTA_STAR"] = {"ok": False, "elapsed_wall_s": elapsed_total, "note": "fallback_no_path"}

    return results
