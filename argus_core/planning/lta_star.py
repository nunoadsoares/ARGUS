# C:\Users\nunos\Desktop\ARGUS\argus_core\planning\lta_star.py
# -----------------------------------------------------------------------------
# LTA* / LPA* "estático" para janelas locais — objetivo: MINIMIZAR RISCO-LOG.
#
# Características:
#   • Custo de transição(u->v) = log_cost(risk[v])  (tempo não entra no objetivo)
#   • Heurística h = 0 (robusto e estável em subgrafos pequenos)
#   • Orçamento de tempo: verificação posterior. Se exceder, tenta "lambda search"
#       (A* com risco + λ·tempo) para caber no budget preservando risco baixo.
#   • Reconstrução de caminho com predecessors (evita loops).
#   • Poda opcional por risco máximo via config.RISCO_MAXIMO_CELULA.
#
# API:
#   plan_path(G, start, goal, budget_s=None, risk_attr="risk", time_attr="time",
#             budget_tolerance=0.02)
#
# Retorna:
#   { ok, path, total_risk_log, total_time, expanded, note }
# -----------------------------------------------------------------------------

from __future__ import annotations
import heapq, math
from typing import Any, Dict, List, Tuple, Optional
import networkx as nx

try:
    import config as _cfg
except Exception:
    class _cfg:
        RISCO_MAXIMO_CELULA = None  # sem poda se não definido


# ---------- utilidades de custo/tempo ----------
def _log_cost_from_risk(r: float) -> float:
    """−log(1−r), seguro quando r→1 (coerente com o CORE)."""
    if r is None or r >= 1.0:
        return float("inf")
    if r <= 0.0:
        return 0.0
    surv = 1.0 - r
    if surv < 1e-9:
        return float("inf")
    return -math.log(surv)


def _edge_time(G: nx.Graph, u: Any, v: Any, time_attr: str) -> float:
    ed = G.get_edge_data(u, v) or {}
    t = ed.get(time_attr, 0.0)
    return float(t) if t is not None else 0.0


def _neighbors(G: nx.Graph, u: Any) -> List[Any]:
    try:
        return list(G.successors(u))   # DiGraph
    except Exception:
        return list(G.neighbors(u))    # Graph


def _preds(G: nx.Graph, u: Any) -> List[Any]:
    try:
        return list(G.predecessors(u)) # DiGraph
    except Exception:
        return list(G.neighbors(u))    # Graph (simetria)


def _dist_xy(G: nx.Graph, a: Any, b: Any) -> float:
    xa, ya = G.nodes[a].get("pos", (None, None))
    xb, yb = G.nodes[b].get("pos", (None, None))
    if xa is None or xb is None:
        return 0.0
    return math.hypot(xa - xb, ya - yb)


def _blocked_by_risk(G: nx.Graph, n: Any, risk_attr: str) -> bool:
    """Bloqueia nós acima de um limiar de risco, se existir em config."""
    limit = getattr(_cfg, "RISCO_MAXIMO_CELULA", None)
    if limit is None:
        return False
    r = float(G.nodes[n].get(risk_attr, 0.0))
    return r >= float(limit)


# ---------- A* auxiliar para "lambda search" (risco + λ·tempo) ----------
def _astar_risk_plus_lambda_time(
    G: nx.Graph, start: Any, goal: Any, lam: float,
    risk_attr: str, time_attr: str, vmax: float
) -> Tuple[Optional[List[Any]], float, float]:
    def w(u, v):
        r = float(G.nodes[v].get(risk_attr, 0.0))
        t = _edge_time(G, u, v, time_attr)
        return _log_cost_from_risk(r) + lam * t

    def h(n):
        # lower bound de tempo ponderado por λ (admissível)
        return lam * (_dist_xy(G, n, goal) / max(vmax, 1e-9))

    openq: List[Tuple[float, Any]] = []
    g: Dict[Any, float] = {start: 0.0}
    parent: Dict[Any, Any] = {start: None}

    heapq.heappush(openq, (h(start), start))

    while openq:
        _, u = heapq.heappop(openq)
        if u == goal:
            break
        for v in _neighbors(G, u):
            if _blocked_by_risk(G, v, risk_attr):
                continue
            ng = g[u] + w(u, v)
            if ng < g.get(v, float("inf")):
                g[v] = ng
                parent[v] = u
                heapq.heappush(openq, (ng + h(v), v))

    if goal not in parent:
        return None, float("inf"), float("inf")

    # Reconstrução
    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = parent.get(cur)
    path.reverse()

    # Métricas
    tot_t, tot_r = 0.0, 0.0
    for i in range(1, len(path)):
        u, v = path[i - 1], path[i]
        tot_t += _edge_time(G, u, v, time_attr)
        tot_r += _log_cost_from_risk(float(G.nodes[v].get(risk_attr, 0.0)))
    return path, tot_t, tot_r


# ---------- LTA*/LPA* estático (objetivo: risco) ----------
def plan_path(
    G: nx.Graph,
    start: Any,
    goal: Any,
    budget_s: Optional[float] = None,
    risk_attr: str = "risk",
    time_attr: str = "time",
    budget_tolerance: float = 0.02,  # 2% de folga para arredondamentos
) -> Dict[str, Any]:
    """
    Retorna:
      { ok, path, total_risk_log, total_time, expanded, note }
    """
    res = {
        "ok": False,
        "path": None,
        "total_risk_log": float("inf"),
        "total_time": float("inf"),
        "expanded": 0,
        "note": "",
    }

    if start not in G or goal not in G:
        res["note"] = "invalid_start_or_goal"
        return res

    # vmax observado (p/ heurística no fallback lambda_search)
    vmax = 0.0
    for _, _, d in G.edges(data=True):
        t = d.get(time_attr, None)
        dist = d.get("distance", None)
        if t and t > 1e-9 and dist and dist > 1e-9:
            vmax = max(vmax, dist / t)
    if vmax <= 0.0:
        vmax = 1.0

    # Estruturas LPA* (start como fonte)
    g: Dict[Any, float] = {}
    rhs: Dict[Any, float] = {}
    parent: Dict[Any, Any] = {}  # predecessor que minimiza rhs[n]

    for n in G.nodes:
        g[n] = float("inf")
        rhs[n] = float("inf")
        parent[n] = None
    rhs[start] = 0.0

    def calc_key(n: Any) -> Tuple[float, float]:
        mn = min(g[n], rhs[n])
        # h = 0 (robustez/kiss para subgrafo local)
        return (mn, mn)

    OPEN: List[Tuple[float, float, Any]] = []
    heapq.heappush(OPEN, calc_key(start) + (start,))

    def update_node(n: Any):
        if n != start:
            best = float("inf")
            best_p = None
            for p in _preds(G, n):
                if _blocked_by_risk(G, n, risk_attr):
                    continue
                gc = g.get(p, float("inf"))
                c = _log_cost_from_risk(float(G.nodes[n].get(risk_attr, 0.0)))
                cand = gc + c
                if cand < best:
                    best = cand
                    best_p = p
            rhs[n] = best
            parent[n] = best_p
        heapq.heappush(OPEN, calc_key(n) + (n,))

    expanded = 0
    # Loop principal LPA* (ComputeShortestPath)
    while True:
        top = OPEN[0] if OPEN else (float("inf"), float("inf"), None)
        if (top[0], top[1]) >= calc_key(goal) and rhs[goal] == g[goal]:
            break

        _, _, u = heapq.heappop(OPEN)
        expanded += 1

        if g[u] > rhs[u]:
            g[u] = rhs[u]
        else:
            g[u] = float("inf")
            update_node(u)

        for s in _neighbors(G, u):
            update_node(s)

        if expanded > G.number_of_nodes() * 6:
            res["note"] += "|expanded_guard"
            break

    # Reconstrução por 'parent' (predecessor preferido)
    if math.isinf(g.get(goal, float("inf"))):
        res["note"] += "|no_path"
        return res

    path = []
    cur = goal
    seen = set()
    steps_guard = max(2, G.number_of_nodes() + 5)
    for _ in range(steps_guard):
        if cur is None:
            res["note"] += "|reconstruct_fail"
            return res
        path.append(cur)
        if cur == start:
            break
        seen.add(cur)
        cur = parent.get(cur)
        if cur in seen:
            res["note"] += "|reconstruct_cycle"
            return res
    path.reverse()
    if path[0] != start or path[-1] != goal:
        res["note"] += "|goal_not_reached"
        return res

    # Métricas
    tot_t, tot_r = 0.0, 0.0
    for i in range(1, len(path)):
        u, v = path[i - 1], path[i]
        tot_t += _edge_time(G, u, v, time_attr)
        tot_r += _log_cost_from_risk(float(G.nodes[v].get(risk_attr, 0.0)))

    # Orçamento: se rebentar, tenta lambda search para caber
    if budget_s is not None and tot_t > float(budget_s) * (1.0 + budget_tolerance):
        lam = 1e-6
        ok_path, ok_t, ok_r = None, float("inf"), float("inf")
        for _ in range(10):  # 10 iterações são suficientes em janelas locais
            p2, t2, r2 = _astar_risk_plus_lambda_time(G, start, goal, lam, risk_attr, time_attr, vmax)
            if p2 and t2 <= float(budget_s) * (1.0 + budget_tolerance):
                ok_path, ok_t, ok_r = p2, t2, r2
                break
            lam *= 2.0
        if ok_path:
            res.update({
                "ok": True,
                "path": ok_path,
                "total_time": ok_t,
                "total_risk_log": ok_r,
                "expanded": expanded,
                "note": res["note"] + "|lambda_search",
            })
            return res

        res["note"] += "|budget_exceeded"
        return res

    res.update({
        "ok": True,
        "path": path,
        "total_time": tot_t,
        "total_risk_log": tot_r,
        "expanded": expanded,
        "note": res["note"] + "|native",
    })
    return res
