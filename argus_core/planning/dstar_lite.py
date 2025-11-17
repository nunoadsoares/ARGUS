# C:\Users\nunos\Desktop\ARGUS\argus_core\planning\dstar_lite.py
# -----------------------------------------------------------------------------
# D* Lite (estático/local) — objetivo: MINIMIZAR RISCO-LOG, respeitando o budget.
#
# Essência:
#   - Custo de transição: c(u->v) = log_cost(risk[v]) + ε·time(u,v)
#       (ε é só tie-break; mantém o ótimo no risco e estabiliza o caminho).
#   - Heurística: h=0 (mais robusto na janela local).
#   - Orçamento: verificação final; se exceder, tentativa interna de "lambda search"
#       com um A* de risco + λ·tempo para reduzir o tempo até caber no budget.
#   - Reconstrução do caminho com parent[] para evitar loops/FAIL.
#   - Poda opcional por risco máximo (se config.RISCO_MAXIMO_CELULA existir).
#
# API:
#   plan_path(G, start, goal, budget_s=None, risk_attr="risk", time_attr="time",
#             tie_time_eps=1e-6, budget_tolerance=0.02)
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
        RISCO_MAXIMO_CELULA = None  # sem poda por risco se não houver config


# ---------- utilidades de custo ----------
def _log_cost_from_risk(r: float) -> float:
    """Custo log coerente com o CORE (−log(1−r)), seguro para r→1."""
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


def _dist_xy(G: nx.Graph, a: Any, b: Any) -> float:
    xa, ya = G.nodes[a].get("pos", (None, None))
    xb, yb = G.nodes[b].get("pos", (None, None))
    if xa is None or xb is None:
        return 0.0
    return math.hypot(xa - xb, ya - yb)


def _blocked_by_risk(G: nx.Graph, n: Any, risk_attr: str) -> bool:
    """Opcional: bloqueia nós acima de um limiar de risco (se definido em config)."""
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
        t = _edge_time(G, u, v, time_attr)
        r = float(G.nodes[v].get(risk_attr, 0.0))
        return _log_cost_from_risk(r) + lam * t

    def h(n):
        # lower bound de tempo ponderado por λ (admissível)
        return lam * (_dist_xy(G, n, goal) / max(vmax, 1e-9))

    openq: List[Tuple[float, Any]] = []
    heapq.heappush(openq, (0.0, start))
    g: Dict[Any, float] = {start: 0.0}
    parent: Dict[Any, Any] = {start: None}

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

    # Reconstrução e métricas
    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = parent.get(cur)
    path.reverse()

    total_t, total_r = 0.0, 0.0
    for i in range(1, len(path)):
        u, v = path[i - 1], path[i]
        total_t += _edge_time(G, u, v, time_attr)
        total_r += _log_cost_from_risk(float(G.nodes[v].get(risk_attr, 0.0)))
    return path, total_t, total_r


# ---------- D* Lite "estático" (objetivo: risco) ----------
def plan_path(
    G: nx.Graph,
    start: Any,
    goal: Any,
    budget_s: Optional[float] = None,
    risk_attr: str = "risk",
    time_attr: str = "time",
    tie_time_eps: float = 1e-6,        # peso minúsculo no tempo (apenas tie-break)
    budget_tolerance: float = 0.02,    # 2% de folga para arredondamentos
) -> Dict[str, Any]:
    """
    Retorna dict:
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

    # velocidade máx. observada (p/ heurística de tempo no fallback)
    vmax = 0.0
    for _, _, d in G.edges(data=True):
        t = d.get(time_attr, None)
        dist = d.get("distance", None)
        if t and t > 1e-9 and dist and dist > 1e-9:
            vmax = max(vmax, dist / t)
    if vmax <= 0.0:
        vmax = 1.0

    # custo de transição (risco primário + tie do tempo)
    def trans_cost(u, v):
        r = float(G.nodes[v].get(risk_attr, 0.0))
        t = _edge_time(G, u, v, time_attr)
        return _log_cost_from_risk(r) + tie_time_eps * t

    # g/rhs “reverso” (goal como fonte), OPEN com chaves tipo LPA*/D* Lite
    g: Dict[Any, float] = {}
    rhs: Dict[Any, float] = {}
    parent_pref: Dict[Any, Any] = {}  # sucessor preferido que minimiza rhs(x)

    for n in G.nodes:
        g[n] = float("inf")
        rhs[n] = float("inf")
    rhs[goal] = 0.0

    def calc_key(n: Any, s_current: Any, k_m: float) -> Tuple[float, float]:
        # h=0 para robustez (janela pequena); chave standard (k1, k2)
        mn = min(g.get(n, float("inf")), rhs.get(n, float("inf")))
        return (mn + 0.0 + k_m, mn)

    OPEN: List[Tuple[float, float, Any]] = []
    k_m = 0.0
    heapq.heappush(OPEN, calc_key(goal, start, k_m) + (goal,))

    expanded = 0

    def update_vertex(x: Any, s_current: Any):
        """Atualiza rhs[x] = min_{s∈Succ(x)} c(x,s)+g[s] e reinsere em OPEN se inconsistente."""
        if x != goal:
            best_rhs = float("inf")
            best_succ = None
            for s in _neighbors(G, x):
                if _blocked_by_risk(G, s, risk_attr):
                    continue
                cand = trans_cost(x, s) + g.get(s, float("inf"))
                if cand < best_rhs:
                    best_rhs = cand
                    best_succ = s
            rhs[x] = best_rhs
            if best_succ is not None:
                parent_pref[best_succ] = x  # arco preferido x->best_succ
        if g[x] != rhs[x]:
            heapq.heappush(OPEN, calc_key(x, s_current, k_m) + (x,))

    def top_key() -> Tuple[float, float]:
        if OPEN:
            k1, k2, _ = OPEN[0]
            return (k1, k2)
        return (float("inf"), float("inf"))

    # ComputeShortestPath (D* Lite estático)
    while (g[start] != rhs[start]) or (top_key() < calc_key(start, start, k_m)):
        if not OPEN:
            break

        k_old = top_key()
        k1, k2, u = heapq.heappop(OPEN)

        # revalida chave (pode estar stale)
        if (k1, k2) > calc_key(u, start, k_m):
            heapq.heappush(OPEN, calc_key(u, start, k_m) + (u,))
            res["note"] += "|stale_skip"
            continue

        if g[u] > rhs[u]:
            g[u] = rhs[u]
            for p in _neighbors(G, u):
                update_vertex(p, start)
        else:
            g[u] = float("inf")
            update_vertex(u, start)
            for p in _neighbors(G, u):
                update_vertex(p, start)

        expanded += 1
        if expanded > G.number_of_nodes() * 6:
            res["note"] += "|expanded_guard"
            break

    # Reconstrução forward com preferência pelos arcos parentados
    if math.isinf(g.get(start, float("inf"))):
        res["note"] += "|no_path"
        return res

    path = [start]
    cur = start
    seen = {start}
    max_steps = max(2, G.number_of_nodes() + 5)

    for _ in range(max_steps):
        if cur == goal:
            break
        best, best_val = None, float("inf")
        for s in _neighbors(G, cur):
            if _blocked_by_risk(G, s, risk_attr):
                continue
            val = g.get(s, float("inf")) + trans_cost(cur, s)
            # preferência se parent_pref[s] == cur (estabiliza)
            if parent_pref.get(s) == cur:
                val -= 1e-12
            if val < best_val:
                best_val, best = val, s
        if best is None or best in seen:
            res["note"] += "|reconstruct_fail"
            return res
        path.append(best)
        seen.add(best)
        cur = best

    if path[-1] != goal:
        res["note"] += "|goal_not_reached"
        return res

    # Métricas
    tot_t, tot_r = 0.0, 0.0
    for i in range(1, len(path)):
        u, v = path[i - 1], path[i]
        tot_t += _edge_time(G, u, v, time_attr)
        tot_r += _log_cost_from_risk(float(G.nodes[v].get(risk_attr, 0.0)))

    # Orçamento: se rebentar, tenta "lambda search" (risco + λ·tempo) para caber
    if budget_s is not None and tot_t > float(budget_s) * (1.0 + budget_tolerance):
        lam = 1e-6  # começa com peso pequeno no tempo e vai aumentando
        ok_path, ok_t, ok_r = None, float("inf"), float("inf")

        # calcula vmax uma vez (já feito acima)
        for _ in range(10):  # até 10 tentativas
            p2, t2, r2 = _astar_risk_plus_lambda_time(G, start, goal, lam, risk_attr, time_attr, vmax)
            if p2 and t2 <= float(budget_s) * (1.0 + budget_tolerance):
                ok_path, ok_t, ok_r = p2, t2, r2
                break
            lam *= 2.0  # penaliza mais o tempo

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
