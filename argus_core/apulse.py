# C:\Users\nunos\Desktop\ARGUS\argus_core\apulse.py
# -----------------------------------------------------------------------------
# APULSE (versão "original" em Python) — minimiza risco (log) com orçamento
# de tempo. Implementa:
#   - Heurística exata por Dijkstra reverso:
#       * time_to_goal  (tempo mínimo até ao goal)
#       * risk_to_goal  (risco-log mínimo até ao goal)
#   - Dominância por (nó, floor(tempo/time_step))  ← time-buckets
#   - Fila de prioridade por f = g_risk + h_risk
#   - Sem métricas pesadas/overhead. Foco em comportamento idêntico ao que
#     tinhas embutido no multi_objective_model.
# -----------------------------------------------------------------------------

import heapq
import math
import time
import networkx as nx


# Resultado leve, sem métricas extra
class ApulseResult:
    __slots__ = ("ok", "path_nodes", "total_time", "total_risk_log",
                 "time_step_used", "refine_attempts", "expanded_peak", "mem_est_kb")
    def __init__(self, ok=False, path_nodes=None, total_time=float("inf"),
                 total_risk_log=float("inf"), time_step_used=1, refine_attempts=0,
                 expanded_peak=0, mem_est_kb=0):
        self.ok = ok
        self.path_nodes = path_nodes or []
        self.total_time = total_time
        self.total_risk_log = total_risk_log
        self.time_step_used = time_step_used
        self.refine_attempts = refine_attempts
        self.expanded_peak = expanded_peak
        self.mem_est_kb = mem_est_kb


def _calc_log_cost(risk_value: float) -> float:
    """Custo logarítmico a partir de um valor de risco ∈ [0,1]."""
    if risk_value is None:
        return float('inf')
    if risk_value >= 1.0:
        return float('inf')
    if risk_value < 0.0:
        risk_value = 0.0
    survival_prob = 1.0 - risk_value
    if survival_prob < 1e-9:
        return float('inf')
    return -math.log(survival_prob)


def apulse_min_risk_with_time_budget(
    G,
    start,
    goal,
    budget_seconds,
    risk_attr: str = "risk",
    time_attr: str = "time",
    time_step_seconds: int | None = None,
    verbose: bool = False,
) -> ApulseResult:
    """
    Versão original do A*-Pulse (Python) movida para módulo.
    Minimiza risco acumulado (log) com orçamento de tempo (segundos).

    Returns:
        ApulseResult com:
            - ok (bool)
            - path_nodes (lista de nós)
            - total_time (seg)
            - total_risk_log (soma dos log-costs)
            - time_step_used (igual a time_step_seconds ou 1)
            - refine_attempts=0, expanded_peak (aprox), mem_est_kb=0
    """
    res = ApulseResult(ok=False, path_nodes=[], total_time=float("inf"),
                       total_risk_log=float("inf"),
                       time_step_used=max(1, int(time_step_seconds or 1)),
                       refine_attempts=0, expanded_peak=0, mem_est_kb=0)

    if G is None or G.number_of_nodes() == 0:
        return res
    if start not in G or goal not in G:
        return res

    # 1) Heurísticas (Dijkstra reverse) — idênticas ao original
    if verbose:
        print("INFO: A executar busca A*-Pulse...")

    try:
        time_to_goal = nx.single_source_dijkstra_path_length(G, goal, weight=time_attr)
        risk_to_goal = nx.single_source_dijkstra_path_length(
            G, goal, weight=lambda u, v, d: _calc_log_cost(G.nodes[v].get(risk_attr, 1.0))
        )
    except nx.NetworkXNoPath:
        if verbose:
            print(f"❌ ERRO: Nó de destino {goal} inalcançável.")
        return res

    # 2) Pesquisa guiada com dominância por buckets de tempo
    step = max(1, int(time_step_seconds or 1))
    open_heap = []  # itens: (est_total_risk, g_risk, g_time, node, path)
    heapq.heappush(open_heap, (risk_to_goal.get(start, 0.0), 0.0, 0.0, start, [start]))

    visited_best_risk: dict[tuple[int, int], float] = {}  # (node, bucket) -> best g_risk
    best_solution_path = None
    best_solution_risk = float('inf')
    best_solution_time = float('inf')

    nodes_processed = 0
    last_debug_time = time.time()
    peak_pq = 1

    while open_heap:
        if len(open_heap) > peak_pq:
            peak_pq = len(open_heap)

        est_total_risk, current_risk, current_time, current_node, path = heapq.heappop(open_heap)
        nodes_processed += 1

        if verbose:
            now = time.time()
            if now - last_debug_time > 1.0:
                last_debug_time = now
                print(
                    f"\r[DEBUG] Nós processados: {nodes_processed} | "
                    f"Fila: {len(open_heap)} | Melhor Risco: {best_solution_risk:.2f}...",
                    end="", flush=True
                )

        # Dominância por (nó, bucket_de_tempo)
        time_bucket = int(current_time // step)
        state = (current_node, time_bucket)
        prev_best = visited_best_risk.get(state, float('inf'))
        if current_risk >= prev_best:
            continue
        visited_best_risk[state] = current_risk

        # Critério de orçamento
        t2g_here = time_to_goal.get(current_node, float('inf'))
        if current_time + t2g_here > budget_seconds:
            continue

        # Chegada ao goal → regista, mas continua (como no original)
        if current_node == goal:
            if current_risk < best_solution_risk:
                best_solution_risk = current_risk
                best_solution_time = current_time
                best_solution_path = path
                if verbose:
                    mins, secs = divmod(int(current_time), 60)
                    print(f"\n[INFO] Nova solução encontrada! Risco: {current_risk:.2f}, Tempo: {mins}m {secs:02d}s")
            # não dá break → continua a procurar rota com risco ainda menor
            continue

        # Expandir vizinhos
        for neighbor in G.neighbors(current_node):
            ed = G.get_edge_data(current_node, neighbor)
            time_to_neighbor = ed.get(time_attr, float('inf'))
            if not math.isfinite(time_to_neighbor):
                continue

            new_time = current_time + time_to_neighbor
            t2g_next = time_to_goal.get(neighbor, float('inf'))
            if new_time + t2g_next > budget_seconds:
                continue

            risk_v = _calc_log_cost(G.nodes[neighbor].get(risk_attr, 1.0))
            if not math.isfinite(risk_v):
                continue

            new_risk = current_risk + risk_v

            est = new_risk + risk_to_goal.get(neighbor, float('inf'))
            if est >= best_solution_risk:
                continue

            new_path = path + [neighbor]
            heapq.heappush(open_heap, (est, new_risk, new_time, neighbor, new_path))

    if verbose:
        print("\r" + " " * 120 + "\r", end="", flush=True)
        print("  → Busca concluída.")

    if best_solution_path:
        res.ok = True
        res.path_nodes = best_solution_path
        res.total_time = best_solution_time
        res.total_risk_log = best_solution_risk
        res.time_step_used = step
        res.refine_attempts = 0
        res.expanded_peak = peak_pq
        res.mem_est_kb = 0
    return res
