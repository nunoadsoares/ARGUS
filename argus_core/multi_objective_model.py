# =============================================================================
# Módulo para construção do grafo e pathfinding multi-objetivo (Tempo vs Risco)
# VERSÃO FINAL OTIMIZADA (APULSE ORIGINAL):
#   - Usa o A*-Pulse “original” (apulse_min_risk_with_time_budget) para
#     minimizar risco (log) com orçamento de tempo.
#   - Lê o risco de uma matriz pré-calculada (atributo 'risk' em cada nó).
#   - Tempo está nas arestas ('time'), calculado a partir de distâncias e modelo
#     de velocidade (speed_model.get_max_speed).
# =============================================================================

import os
import sys
import importlib.util
import math
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import box

# --- DEPENDÊNCIAS DO PROJETO (config + speed_model) ---
try:
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    import config

    vigilant_file = os.path.join(project_root, 'UGV', 'Vigilant', 'speed_model.py')
    if not os.path.isfile(vigilant_file):
        raise FileNotFoundError(f"Módulo 'speed_model' não encontrado em: {vigilant_file}")

    spec = importlib.util.spec_from_file_location('speed_model', vigilant_file)
    speed_model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(speed_model)

except (ImportError, FileNotFoundError) as e:
    print(f"❌ [ERRO CRÍTICO][multi_objective_model] Falha ao carregar dependências: {e}")
    sys.exit(1)

# --- APULSE (ORIGINAL) ---
try:
    # usa a versão original que movemos para apulse.py
    from .apulse import apulse_min_risk_with_time_budget
except Exception as e:
    print(f"❌ [ERRO CRÍTICO][multi_objective_model] Falha ao importar 'apulse.py': {e}")
    sys.exit(1)


# ------------------------------------------------------------------------------
# FUNÇÃO DE CUSTO LOGARÍTMICO (risco → custo aditivo)
# ------------------------------------------------------------------------------
def _calculate_log_cost(risk_value: float) -> float:
    """Calcula o custo logarítmico a partir de um valor de risco ∈ [0,1]."""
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


# ------------------------------------------------------------------------------
# GERAÇÃO DO GRAFO
# ------------------------------------------------------------------------------
def criar_grafo_com_slope(gdf_grid, obstaculos_gdf, alt2d_filled, slope2d, idx_matrix, mat_index_to_gid):
    """
    Constrói grafo direcionado (DiGraph) com:  <-- [ALTERAÇÃO 1]: Docstring
      - Atributos do nó: pos=(x,y), altitude, grupo (tipo de terreno), slope (declive), risk (deverá ser preenchido fora)
      - Atributos da aresta: distance (euclidiana), time (distância / vmax)
    Aplica filtro geométrico simples com bounding-box para evitar arestas que cruzam obstáculos.
    """
    if gdf_grid is None or gdf_grid.empty:
        print("❌ [ERRO][graph] GeoDataFrame da grelha inválido.")
        return None

    coords = np.asarray([[p.x, p.y] for p in gdf_grid.geometry], dtype=np.float64)
    gids = gdf_grid.index.values
    G = nx.DiGraph()  # <-- [ALTERAÇÃO 2]: Mudado de nx.Graph() para nx.DiGraph()

    # Nó: pos, altitude, grupo, slope
    for gid in gids:
        if gid not in idx_matrix:
            continue
        r, c = idx_matrix[gid]
        node_data = gdf_grid.loc[gid]
        G.add_node(
            gid,
            pos=(node_data.geometry.x, node_data.geometry.y),
            altitude=float(node_data["Altitude"]),
            grupo=node_data["Grupo_Terreno"],
            slope=float(slope2d[r, c]) if (0 <= r < slope2d.shape[0] and 0 <= c < slope2d.shape[1]) else 0.0
            # 'risk' deve ser injetado noutro passo: G.nodes[gid]['risk'] = matriz_risco[r,c]
        )

    # Vizinhança geométrica até DIST_MAX
    tree = cKDTree(coords)
    pares = tree.query_pairs(config.DIST_MAX, output_type="ndarray")

    obst_sindex = obstaculos_gdf.sindex if (obstaculos_gdf is not None and not obstaculos_gdf.empty) else None
    edges_to_add = []

    for i, j in pares:
        u, v = gids[i], gids[j]
        pos_u, pos_v = G.nodes[u]['pos'], G.nodes[v]['pos']

        # Rejeitar se a bounding box cruza algum obstáculo (teste barato)
        if obst_sindex is not None:
            bb = box(min(pos_u[0], pos_v[0]), min(pos_u[1], pos_v[1]),
                     max(pos_u[0], pos_v[0]), max(pos_u[1], pos_v[1]))
            possible_hits_idx = list(obst_sindex.intersection(bb.bounds))
            if possible_hits_idx and obstaculos_gdf.iloc[possible_hits_idx].intersects(bb).any():
                continue

        dist = float(np.hypot(pos_u[0] - pos_v[0], pos_u[1] - pos_v[1]))
        if dist < 1e-6:
            continue

        # --- [ALTERAÇÃO 3]: Bloco de custo assimétrico ---
        # Substitui o bloco original
        
        # --- Aresta U -> V ---
        # (Deslocação de u para v: declive u->v, terreno de u)
        delta_alt_uv = float(G.nodes[v]['altitude']) - float(G.nodes[u]['altitude'])
        slope_uv = delta_alt_uv / dist if dist > 1e-6 else 0.0
        # Usa o grupo de terreno de U (origem) e o declive u->v
        vmax_uv = float(speed_model.get_max_speed(G.nodes[u]['grupo'], slope_uv))
        tempo_uv = dist / vmax_uv if vmax_uv > 1e-6 else float('inf')
        
        edges_to_add.append((u, v, {'distance': dist, 'time': tempo_uv}))

        # --- Aresta V -> U ---
        # (Deslocação de v para u: declive v->u, terreno de v)
        delta_alt_vu = -delta_alt_uv  # O declive é o oposto
        slope_vu = delta_alt_vu / dist if dist > 1e-6 else 0.0
        # Usa o grupo de terreno de V (origem) e o declive v->u
        vmax_vu = float(speed_model.get_max_speed(G.nodes[v]['grupo'], slope_vu))
        tempo_vu = dist / vmax_vu if vmax_vu > 1e-6 else float('inf')
        
        edges_to_add.append((v, u, {'distance': dist, 'time': tempo_vu}))
        # --- Fim da [ALTERAÇÃO 3] ---

    G.add_edges_from(edges_to_add)
    return G


# ------------------------------------------------------------------------------
# FUNÇÃO PRINCIPAL DE DESPACHO
# ------------------------------------------------------------------------------
def encontrar_caminho_otimizado(G, ponto_inicial, ponto_final):
    """
    Encontra o caminho de acordo com config.MODO_OTIMIZACAO:
      - 'PONDERADO'                 → A* com custo ponderado (tempo vs risco log)
      - 'MIN_TEMPO_COM_RISCO_MAX'   → Mínimo tempo com cap no risco por célula
      - 'MIN_RISCO_COM_TEMPO_MAX'   → APULSE (minimiza risco log com orçamento de tempo)

    Pré-condição:
      - G.nodes[n]['risk'] já preenchido (prob. deteção ∈ [0,1]).
      - G.edges[u,v]['time'] preenchido em segundos.
    """
    if G is None or G.number_of_nodes() == 0:
        return None, None, False

    # Encontrar nós mais próximos das coordenadas (início e fim)
    node_coords = np.array([data['pos'] for _, data in G.nodes(data=True)])
    node_gids = list(G.nodes)
    tree = cKDTree(node_coords)
    _, start_idx = tree.query([ponto_inicial.x, ponto_inicial.y])
    _, goal_idx = tree.query([ponto_final.x, ponto_final.y])
    start_node, goal_node = node_gids[start_idx], node_gids[goal_idx]

    modo = str(config.MODO_OTIMIZACAO).upper()
    print(f"INFO: A usar o modo de otimização: {modo} com Custo de Risco Logarítmico.")

    if modo == "BALANCED":
        path, violated = _caminho_ponderado(G, start_node, goal_node)
    elif modo == "FAST--WITHIN--RISK":
        path, violated = _caminho_min_tempo_com_risco_max(G, start_node, goal_node)
    elif modo == "SAFE--WITHIN--TIME":
        path, violated = _caminho_min_risco_com_tempo_max(G, start_node, goal_node)
    else:
        print(f"❌ [ERRO][path] Modo de otimização '{config.MODO_OTIMIZACAO}' desconhecido.")
        return None, None, False

    if not path:
        print("❌ [ERRO][path] Não foi encontrado um caminho válido com os critérios definidos.")
        return None, None, False

    coords_path = np.array([G.nodes[n]['pos'] for n in path])
    return path, coords_path, violated


# ------------------------------------------------------------------------------
# MODOS DE OTIMIZAÇÃO
# ------------------------------------------------------------------------------
def _caminho_ponderado(G, start_node, goal_node):
    """
    A* com custo: alpha * tempo_normalizado + (1-alpha) * risco_log_normalizado.
    """
    alpha = float(getattr(config, "ALPHA_PESO_TEMPO", 0.5))

    tempos_validos = [d.get('time', np.inf) for _, _, d in G.edges(data=True) if np.isfinite(d.get('time', np.inf))]
    tempo_max = max(tempos_validos) if tempos_validos else 1.0

    riscos_validos = []
    for n in G.nodes:
        rv = _calculate_log_cost(G.nodes[n].get('risk', 0.0))
        if math.isfinite(rv):
            riscos_validos.append(rv)
    log_risk_max = max(riscos_validos) if riscos_validos else 1.0
    if log_risk_max == 0:
        log_risk_max = 1.0

    def weighted_cost(u, v, edge_data):
        time_cost = edge_data.get('time', np.inf)
        
        # CORREÇÃO: Se uma aresta é intransponível (tempo infinito),
        # o seu custo total é sempre infinito.
        if not math.isfinite(time_cost):
            return float('inf')

        # Se chegámos aqui, o tempo é finito e o resto do cálculo é seguro.
        norm_time = (time_cost / tempo_max) if tempo_max > 0 else 0.0

        risk_v = G.nodes[v].get('risk', 0.0)
        log_risk_cost = _calculate_log_cost(risk_v)
        norm_log_risk = (log_risk_cost / log_risk_max) if log_risk_max > 0 else 0.0

        return alpha * norm_time + (1.0 - alpha) * norm_log_risk

    try:
        path = nx.astar_path(G, start_node, goal_node, weight=weighted_cost)
        return path, False
    except nx.NetworkXNoPath:
        return [], False


def _caminho_min_tempo_com_risco_max(G, start_node, goal_node):
    """
    A* mínimo tempo com filtro de nós cujo risco(célula) > RISCO_MAXIMO_CELULA.
    Se não existir caminho, fallback para “rota de máxima sobrevivência” (menor risco log).
    """
    risco_max = float(getattr(config, "RISCO_MAXIMO_CELULA", 1.0))

    # FILTRAGEM PRÉVIA DE NÓS PERIGOSOS
    G_filtered = G.copy()
    nodes_to_remove = [n for n, d in G_filtered.nodes(data=True) if d.get('risk', 1.0) > risco_max]
    G_filtered.remove_nodes_from(nodes_to_remove)

    try:
        if not (G_filtered.has_node(start_node) and G_filtered.has_node(goal_node)):
            raise nx.NetworkXNoPath

        v_max_global = 1.0
        velocidades_validas = [d['distance'] / d['time']
                                 for _, _, d in G.edges(data=True)
                                 if d.get('time', 0) and d.get('time', 0) > 1e-9]
        if velocidades_validas:
            v_max_global = max(velocidades_validas)

        def heuristic_tempo(u, v):
            # Como G_filtered é um DiGraph, G_filtered.nodes[u] funciona bem
            pos_u, pos_v = G_filtered.nodes[u]['pos'], G_filtered.nodes[v]['pos']
            distancia = float(np.hypot(pos_u[0] - pos_v[0], pos_u[1] - pos_v[1]))
            return distancia / v_max_global if v_max_global > 1e-9 else 0.0

        path = nx.astar_path(G_filtered, start_node, goal_node, heuristic=heuristic_tempo, weight='time')
        return path, False

    except nx.NetworkXNoPath:
        print(f"⚠️ Nenhum caminho com risk ≤ {risco_max}. A calcular rota de máxima sobrevivência.")
        def log_risk_cost_func(u, v, edge_data):
            # Primeiro, verifica se a aresta é fisicamente transitável
            time_cost = edge_data.get('time', float('inf'))
            if not math.isfinite(time_cost):
                return float('inf') # Se for intransitável, o custo é infinito
            
            # Se for transitável, o custo é apenas o log-risk do nó de destino
            return _calculate_log_cost(G.nodes[v].get('risk', 0.0))
        try:
            path_safest = nx.astar_path(G, start_node, goal_node, weight=log_risk_cost_func)
            return path_safest, True
        except nx.NetworkXNoPath:
            return [], False


def _caminho_min_risco_com_tempo_max(G, start_node, goal_node):
    """
    APULSE (Python, ORIGINAL) — Minimiza risco (log) sujeito a orçamento em tempo.
    """
    tempo_max = float(getattr(config, "TEMPO_MAXIMO_PERCURSO_SEGUNDOS", 600.0))
    step_cfg = getattr(config, "TIME_STEP_SECONDS", 1)  # tal como tinhas no original

    print("INFO: A executar busca A*-Pulse (Python)...")
    res = apulse_min_risk_with_time_budget(
        G,
        start=start_node,
        goal=goal_node,
        budget_seconds=tempo_max,
        risk_attr="risk",
        time_attr="time",
        time_step_seconds=step_cfg,
        verbose=True
    )

    if not res.ok or not res.path_nodes:
        print(f"\n⚠️ Nenhum caminho respeita o tempo ≤ {tempo_max/60:.1f} min. A devolver rota mais rápida possível.")
        try:
            path_fastest, _ = _caminho_min_tempo_com_risco_max(G, start_node, goal_node)
            return path_fastest, True
        except nx.NetworkXNoPath:
            return [], False

    mins, secs = divmod(int(res.total_time), 60)
    print(f"INFO: Solução A*-Pulse encontrada. Risco Acumul.: {res.total_risk_log:.3f}, Tempo: {mins}m {secs:02d}s")
    return res.path_nodes, False