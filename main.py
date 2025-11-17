# C:\Users\nunos\Desktop\ARGUS\main.py
# Ponto de entrada principal para o cálculo de rota e visualização do projeto ARGUS
# VERSÃO FINAL OTIMIZADA + PATCH DINÂMICO: seleção do melhor algoritmo por risk_log.

import os
import sys
import time
import math
import traceback
import pickle
import psutil  # <-- ADICIONADO

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.interpolate import griddata
from shapely.geometry import LineString

# imports extra (dinâmico + planners locais)
from dinamico import dynamic_threats as dyn
from dinamico import dynamic_obstacles as dynobs  # ← NOVO: obstáculos dinâmicos (círculo/retângulo/elipse)
from argus_core.planning import local_patch, planner_manager

# ─────────────────────────────────────────────────────────────────────────────
#  Importar configurações
# ─────────────────────────────────────────────────────────────────────────────
try:
    import config
except ImportError:
    print("❌ Erro: 'config.py' não encontrado.")
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
#  Importar módulos/funções do argus_core
# ─────────────────────────────────────────────────────────────────────────────
try:
    from argus_core import (
        terrain_processing,
        multi_objective_model,
        visualization,
        risk_assessment,
        interactive_viz,
    )
    from argus_core.multi_objective_model import _calculate_log_cost
except ImportError as e:
    print(f"❌ Erro: Módulo 'argus_core' ou 'interactive_viz' não encontrado ({e}).")
    sys.exit(1)

# ─────────────────────────────────────────────────────────────────────────────
#  Biblioteca externa UTM
# ─────────────────────────────────────────────────────────────────────────────
try:
    import utm  # noqa: F401
except ImportError as e:
    print(f"❌ Erro: Biblioteca 'utm' não encontrada ({e}). Instale.")
    sys.exit(1)


def _compute_metrics_for_path(G, path_gids):
    """Métricas reusáveis para PRE/PÓS (distância, tempo, risco log, PS) usando o risco que está nos nós do grafo."""
    if not path_gids or len(path_gids) < 2:
        return {"dist_m": 0.0, "time_s": 0.0, "risk_log": 0.0, "ps": 1.0, "n_nos": len(path_gids or [])}
    segs = list(zip(path_gids[:-1], path_gids[1:]))
    dist = sum(G.edges[u, v].get("distance", 0.0) for u, v in segs)
    ttot = sum(G.edges[u, v].get("time", 0.0) for u, v in segs)
    # risco cumulativo (log) com clamp ao ler dos nós
    eps = float(getattr(config, "EPS_RISK_FOR_LOG", 1e-9))
    rlog = 0.0
    for gid in path_gids[1:]:
        r = float(G.nodes[gid].get("risk", 1.0))
        r = min(1.0 - eps, max(0.0, r))
        rlog += _calculate_log_cost(r)
    k = float(getattr(config, "RISK_SCALING_FACTOR_K", 0.05))
    ps = math.exp(-k * rlog)
    return {"dist_m": dist, "time_s": ttot, "risk_log": rlog, "ps": ps, "n_nos": len(path_gids)}


def _compute_metrics_for_path_with_matrix(G, path_gids, idx_matrix, risk_matrix):
    """
    Métricas para um caminho, usando uma MATRIZ DE RISCO externa (ex.: estático + TODAS as ameaças dinâmicas).
    Distância/tempo continuam a vir do grafo (geometria e pesos originais).
    """
    if not path_gids or len(path_gids) < 2:
        return {"dist_m": 0.0, "time_s": 0.0, "risk_log": 0.0, "ps": 1.0, "n_nos": len(path_gids or [])}
    segs = list(zip(path_gids[:-1], path_gids[1:]))
    dist = sum(G.edges[u, v].get("distance", 0.0) for u, v in segs)
    ttot = sum(G.edges[u, v].get("time", 0.0) for u, v in segs)

    eps = float(getattr(config, "EPS_RISK_FOR_LOG", 1e-9))
    rlog = 0.0
    for gid in path_gids[1:]:
        if gid in idx_matrix:
            r, c = idx_matrix[gid]
            r_val = float(risk_matrix[r, c])
        else:
            r_val = 1.0
        r_val = min(1.0 - eps, max(0.0, r_val))
        rlog += _calculate_log_cost(r_val)

    k = float(getattr(config, "RISK_SCALING_FACTOR_K", 0.05))
    ps = math.exp(-k * rlog)
    return {"dist_m": dist, "time_s": ttot, "risk_log": rlog, "ps": ps, "n_nos": len(path_gids)}


def main_calculo_rota_e_risco(formation_width: int = 0):
    """
    Calcula rota, matriz de risco e relatório detalhado da missão.
    Usa pré-cálculo para máxima performance.
    """
    process = psutil.Process(os.getpid())  # <-- OBTÉM O PROCESSO ATUAL
    
    print("\n=== INÍCIO DO PROCESSO ARGUS ===")
    t0 = time.time()

    # 1. Carregamento de dados
    print("\n[1] Carregamento de dados:")
    t1 = time.time()
    obstaculos_originais = terrain_processing.carregar_obstaculos(config.OBSTACLES_SHP_PATH)
    gdf_grid, obstaculos_processados = terrain_processing.carregar_e_filtrar_grid(
        config.GRID_EXCEL_PATH, obstaculos_originais
    )
    threat_characteristics_gdf = risk_assessment.load_threat_characteristics(config.THREATS_EXCEL_PATH)
    location_prob_df = risk_assessment.load_location_probability(config.LOCATION_PROB_PATH)
    if gdf_grid is None or gdf_grid.empty:
        raise RuntimeError("Falha ao carregar/filtrar grelha de terreno.")
    print(f"       → Grelha: {len(gdf_grid)} pontos | Obstáculos: {len(obstaculos_originais)}")
    print(f"       Tempo: {time.time() - t1:.2f}s")

    # 2. Processamento do terreno
    print("\n[2] Processamento do terreno e cálculo de inclinação:")
    t2 = time.time()
    (
        alt2d_filled,
        slope2d,
        idx_matrix,
        mat_index_to_gid,
        rows,
        cols,
        ref_x,
        ref_y,
    ) = terrain_processing.criar_grade_2d_ref(gdf_grid)
    if alt2d_filled is None:
        raise RuntimeError("Falha ao criar grade 2D a partir da grelha de terreno.")
    print(f"       → Grade 2D: {rows}x{cols} células")
    print(f"       Tempo: {time.time() - t2:.2f}s")

    # 3. Construção do grafo
    print("\n[3] Construção do grafo de navegação:")
    t3 = time.time()
    G = multi_objective_model.criar_grafo_com_slope(
        gdf_grid, obstaculos_processados, alt2d_filled, slope2d, idx_matrix, mat_index_to_gid
    )
    print(f"       → Nós: {G.number_of_nodes()} | Arestas: {G.number_of_edges()}")
    print(f"       Tempo: {time.time() - t3:.2f}s")

    # 4. Cálculo da matriz de risco
    print("\n[4] Cálculo da matriz de risco:")
    t4 = time.time()
    base_risk_matrix, _, _ = risk_assessment.create_risk_matrix(
        rows,
        cols,
        ref_x,
        ref_y,
        config.CELL_SIZE,
        threats_df=threat_characteristics_gdf,
        location_prob_df=location_prob_df,
        all_grid_points_gdf=gdf_grid,
    )
    final_risk_matrix = risk_assessment.create_worst_case_risk_matrix(
        base_risk_matrix, formation_width, config.CELL_SIZE
    )
    print(f"       Tempo total do Risco: {time.time() - t4:.2f}s")

    # 5. Pathfinding Multi-Objetivo
    print(f"\n[5] Pathfinding ({config.MODO_OTIMIZACAO}):")
    t5 = time.time()

    # Atribuir risco (estático/pior-caso de formação) aos nós do grafo
    for node_gid in G.nodes:
        if node_gid in idx_matrix:
            r, c = idx_matrix[node_gid]
            G.nodes[node_gid]["risk"] = float(final_risk_matrix[r, c])
        else:
            G.nodes[node_gid]["risk"] = 1.0

    path_gids, raw_coords, constraint_violated = multi_objective_model.encontrar_caminho_otimizado(
        G, config.PONTO_INICIAL, config.PONTO_FINAL
    )
    pathfinding_duration = time.time() - t5
    print("\n----------------------------------------------------")
    print(f"   [BENCHMARK] Tempo de cálculo do caminho: {pathfinding_duration:.2f}s")
    print("----------------------------------------------------\n")

    sucesso = path_gids is not None and raw_coords is not None
    if sucesso:
        print(f"       → Caminho encontrado: {len(path_gids)} waypoints")
    else:
        print("❌ Não foi possível encontrar caminho com os critérios atuais.")

    # 5.1 (Opcional) Gravar grafo já com risco atribuído
    if getattr(config, "SAVE_GPKL", False):
        gpickle_path = r"C:\Users\nunos\Desktop\Benchmark\argus_graph.gpickle"
        os.makedirs(os.path.dirname(gpickle_path), exist_ok=True)
        try:
            with open(gpickle_path, "wb") as f:
                pickle.dump(G, f)
            print(f"📦 Grafo ARGUS (COM risco) guardado em: {gpickle_path}")
        except Exception as e:
            print(f"⚠️  Falha ao guardar .gpickle ({e})")

    # 6. Análise Detalhada e Métricas de Percurso (com base no caminho atual)
    metricas_resultado = {}
    detailed_analysis = {}
    smoothed_coords = None

    if sucesso:
        print("\n[6] Cálculo de métricas e análise detalhada do percurso:")
        t6 = time.time()

        path_segments = list(zip(path_gids[:-1], path_gids[1:]))
        dist_total = sum(G.edges[u, v]["distance"] for u, v in path_segments)
        total_time = sum(G.edges[u, v].get("time", 0) for u, v in path_segments)
        mins, secs = divmod(int(total_time), 60)

        # risco cumulativo (log-cost) com risco já atribuído aos nós
        custo_log_total = sum(_calculate_log_cost(float(G.nodes[gid]["risk"])) for gid in path_gids[1:])
        prob_sobrevivencia = math.exp(-config.RISK_SCALING_FACTOR_K * custo_log_total)
        risco_total_percurso = 1.0 - prob_sobrevivencia

        metricas_resultado = {
            "dist_total": dist_total,
            "tempo_estimado": f"{mins}m {secs}s",
            "prob_sobrevivencia": prob_sobrevivencia,
            "risco_total_percurso": risco_total_percurso,
        }

        # composição de terreno + declives
        terrain_dist = {label: 0.0 for label in config.GRUPO_LABELS.values()}
        slopes = []
        for u, v in path_segments:
            group_num = config.GRUPO_NUMERIC[G.nodes[u]["grupo"]]
            group_label = config.GRUPO_LABELS[group_num]
            d = G.edges[u, v]["distance"]
            terrain_dist[group_label] += d

            delta_alt = G.nodes[v]["altitude"] - G.nodes[u]["altitude"]
            slopes.append(abs(delta_alt / d) if d > 0 else 0.0)

        if dist_total > 0:
            terrain_composition = {k: (v, 100.0 * v / dist_total) for k, v in terrain_dist.items()}
        else:
            terrain_composition = {k: (0.0, 0.0) for k in terrain_dist.keys()}

        # exposição ao risco por faixa
        risk_exposure_acc = {"Low (<0.3)": 0.0, "Medium (0.3-0.7)": 0.0, "High (>0.7)": 0.0}
        for u, v in path_segments:
            r_val = float(G.nodes[u]["risk"])
            d = G.edges[u, v]["distance"]
            if r_val < 0.3:
                risk_exposure_acc["Low (<0.3)"] += d
            elif r_val <= 0.7:
                risk_exposure_acc["Medium (0.3-0.7)"] += d
            else:
                risk_exposure_acc["High (>0.7)"] += d

        if dist_total > 0:
            risk_exposure = {k: (v, 100.0 * v / dist_total) for k, v in risk_exposure_acc.items()}
        else:
            risk_exposure = {k: (0.0, 0.0) for k in risk_exposure_acc.keys()}

        # métricas de risco pontual ao longo do caminho (para a UI)
        risks_along = [float(G.nodes[gid]["risk"]) for gid in path_gids]
        avg_risk_point = float(np.mean(risks_along)) if risks_along else 0.0
        max_risk_point = float(np.max(risks_along)) if risks_along else 0.0

        # CPA às ameaças (alinhar nome da coluna com a UI)
        cpa_data = []
        path_line = LineString(raw_coords)
        for _, threat in threat_characteristics_gdf.iterrows():
            if hasattr(threat, "geometry") and not threat.geometry.is_empty:
                cpa_data.append({
                    "Ameaça": threat.get("Tipo", "N/A"),
                    "Dist. Mínima (CPA)": threat.geometry.distance(path_line)
                })

        detailed_analysis = {
            "terrain_composition": terrain_composition,      # {label: (m, %)}
            "risk_exposure": risk_exposure,                  # {faixa: (m, %)}
            "max_slope": (max(slopes) * 100.0) if slopes else 0.0,
            "avg_slope": ((sum(slopes) / len(slopes)) * 100.0) if slopes else 0.0,
            "avg_risk": avg_risk_point,
            "max_risk_point": max_risk_point,
        }
        if cpa_data:
            detailed_analysis["cpa_analysis"] = pd.DataFrame(cpa_data).to_dict("records")

        # suavização para desenho (com base no caminho corrente)
        smoothed_coords = visualization.smooth_path(raw_coords, obstaculos_originais)
        print(f"       Tempo análise: {time.time() - t6:.2f}s")

    # ─────────────────────────────────────────────────────────────────────────────
    # [6-OBST] Obstáculos dinâmicos (formas simples) → no-go + patch local
    # ─────────────────────────────────────────────────────────────────────────────
    if sucesso and getattr(config, "ENABLE_DYNAMIC_PATCHING", True):
        try:
            obst_path = getattr(config, "DYNAMIC_OBSTACLES_EXCEL_PATH", "")
            obst_gdf_all = dynobs.load_dynamic_obstacles_excel(obst_path) if obst_path else gpd.GeoDataFrame()
            progress_now = float(getattr(config, "DYN_SIM_PROGRESS", 1.0))
            obst_gdf = obst_gdf_all[obst_gdf_all.get("path_progress", 1.0) <= progress_now].copy()

            if obst_gdf is not None and not obst_gdf.empty:
                cur_path_gids = list(path_gids)
                cur_coords = np.array(raw_coords, dtype=float)

                for _, ob in obst_gdf.iterrows():
                    triggers = dynobs.pick_triggering_obstacles(
                        gpd.GeoDataFrame([ob], geometry=[ob.geometry], crs=obst_gdf.crs),
                        cur_coords,
                        trigger_extra_m=getattr(config, "DYNAMIC_OBSTACLE_TRIGGER_EXTRA_M", 200.0),
                    )
                    if not triggers:
                        continue

                    obst_id = str(ob.get("ID_Obstaculo", "NA"))
                    print(f"[6-OBST] Trigger obstáculo {obst_id} — a bloquear zona no grafo...")

                    stats = dynobs.apply_no_go_geometry_to_graph(
                        G, ob.geometry, remove_nodes_inside=getattr(config, "REMOVE_NODES_INSIDE", True)
                    )
                    print(f"         → removidas {stats['edges_removed']} arestas, {stats['nodes_removed']} nós.")

                    spec_ob = dynobs.obstacle_spec_from_row(
                        ob,
                        formation_width_m=getattr(config, "FORMATION_WIDTH_METERS", 0),
                        guard_m=getattr(config, "PATCH_GUARD_METERS", 75.0),
                    )
                    ps = local_patch.PatchSpec(
                        cx=spec_ob.cx, cy=spec_ob.cy,
                        alcance_m=0.0,
                        guard_m=getattr(config, "PATCH_GUARD_METERS", 75.0),
                        lateral_buffer_m=float(getattr(config, "PATCH_LATERAL_BUFFER_METERS", 200.0)),
                        formation_half=max(0.0, getattr(config, "FORMATION_WIDTH_METERS", 0) * 0.5),
                        r_influence=spec_ob.influence_radius,
                        r_corridor=float(getattr(config, "PATCH_LATERAL_BUFFER_METERS", 200.0))
                    )

                    entry_idx, exit_idx = local_patch.find_patch_window(cur_coords, ps)
                    if entry_idx >= exit_idx:
                        print(f"[6-OBST] {obst_id}: janela vazia — a ignorar.")
                        continue

                    Gp = local_patch.build_local_subgraph(G, cur_coords, entry_idx, exit_idx, ps, expand_factor=1.0)
                    entry_node = cur_path_gids[entry_idx]; exit_node = cur_path_gids[exit_idx]
                    if (entry_node not in Gp) or (exit_node not in Gp):
                        Gp = local_patch.build_local_subgraph(G, cur_coords, entry_idx, exit_idx, ps, expand_factor=2.0)
                        if (entry_node not in Gp) or (exit_node not in Gp):
                            print(f"[6-OBST] {obst_id}: subgrafo não contém entrada/saída — a ignorar.")
                            continue

                    seg_time = local_patch.estimate_segment_time(G, cur_path_gids, entry_idx, exit_idx)
                    trunc = float(getattr(config, "TRUNCATION_DELTA", 0.20))
                    suggested_budget_s = seg_time * (1.0 + trunc)

                    res_pl = planner_manager.run_local_patch_planners(
                        Gp, entry_node, exit_node, budget_override_s=suggested_budget_s
                    )
                    best_name, best = local_patch.choose_best_patch_candidate(res_pl, prefer=None)
                    if not best:
                        print(f"[6-OBST] {obst_id}: sem solução viável no orçamento.")
                        continue

                    new_path = local_patch.merge_core_with_patch(cur_path_gids, best["path"], entry_idx, exit_idx)
                    new_coords = dyn.path_coords_from_gids(G, new_path)
                    if new_coords is None:
                        print(f"[6-OBST] {obst_id}: merge inválido — a ignorar.")
                        continue

                    cur_path_gids = new_path
                    cur_coords = new_coords
                    print(f"[6-OBST] {obst_id}: patch aplicado com {best_name} (risk_log={best.get('risk_log',0):.3f}, time_s={best.get('time_s',0):.1f})")

                # FIX: consolidar caminho após obstáculos dinâmicos
                path_gids = cur_path_gids
                raw_coords = cur_coords

        except Exception as e_ob:
            print(f"⚠️ Erro em obstáculos dinâmicos: {e_ob}")
            if getattr(config, "DEBUG", False):
                traceback.print_exc()

    # ─────────────────────────────────────────────────────────────────────────────
    # [6-DYN] Patches dinâmicos em sequência (todas as ameaças que disparem)
    # ─────────────────────────────────────────────────────────────────────────────
    dynamic_info = {
        "applied": False,
        "reason": "",
        "metrics_pre": None,
        "metrics_post": None,
        "coords_post": None,
        "fig_cmp": None,
        "threat_id": None,
        "threat_ids": [],
        "patch_summaries": [],
    }

    def _min_dist_to_path(coords_np: np.ndarray, x: float, y: float) -> float:
        """Distância mínima (Euclidiana) de um ponto ao conjunto de pontos do caminho."""
        if coords_np is None or len(coords_np) == 0:
            return float("inf")
        dx = coords_np[:, 0] - float(x)
        dy = coords_np[:, 1] - float(y)
        return float(np.hypot(dx, dy).min())

    if sucesso and getattr(config, "ENABLE_DYNAMIC_PATCHING", True):
        try:
            dyn_path = getattr(config, "DYNAMIC_THREATS_EXCEL_PATH", "")
            dyn_gdf_all = dyn.load_dynamic_threats_excel(dyn_path) if dyn_path else gpd.GeoDataFrame()
            progress_now = float(getattr(config, "DYN_SIM_PROGRESS", 1.0))
            dyn_gdf = dyn_gdf_all[dyn_gdf_all.get("path_progress", 1.0) <= progress_now].copy()

            if dyn_gdf is None or dyn_gdf.empty:
                dynamic_info["reason"] = "Sem ameaças dinâmicas elegíveis no progresso atual."
            else:
                dyn_gdf = dyn_gdf.sort_values(by="path_progress")
                cur_path_gids = list(path_gids)
                cur_coords = np.array(raw_coords, dtype=float)
                applied_rows = []

                for _, thr in dyn_gdf.iterrows():
                    thr_id = str(thr.get("ID_Ameaca", "NA"))
                    cx, cy = float(thr["UTM_X"]), float(thr["UTM_Y"])
                    alcance = float(thr["Alcance_m"])
                    extra = float(getattr(config, "DYNAMIC_DEFAULT_TRIGGER_M", 150.0))

                    dmin = _min_dist_to_path(cur_coords, cx, cy)
                    if dmin > (alcance + extra):
                        continue

                    dyn.apply_dynamic_threats_to_graph(G, dyn.make_dynamic_threats_gdf([thr]))

                    win = local_patch.prepare_patch_window(
                        G, cur_path_gids, cur_coords, thr,
                        formation_width_m=getattr(config, "FORMATION_WIDTH_METERS", 0),
                        guard_m=getattr(config, "PATCH_GUARD_METERS", 75.0),
                        lateral_buffer_m=float(getattr(config, "PATCH_LATERAL_BUFFER_METERS", 200.0)),
                    )
                    if win is None:
                        print(f"[6-DYN] Ameaça {thr_id}: falha ao criar janela (entry/exit fora do subgrafo).")
                        continue

                    print(
                        f"[6-DYN] Janela de patch (ameaça {thr_id}): "
                        f"[{win.entry_idx}→{win.exit_idx}]  "
                        f"Tempo original do segmento = {local_patch.estimate_segment_time(G, cur_path_gids, win.entry_idx, win.exit_idx):.1f}s  |  "
                        f"Budget local = {win.suggested_budget_s:.1f}s"
                    )

                    t_planners0 = time.time()
                    results = planner_manager.run_local_patch_planners(
                        win.G_patch, win.entry_node, win.exit_node,
                        budget_override_s=win.suggested_budget_s
                    )
                    t_planners = time.time() - t_planners0

                    print("[6-DYN][INFO] Resultados por algoritmo:")
                    if results:
                        for name, r in results.items():
                            if r.get("ok"):
                                execs = r.get("exec_s", None)
                                note = r.get("note", "")
                                if execs is not None:
                                    print(f"   - {name}: OK | time_s={r.get('time_s', 0):.1f}s  | risk_log={r.get('risk_log', 0):.3f}  | exec={execs:.3f}s  | {note}")
                                else:
                                    print(f"   - {name}: OK | time_s={r.get('time_s', 0):.1f}s  | risk_log={r.get('risk_log', 0):.3f}  | {note}")
                            else:
                                print(f"   - {name}: FAIL")
                    else:
                        print("   (sem resultados)")
                    print(f"[6-DYN][INFO] Tempo total a correr planners na janela: {t_planners:.3f}s")

                    best_name, best = local_patch.choose_best_patch_candidate(results, prefer=None)
                    if not best:
                        print(f"[6-DYN] Ameaça {thr_id}: nenhuma solução viável no orçamento.")
                        continue

                    print(f"[6-DYN] Escolhido: {best_name}  (risk_log={best.get('risk_log', 0):.3f}, time_s={best.get('time_s', 0):.1f}s)")

                    new_path = local_patch.merge_core_with_patch(cur_path_gids, best["path"], win.entry_idx, win.exit_idx)
                    new_coords = dyn.path_coords_from_gids(G, new_path)
                    if new_coords is None:
                        print(f"[6-DYN] Ameaça {thr_id}: merge produziu caminho inválido. Ignorado.")
                        continue

                    cur_path_gids = new_path
                    cur_coords = new_coords
                    applied_rows.append(thr)
                    dynamic_info["patch_summaries"].append({
                        "threat_id": thr_id, "algo": best_name,
                        "risk_log": float(best.get("risk_log", 0.0)), "time_s": float(best.get("time_s", 0.0)),
                    })
                    dynamic_info["threat_ids"].append(thr_id)
                    if dynamic_info["threat_id"] is None:
                        dynamic_info["threat_id"] = thr_id

                if applied_rows:
                    dynamic_threats_gdf = dyn.make_dynamic_threats_gdf(applied_rows)
                    risk_matrix_post = dyn.apply_dynamic_threats_to_risk_matrix(
                        final_risk_matrix, dynamic_threats_gdf, rows, cols, ref_x, ref_y, config.CELL_SIZE
                    )
                    metrics_pre_dyn = _compute_metrics_for_path_with_matrix(G, path_gids, idx_matrix, risk_matrix_post)
                    metrics_post_dyn = _compute_metrics_for_path_with_matrix(G, cur_path_gids, idx_matrix, risk_matrix_post)

                    print("[6-DYN][RESUMO] PRE vs PÓS (avaliados com as mesmas ameaças dinâmicas):")
                    print(f"   PRE  → time_s={metrics_pre_dyn['time_s']:.1f}s  risk_log={metrics_pre_dyn['risk_log']:.3f}")
                    print(f"   PÓS  → time_s={metrics_post_dyn['time_s']:.1f}s  risk_log={metrics_post_dyn['risk_log']:.3f}")

                    dynamic_info["metrics_pre"] = metrics_pre_dyn
                    dynamic_info["metrics_post"] = metrics_post_dyn

                    try:
                        extent_info_cmp = (ref_x, ref_x + cols * config.CELL_SIZE, ref_y - rows * config.CELL_SIZE, ref_y)
                        common_pre = {
                            "obstaculos_gdf": obstaculos_originais, "raw_path_coords": raw_coords,
                            "smoothed_path_coords": smoothed_coords, "threats_gdf": threat_characteristics_gdf,
                            "formation_width": formation_width,
                        }
                        fig_cmp = visualization.plot_2d_path_comparison_map(
                            risk_matrix_post, extent_info_cmp, common_pre, cur_coords, dynamic_threats_gdf
                        )
                    except Exception as _e:
                        print(f"⚠️ Aviso: plot_2d_path_comparison_map falhou: {_e}")
                        if getattr(config, "DEBUG", False): traceback.print_exc()
                        fig_cmp = None

                    dynamic_info.update({
                        "applied": True, "coords_post": cur_coords, "fig_cmp": fig_cmp,
                        "reason": f"{len(applied_rows)} patch(es) aplicado(s).",
                    })

                    # FIX: consolidar caminho FINAL após ameaças dinâmicas
                    path_gids = cur_path_gids
                    raw_coords = cur_coords

                else:
                    dynamic_info["reason"] = "Nenhuma ameaça disparou trigger para o caminho atual."
        except Exception as e_dyn:
            dynamic_info["reason"] = f"Erro no patch dinâmico: {e_dyn}"
            if getattr(config, "DEBUG", False):
                traceback.print_exc()

    # ─────────────────────────────────────────────────────────────────────────────
    # [6-FINAL-WPTS] Gerar waypoints (Lat/Lon/Alt) para a ROTA FINAL (após dinâmica)
    # ─────────────────────────────────────────────────────────────────────────────
    def _extract_xy_alt(G, gid, gdf_grid):
        nd = G.nodes[gid]

        # Altitude: do grafo, senão da grelha
        try:
            alt = float(nd.get('altitude', gdf_grid.loc[gid, "Altitude"]))
        except Exception:
            alt = float(gdf_grid.loc[gid, "Altitude"])

        # XY: 1) 'pos' nos atributos do grafo, 2) 'geometry' nos atributos do grafo,
        #     3) geometry da gdf_grid, 4) colunas POINT_X/POINT_Y
        x = y = None
        if 'pos' in nd and nd['pos'] is not None:
            x, y = nd['pos']
        else:
            geom = nd.get('geometry', None)
            if geom is not None:
                x, y = geom.x, geom.y
            else:
                row = gdf_grid.loc[gid]
                row_geom = getattr(row, 'geometry', None)
                if row_geom is not None:
                    x, y = row_geom.x, row_geom.y
                else:
                    # último recurso: colunas POINT_X/POINT_Y
                    x = float(row["POINT_X"])
                    y = float(row["POINT_Y"])

        if x is None or y is None:
            raise ValueError(f"XY em falta para o nó {gid}")

        return float(x), float(y), alt

    waypoints_for_export = []
    if sucesso:
        try:
            if hasattr(config, 'UTM_ZONE_NUMBER') and hasattr(config, 'UTM_ZONE_LETTER'):
                zone_num = int(config.UTM_ZONE_NUMBER)
                zone_letter = str(config.UTM_ZONE_LETTER).upper()
                for gid in path_gids:
                    utm_x, utm_y, altitude = _extract_xy_alt(G, gid, gdf_grid)
                    lat, lon = utm.to_latlon(utm_x, utm_y, zone_num, zone_letter)
                    waypoints_for_export.append({
                        "latitude": lat,
                        "longitude": lon,
                        "altitude": float(altitude)
                    })
                print("       → Waypoints (FINAIS) convertidos para Lat/Lon com sucesso.")
            else:
                print("⚠️  UTM_ZONE_* não definidos — exportação de waypoints desativada.")
        except Exception as e_utm:
            print(f"⚠️  Erro na conversão UTM→Lat/Lon (export final): {e_utm}")


    # 7. Visualizações estáticas
    print("\n[7] Geração de todas as visualizações estáticas:")
    figuras = {}
    try:
        common_2d_args = {
            "obstaculos_gdf": obstaculos_originais, "raw_path_coords": raw_coords,
            "smoothed_path_coords": smoothed_coords, "threats_gdf": threat_characteristics_gdf,
            "formation_width": formation_width,
        }
        extent_info = (ref_x, ref_x + cols * config.CELL_SIZE, ref_y - rows * config.CELL_SIZE, ref_y)

        figuras["fig_2d_risk"] = visualization.plot_2d_risk_map(final_risk_matrix, extent_info, common_2d_args)
        figuras["fig_2d_cos"]  = visualization.plot_2d_cos_map(gdf_grid, common_2d_args, extent_info)

        if sucesso:
            figuras["fig_profile"] = visualization.plot_altitude_profile(
                raw_coords, gdf_grid.loc[path_gids, "Altitude"].values
            )
            res3d = config.RESOLUTION_3D
            gx, gy = np.meshgrid(np.linspace(extent_info[0], extent_info[1], res3d), np.linspace(extent_info[2], extent_info[3], res3d))
            valid_mask_2d = ~np.isnan(alt2d_filled)
            iy, ix = np.where(valid_mask_2d)
            if ix.size > 0:
                src_points = np.column_stack((ref_x + ix * config.CELL_SIZE, ref_y - iy * config.CELL_SIZE))
                src_values = alt2d_filled[valid_mask_2d]
                gz = griddata(src_points, src_values, (gx, gy), method="cubic", fill_value=float(np.nanmin(src_values)))
                gz_data = {"gx": gx, "gy": gy, "gz_ex": gz * config.EXAGGERATION_3D}
                common_3d = {
                    "src_points": src_points, "src_values": src_values,
                    "valid_mask": valid_mask_2d.ravel(), "threats_gdf": threat_characteristics_gdf,
                    "smoothed_path_coords_3d": smoothed_coords,
                }
                figuras["fig_3d_risk"] = visualization.plot_3d_risk_model(final_risk_matrix, gz_data, common_3d)
                figuras["fig_3d_cos"]  = visualization.plot_3d_cos_model(gdf_grid, gz_data, common_3d)
            else:
                print("⚠️  [viz] Malha 3D ignorada: sem células válidas na altitude.")
    except Exception as e:
        print(f"⚠️ Erro nas visualizações estáticas: {e}")
        if config.DEBUG:
            traceback.print_exc()

    # 8. Visualização interativa
    if config.ENABLE_INTERACTIVE_VIZ:
        print("\n[8] A secção de visualização interativa foi ignorada no modo UI.")

    # --- BLOCO FINAL DE SUMÁRIO DE PERFORMANCE ---
    elapsed = time.time() - t0
    mem_info = process.memory_info()
    memory_mb = mem_info.rss / (1024 ** 2)

    print("\n" + "="*50)
    print("=== SUMÁRIO DE PERFORMANCE DO PROCESSO COMPLETO ===")
    print(f"Memória consumida no total: {memory_mb:.2f} MB")
    print(f"Tempo de execução total: {elapsed:.2f} segundos")
    print("="*50)
    # --- FIM DO BLOCO ---

    return {
        "sucesso": sucesso,
        "metricas": metricas_resultado,
        "figuras": figuras,
        "detailed_analysis": detailed_analysis,
        "constraint_violated": constraint_violated,
        "dynamic_patch": dynamic_info,
        "waypoints_for_export": waypoints_for_export,  # FINAL
    }


if __name__ == "__main__":
    try:
        print("A iniciar o processo principal do ARGUS...")
        resultados = main_calculo_rota_e_risco(formation_width=config.FORMATION_WIDTH_METERS)
        if resultados and resultados.get("sucesso"):
            for fig in resultados["figuras"].values():
                if fig is not None:
                    plt.figure(fig.number)
            plt.show()
    except Exception as e:
        print(f"❌ Erro fatal na execução do ARGUS: {e}")
        traceback.print_exc()