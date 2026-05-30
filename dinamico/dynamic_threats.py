# C:\Users\nunos\Desktop\ARGUS\dinamico\dynamic_threats.py
# -----------------------------------------------------------------------------
# Dinamic Threats (KISS)
# - Criação/normalização de ameaças dinâmicas (GeoDataFrame)
# - Trigger vs caminho CORE (distância ponto-linha ≤ alcance + margem)
# - Injeção local de risco no grafo G (sem recomputar pipeline)
# - Utilitários leves para integração com patching/planners incrementais
#
# NOTAS:
# - Não altera o CORE; apenas acrescenta sobre o risco existente dos nós.
# - Combinação de risco: r_new = 1 - (1 - r_old) * (1 - Pd * Impacto)
# - Pd radial (plateau + decaimento suave) em torno da ameaça (UTM)
# - UTM (metros): distâncias euclidianas diretas, sem projecções
# -----------------------------------------------------------------------------

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple, List
import os
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, LineString

# --- Config opcional ---
try:
    import config
except Exception:
    # Defaults seguros caso config não esteja disponível (para testes unitários)
    class _C:
        SRID = "EPSG:32629"
        ENABLE_DYNAMIC_PATCHING = True
        DYNAMIC_DEFAULT_TRIGGER_M = 150.0
        EPS_RISK_FOR_LOG = 1e-9
    config = _C()


# =============================================================================
# 1) Criação / Normalização de ameaças dinâmicas
# =============================================================================

REQUIRED_THREAT_COLS = [
    "ID_Ameaca",     # str
    "Tipo",          # 'radar' | 'unidade' | ...
    "UTM_X",         # float (m)
    "UTM_Y",         # float (m)
    "Alcance_m",     # float (m)
    "Impacto",       # float ∈ [0,1]
]


def make_dynamic_threats_gdf(records: Iterable[dict]) -> gpd.GeoDataFrame:
    """
    Constrói um GeoDataFrame de ameaças dinâmicas a partir de dicionários ou
    de um DataFrame, garantindo colunas e CRS.

    Campos obrigatórios por ameaça:
      - ID_Ameaca (str)
      - Tipo (str)            ex.: 'radar', 'unidade'
      - UTM_X, UTM_Y (float)  coordenadas UTM em metros
      - Alcance_m (float)     raio efetivo (m)
      - Impacto (float)       ∈ [0,1]

    Retorna:
      GeoDataFrame com geometry=Point(UTM_X,UTM_Y), crs=config.SRID
    """
    if isinstance(records, pd.DataFrame):
        df = records.copy()
    else:
        df = pd.DataFrame(list(records))

    # Verificação mínima de colunas
    missing = [c for c in REQUIRED_THREAT_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Ameaças dinâmicas a faltar colunas obrigatórias: {missing}")

    # Casts básicos
    df["ID_Ameaca"] = df["ID_Ameaca"].astype(str)
    df["Tipo"] = df["Tipo"].astype(str)
    for c in ["UTM_X", "UTM_Y", "Alcance_m", "Impacto"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Sanitização
    df["Impacto"] = df["Impacto"].clip(lower=0.0, upper=1.0)
    df["Alcance_m"] = df["Alcance_m"].fillna(0.0).clip(lower=0.0)

    # Geometria
    geometry = [Point(xy) for xy in zip(df["UTM_X"], df["UTM_Y"])]
    gdf = gpd.GeoDataFrame(df, geometry=geometry, crs=getattr(config, "SRID", "EPSG:32629"))
    return gdf


# =============================================================================
# 2) Trigger simples vs caminho CORE (Polyline)
# =============================================================================

@dataclass
class ThreatTrigger:
    """Resultado do teste de trigger vs caminho CORE."""
    row: pd.Series
    min_dist_m: float
    closest_seg_idx: int  # índice do segmento do CORE mais próximo (entre coords[i] -> coords[i+1])


def _min_dist_point_to_polyline(pt: Tuple[float, float], coords: np.ndarray) -> Tuple[float, int]:
    """
    Distância mínima entre um ponto (x,y) e uma polilinha discretizada `coords`
    (Nx2). Retorna (distância_em_metros, idx_segmento_mais_proximo).

    Implementação O(N), robusta e sem dependências pesadas.
    """
    x0, y0 = pt
    best_d2 = float("inf")
    best_i = 0

    for i in range(len(coords) - 1):
        x1, y1 = coords[i]
        x2, y2 = coords[i + 1]

        vx, vy = x2 - x1, y2 - y1
        wx, wy = x0 - x1, y0 - y1
        denom = vx * vx + vy * vy
        if denom <= 1e-12:
            # segmento degenerado
            t = 0.0
        else:
            t = (wx * vx + wy * vy) / denom
            t = max(0.0, min(1.0, t))

        px = x1 + t * vx
        py = y1 + t * vy
        dx, dy = x0 - px, y0 - py
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_i = i

    return math.sqrt(best_d2), best_i


def pick_first_triggering_threat(
    threats_gdf: gpd.GeoDataFrame,
    core_coords: np.ndarray,
    trigger_extra_m: Optional[float] = None,
    prefer_types: Optional[List[str]] = None,
) -> Optional[ThreatTrigger]:
    """
    Seleciona a primeira ameaça que dispara trigger vs caminho CORE, segundo:
      dist_min(core, ameaça) ≤ Alcance_m + trigger_extra_m

    Estratégia:
      1) Ordena por preferência de tipo (ex.: ['radar', 'unidade']) se fornecido.
      2) Primeiro match que cumprir o trigger é retornado.
         (KISS; se precisares da “mais perigosa”, podemos trocar por arg sort)

    Retorna ThreatTrigger ou None.
    """
    if threats_gdf is None or threats_gdf.empty or core_coords is None or len(core_coords) < 2:
        return None

    extra = float(trigger_extra_m if trigger_extra_m is not None
                  else getattr(config, "DYNAMIC_DEFAULT_TRIGGER_M", 150.0))

    # Reordena por preferência de tipo (opcional)
    gdf = threats_gdf.copy()
    if prefer_types:
        order_map = {t.lower(): i for i, t in enumerate(prefer_types)}
        gdf["_order"] = gdf["Tipo"].astype(str).str.lower().map(order_map).fillna(len(order_map) + 1)
        gdf = gdf.sort_values(by=["_order"]).drop(columns=["_order"])
    # Caso contrário, mantém a ordem original

    for _, row in gdf.iterrows():
        x, y = float(row["UTM_X"]), float(row["UTM_Y"])
        alcance = float(row["Alcance_m"])
        d, seg_idx = _min_dist_point_to_polyline((x, y), core_coords)
        if d <= (alcance + extra):
            return ThreatTrigger(row=row, min_dist_m=d, closest_seg_idx=seg_idx)

    return None


# =============================================================================
# 3) Injeção de risco no grafo (local / aditivo sobre risco existente)
# =============================================================================

def _pd_radial(distance_m: np.ndarray | float, range_m: float, plateau_frac: float = 0.25, power: float = 2.0) -> np.ndarray | float:
    """
    Pd radial com plateau interno e decaimento suave:
      - Pd = 1.0   se d ≤ frac*range
      - Pd = (1 - t^2)^power  se frac*range < d < range
      - Pd = 0.0   se d ≥ range
    É uma versão leve do que já utilizas na risk_assessment (coerente com o teu modelo).
    """
    if range_m <= 1e-6:
        return np.zeros_like(distance_m)

    d = np.asarray(distance_m, dtype=float)
    pd = np.zeros_like(d)

    inner = plateau_frac * range_m
    plateau_mask = d <= inner
    pd[plateau_mask] = 1.0

    decay_mask = (d > inner) & (d < range_m)
    if np.any(decay_mask):
        t = (d[decay_mask] - inner) / (range_m - inner + 1e-12)
        base = 1.0 - t * t
        pd[decay_mask] = np.power(np.maximum(0.0, base), power)

    # d ≥ range → 0
    return pd


def _combine_risks(old_risk: float, pd_value: float, impacto: float, eps: float) -> float:
    """
    Combinação coerente com o modelo (prob. de deteção * impacto):
    r_new = 1 - (1 - r_old) * (1 - Pd * Impacto)
    seguido de clamp a [0, 1 - eps]
    """
    add = pd_value * impacto
    new_survival = (1.0 - float(old_risk)) * (1.0 - float(add))
    new_risk = 1.0 - new_survival
    return float(min(1.0 - eps, max(0.0, new_risk)))


def apply_dynamic_threats_to_graph(
    G,
    threats_dynamic_gdf: gpd.GeoDataFrame,
    nodes_subset: Optional[Iterable[int]] = None,
    plateau_frac: float = 0.25,
    decay_power: float = 2.0,
    verbose: bool = True,
) -> int:
    """
    Aplica uma ou mais ameaças dinâmicas diretamente ao risco dos nós do grafo G.

    Para cada ameaça dinâmica:
      - calcula distância de cada nó (ou nó no subset) ao centro (UTM_X,UTM_Y)
      - Pd = _pd_radial(dist, alcance, plateau_frac, decay_power)
      - r_new = 1 - (1 - r_old) * (1 - Pd * Impacto)   (com clamp)

    Args:
      G: networkx.Graph com nós contendo atributo 'pos' e 'risk'
      threats_dynamic_gdf: GeoDataFrame com as ameaças dinâmicas
      nodes_subset: iterável de nós para limitar a atualização (KISS: None = todos)
      plateau_frac: fração do alcance com Pd=1
      decay_power: expoente do decaimento
      verbose: prints informativos

    Returns:
      int: número de nós efetivamente atualizados
    """
    if G is None or G.number_of_nodes() == 0:
        return 0
    if threats_dynamic_gdf is None or threats_dynamic_gdf.empty:
        return 0

    eps = float(getattr(config, "EPS_RISK_FOR_LOG", 1e-9))
    updated = 0

    # Prepara lista de nós a atualizar
    if nodes_subset is None:
        nodes = list(G.nodes())
    else:
        nodes = list(nodes_subset)

    # Pré-carrega coordenadas (para eficiência)
    if not nodes:
        return 0

    pos_arr = np.array([G.nodes[n]["pos"] for n in nodes], dtype=float)
    detection_survival = np.ones(len(nodes), dtype=float)
    impact_survival = np.ones(len(nodes), dtype=float)

    for _, thr in threats_dynamic_gdf.iterrows():
        cx, cy = float(thr["UTM_X"]), float(thr["UTM_Y"])
        alcance = float(thr["Alcance_m"])
        impacto = float(thr["Impacto"])

        # Distâncias euclidianas a partir do centro da ameaça
        dx = pos_arr[:, 0] - cx
        dy = pos_arr[:, 1] - cy
        d = np.hypot(dx, dy)

        # Pd radial e máscara de área útil (d < alcance)
        pd_vals = _pd_radial(d, alcance, plateau_frac=plateau_frac, power=decay_power)
        detection_survival *= (1.0 - pd_vals)
        engagement_mask = d <= alcance
        impact_survival *= (1.0 - impacto * engagement_mask.astype(float))

        # Aplica combinação nó a nó (somente onde há Pd>0)
    # Dynamic networked risk: Pdet_any multiplied by local aggregated impact.
    dynamic_pd = 1.0 - detection_survival
    dynamic_impact = 1.0 - impact_survival
    dynamic_add = np.clip(dynamic_pd * dynamic_impact, 0.0, 1.0 - eps)

    active_mask = dynamic_add > 0.0
    for idx_local, node in enumerate(nodes):
        if not active_mask[idx_local]:
            continue
        old_risk = float(G.nodes[node].get("risk", 0.0))
        new_survival = (1.0 - old_risk) * (1.0 - dynamic_add[idx_local])
        new_risk = float(min(1.0 - eps, max(0.0, 1.0 - new_survival)))
        if new_risk != old_risk:
            G.nodes[node]["risk"] = new_risk
            updated += 1

    if verbose:
        print(f"[dinamico] Nós atualizados com ameaças dinâmicas: {updated}")
    return updated


# =============================================================================
# 4) Utilitários leves
# =============================================================================

def path_coords_from_gids(G, path_gids: Iterable[int]) -> Optional[np.ndarray]:
    """
    Constrói array Nx2 de coordenadas do caminho a partir dos GIDs.
    Retorna None se o caminho estiver vazio/inválido.
    """
    if G is None or not path_gids:
        return None
    try:
        return np.array([G.nodes[n]["pos"] for n in path_gids], dtype=float)
    except Exception:
        return None


def build_dynamic_threat_record(
    threat_id: str,
    x: float,
    y: float,
    alcance_m: float,
    impacto: float,
    tipo: str = "unidade",
) -> dict:
    """
    Helper para criar um dicionário válido de ameaça dinâmica.
    """
    return {
        "ID_Ameaca": str(threat_id),
        "Tipo": str(tipo),
        "UTM_X": float(x),
        "UTM_Y": float(y),
        "Alcance_m": float(alcance_m),
        "Impacto": float(np.clip(impacto, 0.0, 1.0)),
    }

# --- acrescentar ao dynamic_threats.py ---

def load_dynamic_threats_excel(path: str) -> gpd.GeoDataFrame:
    """Lê o Excel de ameaças dinâmicas e devolve GeoDataFrame normalizado."""
    srid = getattr(config, "SRID", "EPSG:32629")
    empty = gpd.GeoDataFrame(columns=REQUIRED_THREAT_COLS + ["path_progress"], geometry=[], crs=srid)

    if not path or not isinstance(path, str):
        return empty
    if not os.path.exists(path):
        return empty

    try:
        df = pd.read_excel(path)
    except Exception:
        return empty

    if "path_progress" not in df.columns:
        df["path_progress"] = 1.0
    df["path_progress"] = pd.to_numeric(df["path_progress"], errors="coerce").fillna(1.0).clip(0.0, 1.0)

    try:
        return make_dynamic_threats_gdf(df)
    except Exception:
        return empty


def apply_dynamic_threats_to_risk_matrix(
    risk_matrix: np.ndarray,
    threats_gdf: gpd.GeoDataFrame,
    rows: int, cols: int, ref_x: float, ref_y: float, cell_size: float,
    plateau_frac: float = 0.25, decay_power: float = 2.0
) -> np.ndarray:
    """
    Atualiza a matriz de risco base com as ameaças dinâmicas (mesmo modelo do grafo):
      r_new = 1 - (1 - r_old) * (1 - Pd * Impacto)
    """
    if threats_gdf is None or threats_gdf.empty:
        return risk_matrix

    eps = float(getattr(config, "EPS_RISK_FOR_LOG", 1e-9))
    # centros das células
    xs = ref_x + np.arange(cols) * cell_size
    ys = ref_y - np.arange(rows) * cell_size
    X, Y = np.meshgrid(xs, ys)

    detection_survival = np.ones((rows, cols), dtype=float)
    impact_survival = np.ones((rows, cols), dtype=float)
    for _, thr in threats_gdf.iterrows():
        cx, cy = float(thr["UTM_X"]), float(thr["UTM_Y"])
        alcance = float(thr["Alcance_m"])
        impacto = float(thr["Impacto"])
        d = np.hypot(X - cx, Y - cy)
        pd_vals = _pd_radial(d, alcance, plateau_frac=plateau_frac, power=decay_power)
        detection_survival *= (1.0 - pd_vals)
        engagement_mask = d <= alcance
        impact_survival *= (1.0 - impacto * engagement_mask.astype(float))

    dynamic_add = np.clip((1.0 - detection_survival) * (1.0 - impact_survival), 0.0, 1.0 - eps)
    out = 1.0 - (1.0 - risk_matrix) * (1.0 - dynamic_add)
    out = np.clip(out, 0.0, 1.0 - eps)
    return out

# =============================================================================
# 5) Fluxo típico (exemplo de uso)
# =============================================================================
#   from dinamico.dynamic_threats import (
#       make_dynamic_threats_gdf, pick_first_triggering_threat,
#       apply_dynamic_threats_to_graph, build_dynamic_threat_record
#   )
#
#   # 1) criar ameaça dinâmica (em runtime)
#   rec = build_dynamic_threat_record("DYN01", 560500.0, 4361500.0, 800.0, 0.6, "radar")
#   dyn_gdf = make_dynamic_threats_gdf([rec])
#
#   # 2) trigger vs caminho CORE
#   trigger = pick_first_triggering_threat(dyn_gdf, core_coords, trigger_extra_m=150.0, prefer_types=["radar","unidade"])
#   if trigger is not None:
#       # 3) injeta risco no grafo (global ou por janela/subset de nós)
#       apply_dynamic_threats_to_graph(G, dyn_gdf)
#       # 4) depois disto, podes chamar o teu patch planner incremental (D* Lite / LTA*)
#       #    para recalcular apenas um segmento do percurso.
#
# =============================================================================
