# C:\Users\nunos\Desktop\ARGUS\dinamico\dynamic_obstacles.py
from __future__ import annotations
import os, math
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple, List, Any

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, box
from shapely.affinity import scale, rotate, translate
from shapely.geometry import LineString, Polygon

try:
    import config
except Exception:
    class _C:
        SRID = "EPSG:32629"
        DYNAMIC_OBSTACLE_TRIGGER_EXTRA_M = 200.0
        REMOVE_NODES_INSIDE = True
    config = _C()

REQUIRED_COLS = [
    "ID_Obstaculo", "Shape", "UTM_X", "UTM_Y",
    "radius", "width", "height", "semi_axis_a", "semi_axis_b", "angle",
    "path_progress"
]

SUPPORTED = {"CIRCLE_UNIFORM", "RECTANGLE_UNIFORM", "ELLIPSE_UNIFORM"}

# ─────────────────────────────────────────────────────────────────────────────
# 1) Leitura e construção de geometrias simples
# ─────────────────────────────────────────────────────────────────────────────

def _geom_circle(cx: float, cy: float, radius: float) -> Polygon:
    r = max(0.0, float(radius))
    return Point(cx, cy).buffer(r, resolution=32)

def _geom_rectangle(cx: float, cy: float, width: float, height: float, angle_deg: float) -> Polygon:
    w = max(0.0, float(width)); h = max(0.0, float(height))
    rect = box(-w/2.0, -h/2.0, w/2.0, h/2.0)
    rect = rotate(rect, angle=float(angle_deg), origin='center')
    return translate(rect, xoff=float(cx), yoff=float(cy))

def _geom_ellipse(cx: float, cy: float, a: float, b: float, angle_deg: float) -> Polygon:
    a = max(0.0, float(a)); b = max(0.0, float(b))
    # parte de um círculo unidade e escala
    el = scale(Point(0, 0).buffer(1.0, resolution=64), xfact=a, yfact=b)
    el = rotate(el, angle=float(angle_deg), origin='center')
    return translate(el, xoff=float(cx), yoff=float(cy))

def _build_geom_from_row(r: pd.Series) -> Polygon:
    shape = str(r.get("Shape", "")).upper()
    cx = float(r.get("UTM_X", 0.0)); cy = float(r.get("UTM_Y", 0.0))
    if shape == "CIRCLE_UNIFORM":
        return _geom_circle(cx, cy, r.get("radius", 0.0))
    elif shape == "RECTANGLE_UNIFORM":
        return _geom_rectangle(cx, cy, r.get("width", 0.0), r.get("height", 0.0), r.get("angle", 0.0))
    elif shape == "ELLIPSE_UNIFORM":
        return _geom_ellipse(cx, cy, r.get("semi_axis_a", 0.0), r.get("semi_axis_b", 0.0), r.get("angle", 0.0))
    else:
        # fallback seguro: ponto “quase nulo” (não proíbe nada)
        return Point(cx, cy).buffer(0.0)

def load_dynamic_obstacles_excel(path: str) -> gpd.GeoDataFrame:
    """Lê o Excel e devolve um GeoDataFrame com colunas normalizadas + geometry."""
    srid = getattr(config, "SRID", "EPSG:32629")
    if not path or not isinstance(path, str) or not os.path.exists(path):
        return gpd.GeoDataFrame(columns=REQUIRED_COLS, geometry=[], crs=srid)

    df = pd.read_excel(path).copy()

    # normalização mínima
    for c in REQUIRED_COLS:
        if c not in df.columns:
            df[c] = np.nan

    df["ID_Obstaculo"] = df["ID_Obstaculo"].astype(str)
    df["Shape"] = df["Shape"].astype(str).str.upper()
    for c in ["UTM_X","UTM_Y","radius","width","height","semi_axis_a","semi_axis_b","angle","path_progress"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["angle"] = df["angle"].fillna(0.0)
    df["path_progress"] = df["path_progress"].fillna(1.0).clip(0.0, 1.0)

    # filtra só shapes suportadas
    df = df[df["Shape"].isin(SUPPORTED)].copy()
    if df.empty:
        return gpd.GeoDataFrame(columns=REQUIRED_COLS, geometry=[], crs=srid)

    geoms = []
    for _, r in df.iterrows():
        geoms.append(_build_geom_from_row(r))

    gdf = gpd.GeoDataFrame(df, geometry=geoms, crs=srid)
    return gdf

# ─────────────────────────────────────────────────────────────────────────────
# 2) Trigger vs caminho CORE (distância da geometria ao caminho)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ObstacleTrigger:
    row: pd.Series
    distance_m: float

def pick_triggering_obstacles(
    obstacles_gdf: gpd.GeoDataFrame,
    core_coords: np.ndarray,
    trigger_extra_m: Optional[float] = None,
) -> List[ObstacleTrigger]:
    """Retorna todos os obstáculos cujo buffer(extra) INTERSECTA o caminho CORE."""
    if obstacles_gdf is None or obstacles_gdf.empty or core_coords is None or len(core_coords) < 2:
        return []
    extra = float(trigger_extra_m if trigger_extra_m is not None
                  else getattr(config, "DYNAMIC_OBSTACLE_TRIGGER_EXTRA_M", 200.0))
    path_line = LineString(core_coords)
    triggers: List[ObstacleTrigger] = []
    for _, row in obstacles_gdf.iterrows():
        geom = row.geometry
        # aproximação robusta: verifica interseção com um buffer pequeno
        buff = geom.buffer(max(0.0, extra))
        d = buff.distance(path_line)  # 0 se intersecta
        if d <= 0.0:
            triggers.append(ObstacleTrigger(row=row, distance_m=0.0))
    return triggers

# ─────────────────────────────────────────────────────────────────────────────
# 3) Bloqueio no grafo (remoção de arestas / nós)
# ─────────────────────────────────────────────────────────────────────────────

def _edge_intersects_geom(G, u, v, geom: Polygon) -> bool:
    pu = G.nodes[u].get("pos", None); pv = G.nodes[v].get("pos", None)
    if not pu or not pv:
        return False
    seg = LineString([pu, pv])
    return seg.intersects(geom)

def apply_no_go_geometry_to_graph(
    G,
    geom: Polygon,
    remove_nodes_inside: Optional[bool] = None
) -> dict:
    """
    Remove arestas que intersectam a geometria; opcionalmente remove nós interiores.
    Retorna contagem {'edges_removed': X, 'nodes_removed': Y}.
    """
    rm_nodes = bool(getattr(config, "REMOVE_NODES_INSIDE", True) if remove_nodes_inside is None else remove_nodes_inside)
    edges_to_remove = []
    for u, v in G.edges():
        if _edge_intersects_geom(G, u, v, geom):
            edges_to_remove.append((u, v))
    for u, v in edges_to_remove:
        if G.has_edge(u, v):
            G.remove_edge(u, v)

    nodes_removed = 0
    if rm_nodes:
        to_remove = []
        for n, d in G.nodes(data=True):
            pos = d.get("pos", None)
            if pos and geom.contains(Point(pos[0], pos[1])):
                to_remove.append(n)
        for n in to_remove:
            if G.has_node(n):
                G.remove_node(n)
        nodes_removed = len(to_remove)

    return {"edges_removed": len(edges_to_remove), "nodes_removed": nodes_removed}

# ─────────────────────────────────────────────────────────────────────────────
# 4) Integração com patch local: raio de influência e centro
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ObstacleSpec:
    cx: float
    cy: float
    influence_radius: float   # raio que cobre a forma (circunferência circunscrita)

def obstacle_spec_from_row(row: pd.Series, formation_width_m: float, guard_m: float) -> ObstacleSpec:
    geom: Polygon = row.geometry
    cx, cy = float(row.get("UTM_X", 0.0)), float(row.get("UTM_Y", 0.0))
    minx, miny, maxx, maxy = geom.bounds
    w = maxx - minx; h = maxy - miny
    # raio da circunferência que cobre a forma
    base_r = 0.5 * math.hypot(w, h)
    infl = base_r + max(0.0, formation_width_m) * 0.5 + max(0.0, guard_m)
    return ObstacleSpec(cx=cx, cy=cy, influence_radius=infl)
