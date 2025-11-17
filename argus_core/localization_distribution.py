# Módulo para gerar distribuições de probabilidade de localização
# Converte as definições de formas (e.g., Círculo, Retângulo) em geometrias
# e encontra as células da grelha que correspondem a essa área de incerteza.

import json
import os
import numpy as np
import geopandas as gpd
from shapely.geometry import Point, Polygon, box
from shapely.affinity import scale, rotate
from functools import lru_cache

# Importar configurações do projeto
try:
    import config
except ImportError:
    print("⚠️  [localization_distribution] Aviso: 'config.py' não encontrado.")
    exit(1)

@lru_cache(maxsize=1)
def load_distribution_formats(filepath: str = config.THREATS_FORMAT_PATH) -> dict:
    """
    Carrega as definições das formas de distribuição a partir do ficheiro JSON.
    Utiliza um cache para evitar leituras repetidas do disco.
    """
    if not os.path.exists(filepath):
        print(f"❌ Erro: Ficheiro de formatos de ameaça não encontrado em '{filepath}'.")
        return {}
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            formats = json.load(f)
        return {item['id']: item for item in formats}
    except json.JSONDecodeError as e:
        print(f"❌ Erro ao fazer parse do JSON de formatos de ameaça '{filepath}': {e}")
        return {}


def get_distribution_geometry(center_point: Point, dist_id: str, params: dict) -> Polygon:
    """
    Gera uma geometria Shapely que representa a área de incerteza da ameaça.
    """
    if dist_id == "POINT":
        return center_point

    try:
        params = {k: float(v) for k, v in params.items()}
    except (ValueError, TypeError):
        print(f"⚠️ Aviso: Parâmetros inválidos para a distribuição '{dist_id}'. A usar Ponto.")
        return center_point

    if dist_id == "CIRCLE_UNIFORM":
        radius = params.get("radius", 0.0)
        return center_point.buffer(radius) if radius > 0 else center_point

    elif dist_id == "RECTANGLE_UNIFORM":
        width = params.get("width", 0.0)
        height = params.get("height", 0.0)
        angle = params.get("angle", 0.0)
        if width > 0 and height > 0:
            corner1 = (-width / 2, -height / 2)
            corner2 = (width / 2, height / 2)
            rect = box(corner1[0], corner1[1], corner2[0], corner2[1])
            rect = Polygon([(p[0] + center_point.x, p[1] + center_point.y) for p in rect.exterior.coords])
            if angle != 0:
                rect = rotate(rect, angle, origin=center_point)
            return rect
        return center_point
    
    elif dist_id == "ELLIPSE_UNIFORM":
        semi_a = params.get("semi_axis_a", 0.0)
        semi_b = params.get("semi_axis_b", 0.0)
        angle = params.get("angle", 0.0)
        if semi_a > 0 and semi_b > 0:
            ellipse = center_point.buffer(semi_a)
            ellipse = scale(ellipse, xfact=1.0, yfact=semi_b/semi_a, origin=center_point)
            if angle != 0:
                ellipse = rotate(ellipse, angle, origin=center_point)
            return ellipse
        return center_point

    else:
        print(f"⚠️ Aviso: Tipo de distribuição '{dist_id}' desconhecido. A usar Ponto.")
        return center_point


def get_cells_in_distribution(
    distribution_geometry: Polygon,
    all_grid_points_gdf: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """
    Encontra todas as células da grelha que estão dentro da área de incerteza.
    """
    if distribution_geometry.is_empty:
        return gpd.GeoDataFrame(geometry=[], crs=all_grid_points_gdf.crs)

    possible_matches_index = list(all_grid_points_gdf.sindex.intersection(distribution_geometry.bounds))
    
    if not possible_matches_index:
        return gpd.GeoDataFrame(geometry=[], crs=all_grid_points_gdf.crs)
        
    possible_matches = all_grid_points_gdf.iloc[possible_matches_index]
    precise_matches = possible_matches[possible_matches.intersects(distribution_geometry)]
    
    return precise_matches
