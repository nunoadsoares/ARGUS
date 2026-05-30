# Módulo para carregar ameaças e gerar a matriz de Risco.
# VERSÃO COM LÓGICA DE AMEAÇAS EM REDE: O risco é calculado com base na
# probabilidade de deteção acumulada e no impacto acumulado.

import os
import time
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from scipy.signal import convolve2d
from scipy.ndimage import maximum_filter

# Importar configurações do projeto e outros módulos
try:
    import config
    from . import detection_probability
    from . import localization_distribution as ld # Necessário para o override manual
except ImportError:
    print("⚠️  [risk_assessment] Aviso: Módulos 'config' ou outros não encontrados.")
    exit(1)


def load_threat_characteristics(filepath: str) -> gpd.GeoDataFrame:
    """
    Lê o ficheiro Excel com as CARACTERÍSTICAS das ameaças e reconstrói os
    parâmetros de distribuição manual, se existirem.
    """
    if not os.path.exists(filepath):
        print(f"❌ Erro: Ficheiro de características de ameaças não encontrado em '{filepath}'.")
        return gpd.GeoDataFrame()

    try:
        df = pd.read_excel(filepath)
    except Exception as e:
        print(f"❌ Erro ao ler o ficheiro Excel de ameaças '{filepath}': {e}")
        return gpd.GeoDataFrame()

    required_cols = ['ID_Ameaca', 'Tipo', 'Impacto', 'Alcance_m']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"❌ Erro: Colunas essenciais em falta no ficheiro de ameaças: {missing_cols}.")
        return gpd.GeoDataFrame()

    df['plateau_frac'] = df.get('plateau_frac', config.PLATEAU_FRAC)
    df['pd_decay_power'] = df.get('pd_decay_power', config.PD_DECAY_POWER)
    df['uncertainty_source'] = df.get('uncertainty_source', 'intelligence')
    df['Distribution_ID'] = df.get('Distribution_ID', 'POINT')
    
    for col in ['Impacto', 'Alcance_m', 'plateau_frac', 'pd_decay_power']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    param_cols = [col for col in df.columns if col.startswith('param_')]
    def extract_params(row):
        params = {}
        for col in param_cols:
            key = col.replace('param_', '', 1)
            value = row[col]
            if pd.notna(value):
                params[key] = value
        return params
    df['Distribution_Params'] = df.apply(extract_params, axis=1)

    df['UTM_X'] = pd.to_numeric(df.get('UTM_X', 0), errors='coerce')
    df['UTM_Y'] = pd.to_numeric(df.get('UTM_Y', 0), errors='coerce')
    geometry = [Point(xy) for xy in zip(df['UTM_X'], df['UTM_Y'])]
    
    return gpd.GeoDataFrame(df, geometry=geometry, crs=config.SRID)


def load_location_probability(filepath: str) -> pd.DataFrame:
    """
    Lê o ficheiro CSV com a PROBABILIDADE DE LOCALIZAÇÃO (P(C)) discriminada por ID.
    """
    if not os.path.exists(filepath):
        print(f"⚠️ Aviso: Ficheiro de probabilidade de localização não encontrado em '{filepath}'.")
        return pd.DataFrame()
    try:
        df = pd.read_csv(filepath)
        if 'ID_Ameaca' not in df.columns:
            print("❌ Erro: O ficheiro de probabilidade de localização tem de ter a coluna 'ID_Ameaca'.")
            return pd.DataFrame()
        return df
    except Exception as e:
        print(f"❌ Erro ao ler o ficheiro CSV de localização '{filepath}': {e}")
        return pd.DataFrame()


def _first_numeric(row, names, default: float) -> float:
    """Return the first finite numeric value found in a row-like object."""
    for name in names:
        try:
            if name not in row:
                continue
            value = pd.to_numeric(row.get(name), errors='coerce')
            if pd.notna(value):
                return float(value)
        except Exception:
            continue
    return float(default)


def create_risk_matrix(
    rows: int, cols: int, ref_x: float, ref_y: float, cell_size: float,
    threats_df: gpd.GeoDataFrame,
    location_prob_df: pd.DataFrame,
    all_grid_points_gdf: gpd.GeoDataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Cria a matriz de Risco para um único ponto (comportamento padrão).
    """
    t0 = time.time()
    
    if threats_df.empty:
        print("⚠️ [risk] Ficheiro de ameaças vazio. A gerar matriz de risco nula.")
        zeros = np.zeros((rows, cols), dtype=np.float64)
        return zeros, zeros, zeros

    total_survival_from_detection = np.ones((rows, cols), dtype=np.float64)
    total_survival_from_impact = np.ones((rows, cols), dtype=np.float64)

    print(f"INFO: A calcular camadas de deteção individuais para {len(threats_df)} ameaças...")
    
    for _, threat in threats_df.iterrows():
        threat_id = threat['ID_Ameaca']
        source = threat.get('uncertainty_source', 'intelligence')
        
        location_prob_matrix = np.zeros((rows, cols), dtype=np.float64)
        
        if source == 'manual':
            center_point = Point(threat['UTM_X'], threat['UTM_Y'])
            dist_id = threat.get('Distribution_ID', 'POINT')
            params = threat.get('Distribution_Params', {})
            dist_geom = ld.get_distribution_geometry(center_point, dist_id, params)
            cells_in_dist = ld.get_cells_in_distribution(dist_geom, all_grid_points_gdf)
            if not cells_in_dist.empty:
                prob_value = 1.0 / len(cells_in_dist)
                for _, cell in cells_in_dist.iterrows():
                    r = int(np.floor((ref_y - cell.geometry.y) / cell_size))
                    c = int(np.floor((cell.geometry.x - ref_x) / cell_size))
                    if 0 <= r < rows and 0 <= c < cols:
                        location_prob_matrix[r, c] = prob_value
        else: # 'intelligence'
            if location_prob_df.empty: continue
            threat_loc_df = location_prob_df[location_prob_df['ID_Ameaca'] == threat_id]
            if threat_loc_df.empty: continue
            for _, prob_row in threat_loc_df.iterrows():
                r = int(np.floor((ref_y - prob_row['celula_y']) / cell_size))
                c = int(np.floor((prob_row['celula_x'] - ref_x) / cell_size))
                if 0 <= r < rows and 0 <= c < cols:
                    location_prob_matrix[r, c] = prob_row['probabilidade']
        
        total_prob = np.sum(location_prob_matrix)
        if total_prob < 1e-9:
            continue
        location_prob_matrix /= total_prob
        
        detection_range_m = float(threat['Alcance_m'])
        engagement_range_m = _first_numeric(
            threat,
            ['Engagement_Range_m', 'Engagement_Alcance_m', 'Alcance_Engagement_m', 'engagement_range_m'],
            detection_range_m,
        )

        max_range_cells = int(np.ceil(detection_range_m / cell_size))
        k_center = max_range_cells
        ky, kx = np.mgrid[-k_center:k_center+1, -k_center:k_center+1]
        dist_kernel = np.hypot(kx, ky) * cell_size
        pd_kernel = detection_probability.pd_single(
            dist_kernel,
            detection_range_m,
            threat['plateau_frac'],
            threat['pd_decay_power'],
        )
        expected_pd_matrix = convolve2d(location_prob_matrix, pd_kernel, mode='same', boundary='fill', fillvalue=0)
        
        total_survival_from_detection *= (1.0 - expected_pd_matrix)

        # Effective impact from the paper: I_i only contributes where the
        # threat prior support intersects this cell's engagement envelope.
        impact = float(np.clip(threat['Impacto'], 0.0, 1.0))
        if impact > 0.0 and engagement_range_m > 0.0:
            support_mask = location_prob_matrix > 0.0
            engagement_cells = int(np.ceil(engagement_range_m / cell_size))
            ey, ex = np.mgrid[-engagement_cells:engagement_cells+1, -engagement_cells:engagement_cells+1]
            engagement_dist = np.hypot(ex, ey) * cell_size
            engagement_kernel = (engagement_dist <= engagement_range_m).astype(np.float64)
            engagement_hits = convolve2d(
                support_mask.astype(np.float64),
                engagement_kernel,
                mode='same',
                boundary='fill',
                fillvalue=0,
            )
            effective_impact_mask = engagement_hits > 0.0
            total_survival_from_impact *= (1.0 - impact * effective_impact_mask.astype(np.float64))

    accumulated_detection_prob = 1.0 - total_survival_from_detection
    accumulated_impact = 1.0 - total_survival_from_impact
    
    risk_matrix = (accumulated_detection_prob * accumulated_impact).clip(0.0, 1.0)

    dt = time.time() - t0
    print(f"[DEBUG][risk] Matriz de risco base {rows}x{cols} calculada em {dt:.2f}s | Risco máx={risk_matrix.max():.3f}")

    return risk_matrix, accumulated_detection_prob, accumulated_impact


def create_worst_case_risk_matrix(base_risk_matrix: np.ndarray, formation_width: int, cell_size: float) -> np.ndarray:
    """
    Cria uma nova matriz de risco onde cada célula contém o risco máximo ("pior cenário")
    numa área circundante definida pela largura da formação.
    Esta operação é feita uma única vez e de forma muito eficiente.

    Args:
        base_risk_matrix (np.ndarray): A matriz de risco original.
        formation_width (int): A largura da formação em metros.
        cell_size (float): O tamanho de cada célula em metros.

    Returns:
        np.ndarray: A matriz de risco de "pior cenário".
    """
    if formation_width <= 0:
        print("INFO: Largura da formação é 0. A usar a matriz de risco base.")
        return base_risk_matrix

    t0 = time.time()
    
    # Calcula o raio da área de busca em número de células
    radius_in_cells = int(np.ceil((formation_width / 2.0) / cell_size))
    
    # O "size" do filtro é o diâmetro (2*raio + 1)
    filter_size = 2 * radius_in_cells + 1
    
    print(f"INFO: A pré-calcular matriz de pior cenário com raio de {radius_in_cells} células...")

    # Usa um filtro de máximo para encontrar o valor mais alto na vizinhança de cada célula.
    # Esta é uma operação de matriz extremamente rápida fornecida pela biblioteca SciPy.
    worst_case_matrix = maximum_filter(base_risk_matrix, size=filter_size, mode='constant', cval=0.0)
    
    dt = time.time() - t0
    print(f"      → Matriz de pior cenário calculada em {dt:.2f}s")
    
    return worst_case_matrix
