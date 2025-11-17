# inteligencia.py
# Autor: Equipa de Inteligência (Simulado)
# Data: 12/07/2025
# Descrição: Este script lê um ficheiro de características de ameaças (Excel),
#            incluindo a forma de incerteza e os seus parâmetros, e gera a
#            distribuição de probabilidade de localização para cada ameaça.
#            O output é um ficheiro CSV com o formato: ID_Ameaca, celula_x, celula_y, probabilidade.
# VERSÃO 8.1: Corrige o erro de translação de geometrias.

import pandas as pd
import numpy as np
import os
from scipy.stats import multivariate_normal
from shapely.geometry import Point, box
from shapely.affinity import scale, rotate, translate
import geopandas as gpd

# --- PARÂMETROS DE CONFIGURAÇÃO ---
try:
    import config
    # Ficheiro de input com as características das ameaças
    THREATS_EXCEL_PATH = config.THREATS_EXCEL_PATH
    GRID_EXCEL_PATH = config.GRID_EXCEL_PATH
    # Ficheiro de output com a probabilidade de localização
    LOCATION_PROB_OUTPUT_PATH = os.path.join(config.DATA_DIR, "posicao_prob.csv")
    CELL_SIZE = config.CELL_SIZE
    SRID = config.SRID
except (ImportError, AttributeError):
    print("Aviso: A usar caminhos fallback. Verifique a estrutura do projeto e o config.py.")
    DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')
    THREATS_EXCEL_PATH = os.path.join(DATA_DIR, "threats.xlsx")
    GRID_EXCEL_PATH = os.path.join(DATA_DIR, "grelha_v2.xlsx")
    LOCATION_PROB_OUTPUT_PATH = os.path.join(DATA_DIR, "posicao_prob.csv")
    CELL_SIZE = 25
    SRID = "EPSG:32629"

# --- PARÂMETROS DE FALLBACK ---
# Valores a usar se as colunas de incerteza não existirem no Excel
DEFAULT_SHAPE = 'GAUSSIANA'
DEFAULT_SIGMA = 250.0

# Limiar de probabilidade para guardar no ficheiro.
PROBABILITY_THRESHOLD = 1e-9


def get_grid_gdf(grid_filepath: str) -> gpd.GeoDataFrame:
    """Lê o ficheiro da grelha e retorna um GeoDataFrame com os pontos."""
    if not os.path.exists(grid_filepath):
        raise FileNotFoundError(f"Ficheiro da grelha não encontrado em '{grid_filepath}'.")
    df_grid = pd.read_excel(grid_filepath)
    geometry = [Point(xy) for xy in zip(df_grid['POINT_X'], df_grid['POINT_Y'])]
    return gpd.GeoDataFrame(df_grid, geometry=geometry, crs=SRID)


def generate_location_distribution():
    """
    Para cada ameaça no ficheiro Excel, gera a sua distribuição de probabilidade
    de localização com base nos parâmetros definidos e salva num único ficheiro CSV.
    """
    print("--- MÓDULO DE INTELIGÊNCIA ATIVADO (LEITURA DE FORMAS DO EXCEL) ---")
    
    # 1. Ler as ameaças definidas no Excel
    if not os.path.exists(THREATS_EXCEL_PATH):
        print(f"❌ Erro Crítico: Ficheiro de ameaças '{THREATS_EXCEL_PATH}' não encontrado.")
        return
    threats_df = pd.read_excel(THREATS_EXCEL_PATH)
    if 'ID_Ameaca' not in threats_df.columns:
        print(f"❌ Erro Crítico: O ficheiro '{THREATS_EXCEL_PATH}' tem de ter uma coluna 'ID_Ameaca'.")
        return

    # 2. Obter a grelha completa de pontos como um GeoDataFrame
    try:
        grid_gdf = get_grid_gdf(GRID_EXCEL_PATH)
    except FileNotFoundError as e:
        print(f"❌ Erro Crítico: {e}"); return
    
    # 3. Para cada ameaça, calcular a sua distribuição e guardar os resultados
    all_distributions = []
    print(f"A processar {len(threats_df)} ameaças do ficheiro de características...")
    
    for _, threat_row in threats_df.iterrows():
        threat_id = threat_row['ID_Ameaca']
        center_point = (threat_row['UTM_X'], threat_row['UTM_Y'])
        
        # Ler os parâmetros de incerteza do Excel, com fallbacks
        shape = threat_row.get('Incerteza_Forma', DEFAULT_SHAPE).upper()
        param1 = threat_row.get('Incerteza_Param1', DEFAULT_SIGMA)
        param2 = threat_row.get('Incerteza_Param2', 0) # 0 por defeito se não for usado
        rotation = threat_row.get('Incerteza_Rotacao', 0)

        print(f"  → Ameaça '{threat_id}': Forma de incerteza -> {shape}")

        prob_grid = np.zeros(len(grid_gdf))

        # --- LÓGICA DE GERAÇÃO BASEADA NA FORMA ESCOLHIDA ---

        if shape == 'GAUSSIANA':
            sigma = float(param1)
            print(f"    - Parâmetros: sigma = {sigma:.1f}m")
            cov_matrix = [[sigma**2, 0], [0, sigma**2]]
            rv = multivariate_normal(mean=center_point, cov=cov_matrix)
            prob_grid = rv.pdf(grid_gdf[['POINT_X', 'POINT_Y']].values)

        elif shape in ['RETANGULO', 'ELIPSE']:
            if shape == 'RETANGULO':
                width, height = float(param1), float(param2)
                print(f"    - Parâmetros: Largura={width:.0f}m, Altura={height:.0f}m, Rotação={rotation:.1f}°")
                half_w, half_h = width / 2, height / 2
                shape_geom = box(-half_w, -half_h, half_w, half_h)
            
            else: # ELIPSE
                rx, ry = float(param1), float(param2)
                print(f"    - Parâmetros: RaioX={rx:.0f}m, RaioY={ry:.0f}m, Rotação={rotation:.1f}°")
                shape_geom = Point(0, 0).buffer(1)
                shape_geom = scale(shape_geom, xfact=rx, yfact=ry)

            # Rotaciona a forma e move-a para a localização da ameaça
            rotated_shape = rotate(shape_geom, angle=rotation, origin='center')
            final_shape = translate(rotated_shape, xoff=center_point[0], yoff=center_point[1])
            
            # Encontra quais os pontos da grelha que estão dentro da forma
            cells_inside = grid_gdf.within(final_shape)
            num_cells_inside = cells_inside.sum()
            
            if num_cells_inside > 0:
                uniform_prob = 1.0 / num_cells_inside
                prob_grid[cells_inside] = uniform_prob
                print(f"    - {num_cells_inside} células estão dentro da forma, cada uma com P={uniform_prob:.2e}")
            else:
                print("    - ⚠️ Aviso: Nenhum ponto da grelha caiu dentro da forma definida.")

        # Normalizar para que a soma seja 1
        total_prob = np.sum(prob_grid)
        if total_prob > 1e-9:
            prob_grid /= total_prob
        
        # Criar um DataFrame temporário para esta ameaça
        df_threat_dist = pd.DataFrame({
            'ID_Ameaca': threat_id,
            'celula_x': grid_gdf['POINT_X'],
            'celula_y': grid_gdf['POINT_Y'],
            'probabilidade': prob_grid
        })
        
        df_threat_dist = df_threat_dist[df_threat_dist['probabilidade'] > PROBABILITY_THRESHOLD]
        all_distributions.append(df_threat_dist)

    # 4. Concatenar todos os DataFrames e salvar num único ficheiro CSV
    if not all_distributions:
        print("⚠️ Nenhuma distribuição de ameaça foi gerada.")
        return
        
    final_df = pd.concat(all_distributions, ignore_index=True)
    final_df.to_csv(LOCATION_PROB_OUTPUT_PATH, index=False, float_format='%.12f')

    print("\n--- RELATÓRIO DE INTELIGÊNCIA ---")
    print(f"✅ Ficheiro de Probabilidade de Localização Discriminada gerado e salvo em '{LOCATION_PROB_OUTPUT_PATH}'.")
    print(f"   - Total de linhas de probabilidade geradas: {len(final_df)}")
    if not final_df.empty:
        print("   - Exemplo dos dados gerados:")
        print(final_df.head().to_string())
    print("--- FIM DO MÓDULO DE INTELIGÊNCIA ---")

if __name__ == '__main__':
    generate_location_distribution()
