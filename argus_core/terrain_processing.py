# argus_core/terrain_processing.py
# Funções para carregar e processar dados do terreno (Bloco 1)
# VERSÃO FINAL COM ADIÇÃO DE IMPORT STREAMLIT PARA CACHE

import os
import pandas as pd
import geopandas as gpd
import numpy as np
from scipy.interpolate import griddata 
from shapely.geometry import Point
import time
import traceback

# Importar Streamlit (essencial para a otimização de cache)
import streamlit as st 

# Importar configurações
try:
    import config
except ImportError:
    print("Erro CRÍTICO em terrain_processing: Não foi possível importar config.py.")
    # O DummyConfig original do seu ficheiro
    SRID="EPSG:32629"; DEBUG=False; CELL_SIZE=25.0; REF_X_GRID=558454.219813
    REF_Y_GRID=4364491.49912; LIMITE_INCLINACAO=0.3; GRUPO_MAPPING={}
    class DummyConfig: 
        SRID=SRID; DEBUG=DEBUG; CELL_SIZE=CELL_SIZE; REF_X_GRID=REF_X_GRID; 
        REF_Y_GRID=REF_Y_GRID; GRUPO_MAPPING=GRUPO_MAPPING; LIMITE_INCLINACAO=LIMITE_INCLINACAO
    config=DummyConfig()

# --- Funções de Mapeamento de Terreno ---
def map_terreno_to_group(terreno_code):
    """Mapeia um código de terreno numérico para a letra do grupo (A-F)."""
    return config.GRUPO_MAPPING.get(terreno_code, 'Unknown')

# --- Funções de Processamento da Grelha ---
def preencher_nan(alt2d):
    """Preenche valores NaN numa grelha 2D usando a mediana da vizinhança."""
    filled=alt2d.copy(); ny,nx=filled.shape
    for r in range(ny):
        for c in range(nx):
            if np.isnan(filled[r,c]):
                r0=max(0,r-1); r1=min(ny,r+2); c0=max(0,c-1); c1=min(nx,c+2)
                window=filled[r0:r1,c0:c1]; median_val=np.nanmedian(window)
                filled[r,c]=median_val if not np.isnan(median_val) else 0.0
    if config.DEBUG:
        t_nan_b=np.sum(np.isnan(alt2d)); t_nan_a=np.sum(np.isnan(filled))
        print(f"[DEBUG][terrain] Preencher_nan: NaNs {t_nan_b} -> {t_nan_a}")
    return filled

# --- Funções de Carregamento de Dados ---
def carregar_obstaculos(shapefile_path):
    """Carrega o shapefile de obstáculos e converte para o SRID definido."""
    try:
        obst = gpd.read_file(shapefile_path).to_crs(config.SRID)
        if config.DEBUG:
                print(f"[DEBUG][terrain] Carregados {len(obst)} obst de '{os.path.basename(shapefile_path)}'.")
        return obst
    except Exception as e:
        print(f"❌ Erro carregar obst '{shapefile_path}': {e}")
        return gpd.GeoDataFrame(geometry=[],crs=config.SRID)


def carregar_e_filtrar_grid(excel_path, obstaculos_input_gdf):
    """
    Carrega grelha do Excel, mapeia terreno, aplica buffer a obstáculos 
    e filtra pontos da grelha. Retorna grelha filtrada e obstáculos processados (com buffer).
    """
    print("   -> Entrando em carregar_e_filtrar_grid...");
    
    # Carregar e preparar grelha
    try:
        print(f"   -> Lendo Excel: {excel_path}..."); 
        df=pd.read_excel(excel_path); 
        print(f"   -> Excel lido ({len(df)} linhas). Mapeando terreno...")
        df['Grupo_Terreno']=df['Terreno'].apply(map_terreno_to_group); 
        print("   -> Criando GeoDataFrame inicial...");
        gdf=gpd.GeoDataFrame(df,geometry=gpd.points_from_xy(df['POINT_X'], df['POINT_Y']),crs=config.SRID); 
        n_points_before=len(gdf)
        print(f"   -> GeoDataFrame da grelha criado ({n_points_before} pts).")
    except FileNotFoundError:
        print(f"❌ Erro: Ficheiro Excel da grelha não encontrado '{excel_path}'!")
        return None, gpd.GeoDataFrame(geometry=[],crs=config.SRID) 
    except Exception as e_grid:
        print(f"❌ Erro ao carregar/processar grelha '{excel_path}': {e_grid}")
        if config.DEBUG: traceback.print_exc()
        return None, gpd.GeoDataFrame(geometry=[],crs=config.SRID)

    # Inicializar os obstáculos que serão efetivamente usados e retornados
    obstaculos_efetivos = gpd.GeoDataFrame(geometry=[], crs=config.SRID)
    
    print("   -> Iniciando processamento e filtragem por obstáculos...")
    if obstaculos_input_gdf is not None and not obstaculos_input_gdf.empty:
        # Trabalhar com uma cópia para aplicar o buffer e outras modificações
        obstaculos_a_processar = obstaculos_input_gdf.copy()
        
        # Filtrar geometrias inválidas ou vazias
        valid_geom_mask = obstaculos_a_processar.geometry.is_valid & (~obstaculos_a_processar.geometry.is_empty)
        obstaculos_a_processar = obstaculos_a_processar[valid_geom_mask]

        if not obstaculos_a_processar.empty:
            buffer_distance = getattr(config, "OBSTACLE_BUFFER_METERS", 0)
            if buffer_distance > 0:
                print(f"       -> Aplicando buffer de {buffer_distance}m aos {len(obstaculos_a_processar)} obstáculos válidos...")
                original_geoms = obstaculos_a_processar.geometry.copy() # Para fallback
                
                # Aplicar buffer
                buffered_geoms = obstaculos_a_processar.geometry.buffer(buffer_distance)
                
                # Verificar e tentar corrigir geometrias inválidas após o buffer
                invalid_after_buffer_mask = ~buffered_geoms.is_valid
                if invalid_after_buffer_mask.any():
                    num_invalid_initial = invalid_after_buffer_mask.sum()
                    print(f"       -> [AVISO] {num_invalid_initial} geometrias tornaram-se inválidas após o buffer de {buffer_distance}m. Tentando reparar...")
                    
                    geoms_to_repair = buffered_geoms[invalid_after_buffer_mask].buffer(0) # Tenta reparar com buffer(0)
                    buffered_geoms.loc[invalid_after_buffer_mask] = geoms_to_repair
                    
                    still_invalid_mask = ~buffered_geoms.is_valid # Reavaliar
                    if still_invalid_mask.any():
                        num_still_invalid = still_invalid_mask.sum()
                        if num_still_invalid > 0:
                            print(f"       -> [ERRO] Reparação de {num_still_invalid} geometrias pós-buffer falhou. Revertendo para originais nesses casos.")
                            buffered_geoms.loc[still_invalid_mask] = original_geoms[still_invalid_mask] # Reverte para original *apenas as que falharam*
                
                obstaculos_a_processar.geometry = buffered_geoms # Atualiza as geometrias na cópia
                print(f"       -> Buffer de {buffer_distance}m aplicado.")
            elif config.DEBUG: # Se buffer_distance for 0 ou não definido, e DEBUG for True
                print(f"       -> Buffer de obstáculos não aplicado (distância configurada: {buffer_distance}m).")

            # obstaculos_a_processar agora contém as geometrias (com ou sem buffer)
            obstaculos_efetivos = obstaculos_a_processar # Estes são os obstáculos que serão usados para filtrar
            
            try:
                print(f"       -> Calculando unary_union para {len(obstaculos_efetivos)} obstáculos (pode demorar)...")
                obs_union = obstaculos_efetivos.unary_union # Usa os obstáculos já com buffer (se aplicável)
                
                if obs_union.is_empty:
                    print("       -> [AVISO] A união dos obstáculos resultou numa geometria vazia. Nenhum ponto da grelha será filtrado por esta união.")
                else:
                    start_within=time.time()
                    original_gdf_len = len(gdf)
                    gdf=gdf[~gdf.geometry.within(obs_union)].copy()
                    end_within=time.time()
                    print(f"       -> 'within' concluído em {end_within-start_within:.2f}s. {original_gdf_len - len(gdf)} pontos da grelha removidos.")

            except Exception as union_error:
                print(f"       -> [ERRO] Erro ao calcular unary_union ou filtrar com 'within' (usando obstáculos com buffer, se aplicável): {union_error}")
                if config.DEBUG: traceback.print_exc()
                print("       -> [AVISO] Recorrendo à verificação individual de pontos da grelha contra obstáculos ORIGINAIS válidos (MUITO LENTO)...")
                
                # Fallback: usar os obstáculos originais válidos (sem buffer) para filtrar a grelha
                obstaculos_fallback = obstaculos_input_gdf[obstaculos_input_gdf.geometry.is_valid & (~obstaculos_input_gdf.geometry.is_empty)].copy()
                obstaculos_efetivos = obstaculos_fallback # Atualiza para o que foi realmente usado no fallback

                if not obstaculos_efetivos.empty:
                    try:
                        indices_to_keep=[]; total_pts_grelha = len(gdf); last_print_perc=-1; processed_count = 0
                        print(f"           -> Iniciando loop verif. individual ({total_pts_grelha} pontos da grelha vs {len(obstaculos_efetivos)} obst. originais válidos):")
                        for idx_loop, point_geom in gdf.geometry.items():
                            if not obstaculos_efetivos.geometry.contains(point_geom).any():
                                indices_to_keep.append(idx_loop)
                            processed_count += 1
                            if config.DEBUG and total_pts_grelha > 0:
                                current_perc = int((processed_count / total_pts_grelha) * 100)
                                if current_perc>last_print_perc and current_perc%10==0: # Print a cada 10%
                                    print(f"               Verificando ponto a ponto (fallback)... {current_perc}%"); last_print_perc=current_perc
                        
                        num_removidos_fallback = len(gdf) - len(indices_to_keep)
                        gdf=gdf.loc[indices_to_keep].copy()
                        print(f"           -> Loop verif. individual (fallback) concluído. {num_removidos_fallback} pontos da grelha removidos.")
                    except Exception as fallback_filter_err:
                        print(f"           -> [ERRO CRÍTICO] Filtragem individual no fallback também falhou: {fallback_filter_err}. Grelha pode não estar corretamente filtrada.")
                else:
                    print("       -> [AVISO] Nenhum obstáculo original válido para usar no fallback. Grelha não filtrada por obstáculos nesta etapa.")
        else:
            print("       -> Nenhum obstáculo válido encontrado no ficheiro de input (após filtro inicial de validade).")
    else:
        print("   -> Nenhum ficheiro de obstáculos fornecido ou ficheiro vazio.")

    n_points_after=len(gdf)
    if config.DEBUG: print(f"[DEBUG][terrain] Filtragem da grelha por obstáculos concluída: {n_points_before} pontos iniciais -> {n_points_after} restantes.")
    if n_points_after==0 and n_points_before>0: print("❌ Aviso: Nenhum ponto da grelha restou pós-filtragem por obstáculos!")
    
    print("   -> Saindo de carregar_e_filtrar_grid...");
    return gdf, obstaculos_efetivos


def criar_grade_2d_ref(gdf_grid):
    """ Cria matrizes 2D altitude/slope e retorna metadados da grelha."""
    cell_size = config.CELL_SIZE; ref_x = config.REF_X_GRID; ref_y = config.REF_Y_GRID; debug = config.DEBUG
    if gdf_grid is None or gdf_grid.empty: print("❌ [ERROR][terrain] GDF grelha inválido para criar_grade_2d_ref."); return None, None, None, None, None, None, None, None 
    mapping={}; r_list,c_list=[],[]
    for gid,row_data in gdf_grid.iterrows():
        px=row_data.geometry.x; py=row_data.geometry.y
        c_idx=int(round((px-ref_x)/cell_size)); r_idx=int(round((ref_y-py)/cell_size))
        mapping[gid]=(r_idx,c_idx); r_list.append(r_idx); c_list.append(c_idx)

    if not r_list or not c_list: print("❌ [ERROR][terrain] Falha cálculo índices grelha."); return None,None,None,None,None,None,None,None
    r_min=min(r_list); c_min=min(c_list); mapping_shifted={gid:(r-r_min,c-c_min) for gid,(r,c) in mapping.items()}
    max_r=max(r_list)-r_min; max_c=max(c_list)-c_min; rows,cols=max_r+1,max_c+1
    alt2d=np.full((rows,cols),np.nan,dtype=np.float32); mat_index_to_gid=np.full((rows,cols),-1,dtype=np.int32)
    mapped_correct=0; mapped_fail=0; tolerance=1e-6

    for gid,row_data in gdf_grid.iterrows():
        px=row_data.geometry.x; py=row_data.geometry.y; orig_r,orig_c=mapping[gid]; expected_x=ref_x+orig_c*cell_size; expected_y=ref_y-orig_r*cell_size
        if abs(px-expected_x)<tolerance and abs(py-expected_y)<tolerance: mapped_correct+=1
        else:
            mapped_fail+=1
        shifted_r,shifted_c=mapping_shifted[gid]
        if 0<=shifted_r<rows and 0<=shifted_c<cols:
            alt2d[shifted_r,shifted_c]=row_data["Altitude"]
            try:
                mat_index_to_gid[shifted_r,shifted_c]=gid
            except ValueError:
                    if debug: print(f"[WARN][T] GID '{gid}' não pode ser convertido para int32 para mat_index_to_gid.")
        else:
            if debug:
                print(f"[WARN][T] Índice ({shifted_r},{shifted_c}) fora limites ({rows}x{cols}) p/ gid {gid}")

    if debug:
        print(f"[DEBUG][T] Alinhamento dos pontos na grelha: {mapped_correct} corretos; {mapped_fail} desalinhados (tolerância: {tolerance}).")
        nans_before=np.sum(np.isnan(alt2d))
        total_cells = rows*cols
        nan_perc = (nans_before/total_cells)*100 if total_cells > 0 else 0
        print(f"[DEBUG][T] Grade {rows}x{cols}. NaNs antes preenchimento: {nans_before} ({nan_perc:.1f}%)")

    alt2d_filled = preencher_nan(alt2d)
    if debug:
        nans_after=np.sum(np.isnan(alt2d_filled));
        if nans_after > 0:
                print(f"[WARN][T] Ainda {nans_after} NaNs após preenchimento.")
        print(f"[DEBUG][T] Grade Altitude (pós-preenchimento) min:{np.nanmin(alt2d_filled):.2f}, max:{np.nanmax(alt2d_filled):.2f}")

    slope2d=np.full_like(alt2d_filled,np.nan,dtype=np.float32); g_val=float(cell_size)

    if g_val > 0:
        dz_dx=np.full_like(alt2d_filled,np.nan); dz_dy=np.full_like(alt2d_filled,np.nan)

        dz_dx[:,1:-1]=(alt2d_filled[:,2:]-alt2d_filled[:,:-2])/(2*g_val)
        dz_dy[1:-1,:]=(alt2d_filled[:-2,:]-alt2d_filled[2:,:])/(2*g_val)

        if cols > 1:
            dz_dx[:,0]=(alt2d_filled[:,1]-alt2d_filled[:,0])/g_val
            dz_dx[:,-1]=(alt2d_filled[:,-1]-alt2d_filled[:,-2])/g_val
        elif cols == 1:
            dz_dx[:,0] = 0

        if rows > 1:
            dz_dy[0,:]=(alt2d_filled[0,:]-alt2d_filled[1,:])/g_val
            dz_dy[-1,:]=(alt2d_filled[-2,:]-alt2d_filled[-1,:])/g_val
        elif rows == 1:
            dz_dy[0,:] = 0

        slope2d = np.sqrt(dz_dx**2 + dz_dy**2)
    else:
        if debug: print("[WARN][T] CELL_SIZE é 0 ou negativo. Slope não calculado.")

    if debug:
        valid_slopes=slope2d[~np.isnan(slope2d)];
        if valid_slopes.size > 0:
            print(f"[DEBUG][T] Slope: min={valid_slopes.min():.4f}, max={valid_slopes.max():.4f}, média={valid_slopes.mean():.4f}")
            limite_inclinacao_cfg = getattr(config, "LIMITE_INCLINACAO", 0.3)
            above_limit=np.sum(valid_slopes > limite_inclinacao_cfg)
            above_perc = (above_limit/valid_slopes.size)*100 if valid_slopes.size > 0 else 0
            print(f"[DEBUG][T] Slope: {above_limit} pts ({above_perc:.1f}%) > {limite_inclinacao_cfg:.2f}")
        else:
            print("[DEBUG][T] Slope: nenhum valor válido calculado.")

    idx_matrix={}
    for r_idx in range(rows):
        for c_idx in range(cols):
            gid_val = mat_index_to_gid[r_idx, c_idx]
            if gid_val != -1:
                try:
                    idx_matrix[int(gid_val)] = (r_idx, c_idx)
                except ValueError:
                    if debug: print(f"[WARN][T] GID '{gid_val}' em mat_index_to_gid não pôde ser convertido para int para idx_matrix.")

    return alt2d_filled, slope2d, idx_matrix, mat_index_to_gid, rows, cols, ref_x, ref_y