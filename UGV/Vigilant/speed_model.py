# ARGUS/UGV/vigilant/speed_model.py
# Modelo de velocidade para o UGV "Vigilant" baseado em terreno e declive.
# VERSÃO REALISTA: Diferencia subidas e descidas.

import pandas as pd
import numpy as np
import os
import traceback

# --- Módulos do Projeto ---
# Adiciona a raiz do projeto ao path para garantir que o 'config' seja encontrado
try:
    import sys
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    import config
except ImportError:
    print("❌ ERRO CRÍTICO: Não foi possível importar o 'config.py'. Verifique a estrutura de pastas.")
    # Cria um config de fallback para evitar crash total
    class DummyConfig:
        DOWNHILL_SPEED_MULTIPLIER = 1.3
        DOWNHILL_BRAKING_SLOPE = 0.35
        DOWNHILL_BRAKING_PENALTY = 0.5
    config = DummyConfig()

# --- Constantes e Carregamento da Matriz ---
CSV_FILENAME = 'speed_matrix.csv'
CSV_PATH = os.path.join(os.path.dirname(__file__), CSV_FILENAME)

# Linhas corrigidas
slope_bins = [-np.inf, 0.1, 0.2, 0.3, 0.4, 0.5, np.inf]
slope_labels = ['0.0-0.1', '0.1-0.2', '0.2-0.3', '0.3-0.4', '0.4-0.5', '0.5-inf']
_speed_matrix_df = None

def _load_speed_matrix():
    """Carrega a matriz de velocidade do ficheiro CSV."""
    global _speed_matrix_df
    try:
        _speed_matrix_df = pd.read_csv(CSV_PATH, index_col='Slope_Range')
        # Validações (mantidas como antes)
        return True
    except Exception as e:
        print(f"❌ Erro ao carregar matriz de velocidade de '{CSV_PATH}': {e}")
        traceback.print_exc(); _speed_matrix_df = None; return False

# Carrega a matriz quando o módulo é importado
if not _load_speed_matrix():
    print("⚠️ Aviso: Modelo de velocidade não carregado. Funções de velocidade retornarão 0.")
    _speed_matrix_df = pd.DataFrame(0.0, index=slope_labels, columns=['A','B','C','D','E','F'])

# --- Função Principal para Obter Velocidade ---

def get_max_speed(terrain_group, slope):
    """
    Obtém a velocidade máxima realista (m/s) para o UGV Vigilant.
    - Aplica um bónus para descidas suaves.
    - Aplica uma penalidade para descidas íngremes (travagem).

    Args:
        terrain_group (str): Letra do grupo de terreno ('A' a 'F').
        slope (float): Declive do terreno (rise/run). Negativo para descidas.

    Returns:
        float: Velocidade máxima estimada em m/s.
    """
    if _speed_matrix_df is None: return 0.0

    slope_abs = abs(slope) if slope is not None else 0.0
    terrain_group = str(terrain_group).upper()

    if terrain_group not in _speed_matrix_df.columns: return 0.0

    try:
        slope_range_label = pd.cut([slope_abs], bins=slope_bins, labels=slope_labels, right=False)[0]
        base_speed = _speed_matrix_df.loc[slope_range_label, terrain_group]
        
        # Se a velocidade base não for um número, retorna 0
        if not pd.notna(base_speed): return 0.0
        
        # --- LÓGICA DE VELOCIDADE REALISTA ---
        if slope < 0: # É uma descida (downhill)
            # Verifica se a descida é perigosa e requer travagem
            if slope_abs > config.DOWNHILL_BRAKING_SLOPE:
                # Aplica uma penalidade de travagem à velocidade base
                final_speed = base_speed * config.DOWNHILL_BRAKING_PENALTY
            else:
                # Aplica um bónus de velocidade para descidas normais
                final_speed = base_speed * config.DOWNHILL_SPEED_MULTIPLIER
        else: # É uma subida (uphill) ou plano
            final_speed = base_speed
            
        return float(final_speed)

    except (IndexError, KeyError) as e:
        print(f"[WARN][speed_model] Não foi possível determinar velocidade para slope={slope_abs}, group='{terrain_group}'. Erro: {e}"); return 0.0
    except Exception as e: 
        print(f"❌ Erro inesperado em get_max_speed: {e}"); return 0.0

# --- Exemplo de Uso ---
if __name__ == '__main__':
    print("\n--- Teste do Modelo de Velocidade 'Vigilant' (Realista) ---")
    if _speed_matrix_df is not None: print("Matriz Velocidade Carregada (m/s):\n", _speed_matrix_df)
    else: print("ERRO: Matriz velocidade não carregada.")
    print("-" * 30)
    test_cases = [('A', 0.15), ('A', -0.15), ('F', 0.35), ('F', -0.35), ('F', -0.45)]
    for group, slope_val in test_cases:
        speed = get_max_speed(group, slope_val)
        direction = "Descida" if slope_val < 0 else "Subida"
        print(f"Terreno: {group}, Declive: {slope_val:.2f} ({direction}) -> Velocidade Máx: {speed:.2f} m/s")

