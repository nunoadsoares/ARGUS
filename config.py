# Ficheiro para centralizar parâmetros e constantes do projeto ARGUS
# VERSÃO FINAL COMPLETA: Adaptada para o fluxo de trabalho com ficheiros de inteligência separados.

import os
from shapely.geometry import Point
import numpy as np

# ---------------------------
# PARÂMETROS GERAIS E DEBUG
# ---------------------------
DEBUG = True
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# -----------------------------------------------
# PARÂMETROS DE OTIMIZAÇÃO MULTI-OBJETIVO
# -----------------------------------------------
MODO_OTIMIZACAO = "Balanced"
ALPHA_PESO_TEMPO = 0.5
TEMPO_MAXIMO_PERCURSO_SEGUNDOS = 1800
RISCO_MAXIMO_CELULA = 0.7


# ---------------------------
# PARÂMETROS GEOESPACIAIS
# ---------------------------
SRID = "EPSG:32629"
CELL_SIZE = 25
DIST_MAX = 36
LIMITE_INCLINACAO = 0.3
REF_X_GRID = 558454.219813
REF_Y_GRID = 4364491.49912
UTM_ZONE_NUMBER = 29
UTM_ZONE_LETTER = 'N'
SAVE_GPKL = False


# ---------------------------
# PARÂMETROS DE PATHFINDING
# ---------------------------
PONTO_INICIAL = Point(561269.219813, 4362861.49912)
PONTO_FINAL   = Point(559000.219813, 4360071.49912)
EPSILON_SIMP = 5.0
OBSTACLE_BUFFER_METERS = 1.6
CORNER_CUT_FACTOR = 0.3
NUM_CURVE_PTS_CORNER = 5
MIN_SEGMENT_LEN_SMOOTH = 0.5

# --------------------------------
# PARÂMETROS DE FORMAÇÃO TÁTICA (NOVO)
# --------------------------------
# Largura da formação do enxame de UGVs em metros.
# O risco será calculado com base no pior cenário encontrado nesta largura.
# Um valor de 0 desativa esta funcionalidade (comportamento de UGV único).
FORMATION_WIDTH_METERS = 300

# ----------------------------------------------------------------------
# PARÂMETROS DE OTIMIZAÇÃO AVANÇADA (DISCRETIZAÇÃO DE TEMPO)
# ----------------------------------------------------------------------
# Otimização mais poderosa para o modo MIN_RISCO_COM_TEMPO_MAX.
# Agrupa os caminhos em "caixas de tempo" para acelerar drasticamente a busca.
# Um valor mais pequeno dá mais precisão mas é mais lento.
# Um bom valor inicial é entre 5 a 15 segundos.
TIME_STEP_SECONDS = 10


# --- PARÂMETROS DE VELOCIDADE REALISTA ---
DOWNHILL_SPEED_MULTIPLIER = 1.3 
DOWNHILL_BRAKING_SLOPE = 0.35
DOWNHILL_BRAKING_PENALTY = 0.5

# ---------------------------
# PARÂMETROS MAVLINK/MISSÃO
# ---------------------------
MAVSDK_SERVER_ADDRESS = 'localhost'
MAVSDK_SERVER_PORT     = 50051
DEFAULT_RELATIVE_ALTITUDE = 1.0
UGV_SPEED               = 2.0
UGV_ACCEPTANCE_RADIUS   = 1.5

# ---------------------------
# CAMINHOS PARA PASTAS E FICHEIROS
# ---------------------------
DATA_DIR                = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR              = os.path.join(PROJECT_ROOT, "output")
IMAGE_DIR               = os.path.join(PROJECT_ROOT, "images")
OBSTACLES_SHP_FILENAME  = "obstaculos_v2.shp"
GRID_EXCEL_FILENAME     = "grelha_v2.xlsx"
WAYPOINTS_JSON_FILENAME = "waypoints.json"
RADAR_ICON_FILENAME     = "radar.png"
UNIT_ICON_FILENAME      = "unidade.png"

# --- CAMINHOS PARA OS FICHEIROS DE AMEAÇAS (NOVA ESTRUTURA) ---
# Ficheiro com as CARACTERÍSTICAS das ameaças (excel)
THREATS_EXCEL_FILENAME  = "threats.xlsx"
# Ficheiro com a PROBABILIDADE DE LOCALIZAÇÃO, gerado pela inteligência (csv)
LOCATION_PROB_FILENAME  = "posicao_prob.csv"
# Ficheiro JSON com as definições das formas de incerteza manual
THREATS_FORMAT_FILENAME = "threats_format.json"



OBSTACLES_SHP_PATH = os.path.join(DATA_DIR, OBSTACLES_SHP_FILENAME)
GRID_EXCEL_PATH    = os.path.join(DATA_DIR, GRID_EXCEL_FILENAME)
WAYPOINTS_JSON_PATH= os.path.join(OUTPUT_DIR, WAYPOINTS_JSON_FILENAME)
RADAR_ICON_PATH = os.path.join(IMAGE_DIR, RADAR_ICON_FILENAME)
UNIT_ICON_PATH  = os.path.join(IMAGE_DIR, UNIT_ICON_FILENAME)

# Caminhos completos para os ficheiros de ameaças
THREATS_EXCEL_PATH = os.path.join(DATA_DIR, THREATS_EXCEL_FILENAME)
LOCATION_PROB_PATH = os.path.join(DATA_DIR, LOCATION_PROB_FILENAME)
THREATS_FORMAT_PATH = os.path.join(DATA_DIR, THREATS_FORMAT_FILENAME)


# ---------------------------
# DICIONÁRIOS DE TERRENO (COS)
# ---------------------------
GRUPO_MAPPING        = {620:'A', 410:'B',420:'B',500:'B',
                            211:'C',212:'C',213:'C',
                            322:'D',321:'E',
                            311:'F',312:'F',313:'F',
                            100:'A'}
PENALIZACAO_EXPOSICAO  = {'A':0,'B':1,'C':2,'D':3,'E':4,'F':5}
PENALIZACAO_VELOCIDADE = {'A':0,'B':1,'C':2,'D':3,'E':4,'F':5}
GRUPO_CORES          = {'A':'dimgray','B':'lightgray','C':'lightgreen',
                             'D':'yellowgreen','E':'olive','F':'darkgreen'}
GRUPO_NUMERIC        = {'A':1,'B':2,'C':3,'D':4,'E':5,'F':6}
GRUPO_LABELS         = {
    1: 'A: Paved Areas',  # Roads, infrastructure, paved areas. Good trafficability, poor concealment.
    2: 'B: Urban Areas',      # Built-Up Areas (BUAs). Complex structures, restricted movement, potential for ambush.
    3: 'C: Openfields',     # Farmland, fields. Excellent lines of sight, poor cover, high exposure.
    4: 'D: Light Vegetation',    # Sparse vegetation. Offers partial concealment, slightly impeded movement.
    5: 'E: Dense Scrub',       # Thickets, dense undergrowth. Good concealment, significantly impeded movement.
    6: 'F: Forest' 
}

# ----------------------------------------------------------
# PARÂMETROS DO MODELO DE PROBABILIDADE DE DETEÇÃO (Pd)
# ----------------------------------------------------------
THREAT_DEFAULT_DETECTION_RANGE_M = 500.0
THREAT_DEFAULT_IMPACT = 0.9
PLATEAU_FRAC = 0.25
PD_DECAY_POWER = 2.0

# --- PARÂMETRO DE CALIBRAÇÃO DE RISCO ---
RISK_SCALING_FACTOR_K = 0.05

# ---------------------------
# PARÂMETROS DE VISUALIZAÇÃO GERAL
# ---------------------------
RESOLUTION_3D    = 400
EXAGGERATION_3D  = 2.0
PATH_OFFSET_3D   = 10.0
BEAM_HEIGHT_3D   = 1000.0

# ---------------------------
# PARÂMETROS/TRIGGERS VISUALIZAÇÕES
# ---------------------------
PLOT_SHOW_THREATS = True
PLOT_TYPE_2D      = 'RISK'
PLOT_TYPE_3D      = 'RISK'
ENABLE_INTERACTIVE_VIZ = True

# ---------------------------
# CONFIGURAÇÕES VISUAIS AMEAÇAS
# ---------------------------
THREAT_ICON_ZOOM_2D      = 0.8
THREAT_MARKER_COLOR_2D = 'red'
THREAT_MARKER_RADAR_STYLE = '^'
THREAT_MARKER_UNIT_STYLE  = 'v'
THREAT_MARKER_SIZE_2D  = 100
THREAT_MARKER_EDGECOLOR_2D = 'black'

THREAT_RANGE_COLOR_2D    = 'red'
THREAT_RANGE_ALPHA_2D    = 0.25
THREAT_RANGE_LINESTYLE_2D= '--'
THREAT_RANGE_LINEWIDTH_2D= 1.5

THREAT_MARKER_COLOR_3D     = 'red'
THREAT_MARKER_RADAR_STYLE_3D = '^'
THREAT_MARKER_UNIT_STYLE_3D  = 'v'
THREAT_MARKER_SIZE_3D      = 150
THREAT_MARKER_EDGECOLOR_3D = 'black'
THREAT_MARKER_LINEWIDTH_3D = 1.0
THREAT_MARKER_OFFSET_Z_3D  = 25

PLOT_SHOW_THREAT_RANGE_3D  = True
THREAT_RANGE_COLOR_3D      = 'yellow'
THREAT_RANGE_LINESTYLE_3D  = '--'
THREAT_RANGE_LINEWIDTH_3D  = 1.5
THREAT_RANGE_POINTS_3D     = 50
THREAT_RANGE_ALPHA_3D      = 1.0


# ── Dinâmico (patches locais) ──────────────────────────────────────────────
# Ativa/desativa todo o mecanismo de replaneamento local
# (detetar ameaça → definir janela → correr planners → fundir patch).
ENABLE_DYNAMIC_PATCHING = True

# Margem (em metros) adicionada ao alcance da ameaça para considerar que o trigger disparou.
# Regra: o trigger ocorre quando dist_min(CORE, ameaça) <= Alcance_m + DYNAMIC_DEFAULT_TRIGGER_M.
# ↑ Maior valor => ameaça “dispara” mais cedo/mais longe (comportamento mais conservador).
DYNAMIC_DEFAULT_TRIGGER_M = 400.0

# “Guarda” longitudinal (m) em torno da zona de influência da ameaça para definir a janela [entry, exit].
# Entra na conta: r_influence = Alcance_m + (FORMATION_WIDTH_METERS/2) + PATCH_GUARD_METERS
# ↑ Maior valor => janela de patch mais comprida (mais contexto; subgrafo maior).
PATCH_GUARD_METERS = 100.0

# Largura lateral (m) do corredor usado para extrair o subgrafo da janela.
# É, na prática, o semi-raio do buffer do troço CORE entre entry e exit.
# ↑ Maior valor => corredor mais largo (mais nós/arestas; planners têm mais opções, mas fica mais pesado).
PATCH_LATERAL_BUFFER_METERS = 400.0

# Folga relativa de tempo para o orçamento local dos planners.
# budget_local = tempo_do_troço_CORE * (1.0 + TRUNCATION_DELTA)
# Ex.: 0.20 => os planners podem gastar até +20% do tempo do troço original daquele segmento.
TRUNCATION_DELTA = 0.60  # 20% de folga

# Epsilon numérico para “travar” o risco em [0, 1 - EPS_RISK_FOR_LOG] antes de aplicar custo log.
# Evita log(+∞) quando risco ≈ 1.0. Normalmente não é preciso mexer.
EPS_RISK_FOR_LOG = 1e-9

# Liga/desliga cada planner local. Os três podem correr na mesma janela;
# o selecionador escolhe o que tiver menor risco-log (em caso de empate, menor tempo).
PLANNERS_ENABLED = {
    "DSTAR_LITE": True,  # D* Lite (minimal/one-shot) → foca-se em tempo com penalização suave de risco
    "LTA_STAR": True,    # LTA* (minimal)           → minimiza risco-log; rejeita se exceder o budget local
    "APULSE_LTA": True,  # APULSE local com orçamento → minimiza risco-log respeitando o budget de tempo
}

# Ficheiro Excel das ameaças dinâmicas (colunas: ID_Ameaca, UTM_X, UTM_Y, Impacto, Alcance_m, Tipo, path_progress).
DYNAMIC_THREATS_FILENAME = "dynamic_threats.xlsx"

DYNAMIC_THREATS_EXCEL_PATH = os.path.join(DATA_DIR, DYNAMIC_THREATS_FILENAME)

# Percentagem do percurso CORE “já percorrida” na simulação offline (0.0–1.0).
# Só entram as ameaças com path_progress <= DYN_SIM_PROGRESS.
# 1.0 => considera todas (bom para testes); 0.6 => só até 60% do caminho.
DYN_SIM_PROGRESS = 1.0  # 0..1

DYNAMIC_OBSTACLES_EXCEL_PATH = r"C:\Users\nunos\Desktop\ARGUS\data\dynamic_obstacles.xlsx"
DYNAMIC_OBSTACLE_TRIGGER_EXTRA_M = 200.0  # margem para o trigger vs caminho
REMOVE_NODES_INSIDE = True                # além de remover arestas, remove nós no interior