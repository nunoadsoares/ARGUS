# ARGUS Mission Planner - Graphical User Interface
# Utilizes Streamlit for an interactive and fully configurable UI.
# COMMANDER'S EDITION v15.0: Full per-threat parameterization and data editor.

import streamlit as st
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon as PolyPatch
from shapely.geometry import Point, box
from shapely.affinity import scale, rotate, translate
import os
import zipfile
import tempfile
import traceback
import base64
import pandas as pd
import numpy as np
import sys
import time

# --- Key Modules from the ARGUS Project ---
try:
    import config
    import main
    from argus_core import localization_distribution as ld
except ImportError as e:
    st.error(f"Critical Error importing Argus modules: {e}")
    st.info("Please ensure you are running 'streamlit run app.py' from the root 'ARGUS' project folder.")
    st.stop()

# --- External Libraries ---
try:
    import utm
except ImportError:
    st.error("Library 'utm' not found. Please install it with: pip install utm")
    st.stop()


# -----------------------------------------------------------------------------
# PAGE CONFIGURATION AND TACTICAL STYLING
# -----------------------------------------------------------------------------

st.set_page_config(layout="wide", page_title="ARGUS Mission Planner", page_icon="🛰️")

# --- Tactical Color Scheme ---
PRIMARY_COLOR = "#00FF41"  # Bright Green
BACKGROUND_COLOR = "#101010"
SECONDARY_BACKGROUND_COLOR = "#1E1E1E"
TEXT_COLOR = "#FAFAFA"
SECONDARY_TEXT_COLOR = "#A0A0A0"

# --- Apply Custom CSS for a Professional "Commander" Look ---
def apply_custom_styling():
    st.markdown(f"""
    <style>
        .stApp {{ background-color: {BACKGROUND_COLOR}; color: {TEXT_COLOR}; }}
        h1, h2, h3 {{ color: {TEXT_COLOR}; }}
        .st-emotion-cache-163ttbj {{ background-color: {SECONDARY_BACKGROUND_COLOR}; border-right: 1px solid {PRIMARY_COLOR}55; }}
        .stButton > button {{ background-color: transparent; color: {PRIMARY_COLOR}; border: 1px solid {PRIMARY_COLOR}; }}
        .stButton > button:hover {{ background-color: {PRIMARY_COLOR}; color: {BACKGROUND_COLOR}; border-color: {PRIMARY_COLOR}; }}
        .stButton[data-testid="stButton-primary"] > button {{ background-color: {PRIMARY_COLOR}; color: {BACKGROUND_COLOR}; font-weight: bold; }}
        .stButton[data-testid="stButton-primary"] > button:hover {{ background-color: transparent; color: {PRIMARY_COLOR}; }}
        .stMetric > div[data-testid="stMetricValue"] {{ color: {PRIMARY_COLOR}; font-size: 1.8em; }}
        .stTabs [data-baseweb="tab-list"] button[aria-selected="true"] {{ color: {PRIMARY_COLOR}; border-bottom-color: {PRIMARY_COLOR}; }}
    </style>
    """, unsafe_allow_html=True)

apply_custom_styling()


# --- Matplotlib Global Theme Configuration ---
plt.style.use('dark_background')
plt.rcParams.update({
    'figure.facecolor': BACKGROUND_COLOR, 'axes.facecolor': SECONDARY_BACKGROUND_COLOR,
    'axes.labelcolor': TEXT_COLOR, 'xtick.color': SECONDARY_TEXT_COLOR,
    'ytick.color': SECONDARY_TEXT_COLOR, 'text.color': TEXT_COLOR,
    'grid.color': '#444444', 'grid.linestyle': '--',
    'legend.facecolor': '#333333', 'legend.edgecolor': 'white'
})


# -----------------------------------------------------------------------------
# SUPPORT LOGIC AND HELPER FUNCTIONS
# -----------------------------------------------------------------------------

def handle_zip_upload(zip_file):
    """Extracts a .zip file to a temporary directory and returns the .shp path."""
    try:
        temp_dir = tempfile.mkdtemp(prefix="argus_shp_")
        with zipfile.ZipFile(zip_file, 'r') as zf:
            zf.extractall(temp_dir)
        shp_files = [f for f in os.listdir(temp_dir) if f.endswith('.shp')]
        if not shp_files:
            st.error("The uploaded .zip file does not contain a .shp file.")
            return None
        return os.path.join(temp_dir, shp_files[0])
    except Exception as e:
        st.error(f"Failed to process the .zip file: {e}")
        return None

def get_image_as_base64(path):
    """Converts a local image to a base64 string."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

def generate_waypoints_file_content(waypoints):
    """Gera conteúdo QGC WPL 110 para .waypoints (formato QGroundControl)."""
    if not waypoints:
        return ""
    linhas = ["QGC WPL 110"]
    for idx, wp in enumerate(waypoints):
        seq = idx
        current = 1 if idx == 0 else 0
        frame = 0          # QGC Global frame (alinha com o teu exemplo)
        command = 16       # NAV_WAYPOINT
        autocontinue = 1
        # parâmetros como inteiros "0" (tal como no exemplo alvo)
        p1 = p2 = p3 = p4 = 0
        lat = float(wp["latitude"])
        lon = float(wp["longitude"])
        alt = float(wp["altitude"])
        linha = (
            f"{seq}\t{current}\t{frame}\t{command}\t"
            f"{p1}\t{p2}\t{p3}\t{p4}\t"
            f"{lat:.8f}\t{lon:.8f}\t{alt:.2f}\t{autocontinue}"
        )
        linhas.append(linha)
    return "\n".join(linhas)


def create_mission_editor_plot(threat_df, mission_points, grid_bounds):
    """
    Creates a matplotlib plot visualizing threat reference points and their uncertainty zones,
    using the full hybrid logic for all shapes.
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    # Apply tactical theme
    fig.patch.set_facecolor(SECONDARY_BACKGROUND_COLOR)
    ax.set_facecolor(SECONDARY_BACKGROUND_COLOR)
    ax.tick_params(axis='x', colors=SECONDARY_TEXT_COLOR, rotation=45)
    ax.tick_params(axis='y', colors=SECONDARY_TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color('#555555')

    if threat_df is not None and not threat_df.empty:
        for _, row in threat_df.iterrows():
            threat_type = row.get('Tipo', 'Threat')
            threat_id = row.get('ID_Ameaca', 'N/A')
            if pd.notna(row.get('UTM_X')) and pd.notna(row.get('UTM_Y')):
                center_point = Point(row['UTM_X'], row['UTM_Y'])
                ax.scatter(center_point.x, center_point.y, c=PRIMARY_COLOR, s=80,
                           label=f"{str(threat_type).capitalize()} {threat_id}",
                           edgecolors='black', zorder=5)
                ax.text(center_point.x, center_point.y + 70, f"{threat_id}", color=TEXT_COLOR,
                        ha='center', zorder=6, fontsize=9)

                uncertainty_source = row.get('uncertainty_source', 'intelligence')

                if uncertainty_source == 'manual':
                    dist_id = row.get('Distribution_ID', 'POINT')
                    params = row.get('Distribution_Params', {})
                    if not isinstance(params, dict):
                        params = {}
                    geom = ld.get_distribution_geometry(center_point, dist_id, params)
                    if not geom.is_empty and geom.geom_type != 'Point':
                        patch = PolyPatch(np.array(geom.exterior.coords), closed=True,
                                          color=PRIMARY_COLOR, alpha=0.25, zorder=1)
                        ax.add_patch(patch)
                else:  # 'intelligence' (default)
                    shape_type = str(row.get('Incerteza_Forma', 'GAUSSIAN')).upper()
                    param1 = row.get('Incerteza_Param1', 250.0)
                    param2 = row.get('Incerteza_Param2', 0)
                    rotation = row.get('Incerteza_Rotacao', 0)

                    if shape_type in ['GAUSSIANA', 'GAUSSIAN']:
                        sigma = float(param1)
                        for i, alpha in zip([3, 2, 1], [0.08, 0.12, 0.20]):
                            radius = i * sigma
                            circle = Circle((center_point.x, center_point.y), radius,
                                            color=PRIMARY_COLOR, alpha=alpha, zorder=1,
                                            linestyle='--' if i > 1 else '-')
                            ax.add_patch(circle)
                    elif shape_type in ['RETANGULO', 'RECTANGLE', 'ELIPSE', 'ELLIPSE']:
                        shape_geom = None
                        if shape_type in ['RETANGULO', 'RECTANGLE']:
                            width, height = float(param1), float(param2)
                            shape_geom = box(-width/2, -height/2, width/2, height/2)
                        elif shape_type in ['ELIPSE', 'ELLIPSE']:
                            rx, ry = float(param1), float(param2)
                            shape_geom = Point(0, 0).buffer(1)
                            shape_geom = scale(shape_geom, xfact=rx, yfact=ry)

                        if shape_geom:
                            rotated_shape = rotate(shape_geom, angle=rotation, origin='center')
                            final_shape = translate(rotated_shape, xoff=center_point.x, yoff=center_point.y)
                            patch = PolyPatch(np.array(final_shape.exterior.coords), closed=True,
                                              color=PRIMARY_COLOR, alpha=0.25, zorder=1)
                            ax.add_patch(patch)

    # Plot Mission Start/End Points
    ax.scatter(mission_points['start'].x, mission_points['start'].y, c=PRIMARY_COLOR,
               marker='P', s=150, label='Start Point', edgecolors='black', zorder=4)
    ax.scatter(mission_points['end'].x, mission_points['end'].y, c='#FF4747',
               marker='X', s=150, label='End Point', edgecolors='black', zorder=4)

    if grid_bounds:
        ax.set_xlim(grid_bounds['x_min'], grid_bounds['x_max'])
        ax.set_ylim(grid_bounds['y_min'], grid_bounds['y_max'])

    ax.set_title("Tactical Mission Editor", color=TEXT_COLOR, fontsize=16)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, linestyle='--', alpha=0.3)

    return fig

def ensure_threat_columns(df):
    """
    Ensures the threat DataFrame has all required columns for editing,
    populating from config.py defaults if missing.
    This enables per-threat parameterization.
    """
    if df is None:
        # Create an empty df with correct columns if none exists
        cols = ['ID_Ameaca', 'Tipo', 'UTM_X', 'UTM_Y', 
                'Incerteza_Forma', 'Incerteza_Param1', 'Incerteza_Param2', 'Incerteza_Rotacao',
                'Impacto', 'Alcance_m', 'Pd_Plateau_Frac', 'Pd_Decay_Power']
        df = pd.DataFrame(columns=cols)
        return df

    # --- Colunas de ID (essenciais) ---
    if 'ID_Ameaca' not in df.columns:
        df['ID_Ameaca'] = [f"T{i+1}" for i in range(len(df))]
    if 'Tipo' not in df.columns:
        df['Tipo'] = 'Threat'
    
    # --- Coordenadas (essenciais) ---
    if 'UTM_X' not in df.columns: df['UTM_X'] = config.PONTO_INICIAL.x
    if 'UTM_Y' not in df.columns: df['UTM_Y'] = config.PONTO_INICIAL.y

    # --- Parâmetros de Incerteza (do plot) ---
    if 'Incerteza_Forma' not in df.columns: df['Incerteza_Forma'] = 'GAUSSIAN'
    if 'Incerteza_Param1' not in df.columns: df['Incerteza_Param1'] = 250.0
    if 'Incerteza_Param2' not in df.columns: df['Incerteza_Param2'] = 0.0
    if 'Incerteza_Rotacao' not in df.columns: df['Incerteza_Rotacao'] = 0.0

    # --- Parâmetros de Deteção (do config.py) ---
    if 'Impacto' not in df.columns:
        df['Impacto'] = config.THREAT_DEFAULT_IMPACT
    if 'Alcance_m' not in df.columns:
        df['Alcance_m'] = config.THREAT_DEFAULT_DETECTION_RANGE_M
    
    # --- Parâmetros de Modelo Pd (do config.py) ---
    if 'Pd_Plateau_Frac' not in df.columns:
        df['Pd_Plateau_Frac'] = config.PLATEAU_FRAC
    if 'Pd_Decay_Power' not in df.columns:
        df['Pd_Decay_Power'] = config.PD_DECAY_POWER
        
    return df


# -----------------------------------------------------------------------------
# SESSION STATE INITIALIZATION
# -----------------------------------------------------------------------------
if 'threat_df' not in st.session_state: st.session_state.threat_df = None
if 'grid_bounds' not in st.session_state: st.session_state.grid_bounds = None
if 'mission_points' not in st.session_state:
    st.session_state.mission_points = {"start": config.PONTO_INICIAL, "end": config.PONTO_FINAL}
if 'analysis_results' not in st.session_state: st.session_state.analysis_results = None
if 'dist_formats' not in st.session_state:
    st.session_state.dist_formats = ld.load_distribution_formats()

# -----------------------------------------------------------------------------
# SIDEBAR / CONTROL PANEL
# -----------------------------------------------------------------------------
with st.sidebar:
    logo_path = os.path.join(config.PROJECT_ROOT, "Logo", "arguslogo.png")
    logo_base64 = get_image_as_base64(logo_path)
    if logo_base64:
        st.markdown(
            f'<div style="text-align: center;"><img src="data:image/png;base64,{logo_base64}" alt="Argus Logo" width=80%></div>',
            unsafe_allow_html=True
        )

    st.title("Control Panel")

    st.header("1. Mission Files", anchor=False)
    fich_terreno_up = st.file_uploader("Terrain Grid (.xlsx)", type="xlsx")
    fich_obstaculos_zip = st.file_uploader("Obstacles (.zip)", type="zip")
    fich_ameacas_up = st.file_uploader("Threat Characteristics (.xlsx)", type="xlsx")
    fich_localizacao_up = st.file_uploader("Intel Location Probability (.csv)", type="csv")
    st.info("If no files are uploaded, default files from the 'data' directory will be used.")

    grid_file_to_load = fich_terreno_up if fich_terreno_up else config.GRID_EXCEL_PATH
    try:
        grid_df = pd.read_excel(grid_file_to_load)
        st.session_state.grid_bounds = {
            'x_min': grid_df['POINT_X'].min(), 'x_max': grid_df['POINT_X'].max(),
            'y_min': grid_df['POINT_Y'].min(), 'y_max': grid_df['POINT_Y'].max()
        }
    except Exception as e:
        st.error(f"Could not read grid boundaries: {e}")
        st.session_state.grid_bounds = None

    st.header("2. Route Optimization", anchor=False)
    modo_otimizacao = st.selectbox(
        "Optimization Mode",
        ["Balanced", "Safe--within--time", "Fast--within--risk"],
        index=["Balanced", "Safe--within--time", "Fast--within--risk"].index(config.MODO_OTIMIZACAO),
        help="Select the pathfinding strategy."
    )
    config.MODO_OTIMIZACAO = modo_otimizacao
    if modo_otimizacao == "Balanced":
        config.ALPHA_PESO_TEMPO = st.slider(
            "Weight (α) Time vs. Risk", 0.0, 1.0, config.ALPHA_PESO_TEMPO, 0.05,
            help="0.0 = Maximum Safety; 1.0 = Maximum Speed."
        )
    elif modo_otimizacao == "Safe--within--time":
        config.TEMPO_MAXIMO_PERCURSO_SEGUNDOS = st.number_input(
            "Max Time (minutes)", min_value=1, value=int(config.TEMPO_MAXIMO_PERCURSO_SEGUNDOS / 60)
        ) * 60
    elif modo_otimizacao == "Fast--within--risk":
        config.RISCO_MAXIMO_CELULA = st.slider("Max Cell Risk", 0.0, 1.0, config.RISCO_MAXIMO_CELULA, 0.05)

    st.divider()
    st.subheader("Formation Configuration")
    tooltip_formacao = "Defines the total width occupied by the UGV swarm. Risk will be calculated for the most exposed point within this width."
    config.FORMATION_WIDTH_METERS = st.slider("Formation Width (meters)", 0, 1000, config.FORMATION_WIDTH_METERS, 10, help=tooltip_formacao)
    st.divider()

    with st.expander("🛠️ Advanced Settings", expanded=False):
        st.subheader("Pathfinding Parameters")
        config.DIST_MAX = st.slider("Neighborhood Distance (m)", 10, 100, config.DIST_MAX)
        config.LIMITE_INCLINACAO = st.slider("Slope Limit", 0.0, 1.0, config.LIMITE_INCLINACAO, format="%.2f")
        
        st.subheader("Cumulative Risk Calibration")
        tooltip_k = "Factor that calibrates sensitivity to risk exposure. Low values are more 'tolerant', high values are more 'sensitive'."
        config.RISK_SCALING_FACTOR_K = st.slider("Sensitivity Factor (k)", 0.0, 0.5, config.RISK_SCALING_FACTOR_K, 0.01, help=tooltip_k, format="%.2f")
        
        st.subheader("Detection Model Defaults (Pd)")
        tooltip_pd = "Default parameters for the detection model. Can be overridden per-threat in the Tactical Editor."
        config.THREAT_DEFAULT_IMPACT = st.slider("Default Impact", 0.0, 1.0, config.THREAT_DEFAULT_IMPACT, 0.05, help=tooltip_pd)
        config.THREAT_DEFAULT_DETECTION_RANGE_M = st.number_input("Default Range (m)", 0, 10000, int(config.THREAT_DEFAULT_DETECTION_RANGE_M), 50, help=tooltip_pd)
        config.PLATEAU_FRAC = st.slider("Pd Plateau Fraction", 0.0, 1.0, config.PLATEAU_FRAC, 0.01, help=tooltip_pd)
        config.PD_DECAY_POWER = st.slider("Pd Decay Power", 1.0, 5.0, config.PD_DECAY_POWER, 0.1, help=tooltip_pd)

        st.subheader("Visualization Parameters")
        config.RESOLUTION_3D = st.slider("3D Resolution", 50, 500, config.RESOLUTION_3D)
        config.EXAGGERATION_3D = st.slider("3D Vertical Exaggeration", 1.0, 10.0, config.EXAGGERATION_3D)
        
        st.subheader("Mission Export Settings")
        config.UTM_ZONE_NUMBER = st.number_input("UTM Zone Number", min_value=1, max_value=60, value=getattr(config, "UTM_ZONE_NUMBER", 29))
        config.UTM_ZONE_LETTER = st.text_input("UTM Zone Letter", value=getattr(config, "UTM_ZONE_LETTER", "T"), max_chars=1)

    st.header("3. Tactical Editor", anchor=False)
    if st.session_state.grid_bounds is not None:
        with st.expander("Adjust Mission Points & Threats", expanded=True):
            bounds = st.session_state.grid_bounds

            # --- Carregar e garantir colunas do threat_df ---
            if fich_ameacas_up:
                try:
                    df = pd.read_excel(fich_ameacas_up)
                    st.session_state.threat_df = ensure_threat_columns(df)
                except Exception as e:
                    st.error(f"Error reading threat file: {e}")
            elif st.session_state.threat_df is None:
                if os.path.exists(config.THREATS_EXCEL_PATH):
                    try:
                        df = pd.read_excel(config.THREATS_EXCEL_PATH)
                        st.session_state.threat_df = ensure_threat_columns(df)
                    except Exception as e:
                        st.error(f"Error reading default threat file: {e}")
                else:
                    # Se não houver ficheiro, cria um df vazio editável
                    st.session_state.threat_df = ensure_threat_columns(None)
            # --- Fim ---

            st.markdown("**Mission Waypoints**")
            p_ini_x = st.slider("Start X", float(bounds['x_min']), float(bounds['x_max']), st.session_state.mission_points['start'].x)
            p_ini_y = st.slider("Start Y", float(bounds['y_min']), float(bounds['y_max']), st.session_state.mission_points['start'].y)
            p_fim_x = st.slider("End X", float(bounds['x_min']), float(bounds['x_max']), st.session_state.mission_points['end'].x)
            p_fim_y = st.slider("End Y", float(bounds['y_min']), float(bounds['y_max']), st.session_state.mission_points['end'].y)
            st.session_state.mission_points['start'] = Point(p_ini_x, p_ini_y)
            st.session_state.mission_points['end'] = Point(p_fim_x, p_fim_y)
            config.PONTO_INICIAL = st.session_state.mission_points['start']
            config.PONTO_FINAL = st.session_state.mission_points['end']

            st.markdown("**Threat Editor (Per-Threat Parameters)**")
            if st.session_state.threat_df is not None:
                # --- INÍCIO: NOVO EDITOR DE AMEAÇAS ---
                edited_df = st.data_editor(
                    st.session_state.threat_df,
                    num_rows="dynamic",
                    column_config={
                        "UTM_X": st.column_config.NumberColumn(format="%.2f"),
                        "UTM_Y": st.column_config.NumberColumn(format="%.2f"),
                        "Incerteza_Forma": st.column_config.SelectboxColumn(
                            options=["GAUSSIAN", "RECTANGLE", "ELLIPSE", "POINT"]
                        ),
                        "Incerteza_Param1": st.column_config.NumberColumn(label="Param 1 (σ/Width/Rx)", format="%.1f"),
                        "Incerteza_Param2": st.column_config.NumberColumn(label="Param 2 (Height/Ry)", format="%.1f"),
                        "Incerteza_Rotacao": st.column_config.NumberColumn(label="Rotation (°)", format="%.1f"),
                        "Impacto": st.column_config.NumberColumn(format="%.2f", min_value=0.0, max_value=1.0),
                        "Alcance_m": st.column_config.NumberColumn(label="Range (m)", format="%.1f"),
                        "Pd_Plateau_Frac": st.column_config.NumberColumn(label="Pd Plateau", format="%.2f", min_value=0.0, max_value=1.0),
                        "Pd_Decay_Power": st.column_config.NumberColumn(label="Pd Decay", format="%.2f", min_value=1.0),
                    },
                    use_container_width=True,
                    height=300
                )
                # Guardar as edições de volta no session_state
                st.session_state.threat_df = edited_df
                # --- FIM: NOVO EDITOR DE AMEAÇAS ---
            else:
                st.info("Upload a threat file or run analysis to load default threats.")


            st.divider()
            st.pyplot(create_mission_editor_plot(st.session_state.threat_df, st.session_state.mission_points, bounds), use_container_width=True)
    else:
        st.warning("Upload a terrain grid file to activate the tactical editor.")

    st.divider()

    if st.button("🚀 Run ARGUS Analysis", use_container_width=True, type="primary"):
        # Usar o threat_df do session_state (que pode ter sido editado)
        if st.session_state.threat_df is not None and not st.session_state.threat_df.empty:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx", prefix="threats_") as tmp:
                st.session_state.threat_df.to_excel(tmp.name, index=False)
                config.THREATS_EXCEL_PATH = tmp.name
        else:
            # Se não houver df, usa o ficheiro carregado (se houver) ou o default
            config.THREATS_EXCEL_PATH = fich_ameacas_up or config.THREATS_EXCEL_PATH

        config.GRID_EXCEL_PATH = fich_terreno_up or config.GRID_EXCEL_PATH
        config.LOCATION_PROB_PATH = fich_localizacao_up or os.path.join(config.DATA_DIR, "posicao_prob.csv")
        if fich_obstaculos_zip:
            shp_path = handle_zip_upload(fich_obstaculos_zip)
            if shp_path:
                config.OBSTACLES_SHP_PATH = shp_path

        try:
            with st.spinner('Calculating optimal route... This may take a moment.'):
                st.session_state.analysis_results = main.main_calculo_rota_e_risco(
                    formation_width=config.FORMATION_WIDTH_METERS
                )
        except Exception as e:
            st.error(f"An error occurred during the analysis: {e}")
            st.code(traceback.format_exc())
            st.session_state.analysis_results = None

# -----------------------------------------------------------------------------
# MAIN RESULTS AREA
# -----------------------------------------------------------------------------
st.title("ARGUS Mission Planner")
if st.session_state.analysis_results:
    results = st.session_state.analysis_results

    if not results.get("sucesso"):
        st.error("Failed to find a viable path with the defined parameters. Please adjust the constraints.")
    else:
        st.success("Analysis complete. Review the mission plan below.")
        if results.get("constraint_violated"):
            st.warning("Warning: An optimization constraint was not met! The presented route is the best alternative found.")

        metrics = results.get("metricas", {})
        figures = results.get("figuras", {})
        detailed_analysis = results.get("detailed_analysis", {})

        st.header("Mission Key Performance Indicators (KPIs)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Distance", f"{metrics.get('dist_total', 0) / 1000:.2f} km")
        c2.metric("Estimated Time", metrics.get('tempo_estimado', "0m 0s"))
        c3.metric("Survival Probability", f"{metrics.get('prob_sobrevivencia', 0):.2%}")
        c4.metric("Total Mission Risk", f"{metrics.get('risco_total_percurso', 0):.2%}")

        st.divider()

        tab1, tab2, tab3, tab4 = st.tabs(["▶ Mission Overview", "📈 Route Analytics", "🌍 3D Visualization", "🔄 Dynamic Re-Planning"])

        with tab1:
            st.subheader("Comprehensive Tactical Visualization")
            col1, col2 = st.columns(2)
            with col1:
                if "fig_2d_risk" in figures and figures.get("fig_2d_risk") is not None:
                    st.pyplot(figures.get("fig_2d_risk"), use_container_width=True)
            with col2:
                if "fig_2d_cos" in figures and figures.get("fig_2d_cos") is not None:
                    st.pyplot(figures.get("fig_2d_cos"), use_container_width=True)

        with tab2:
            st.subheader("Detailed Route Analysis")

            st.markdown("**Altitude Profile**")
            if "fig_profile" in figures and figures.get("fig_profile") is not None:
                st.pyplot(figures.get("fig_profile"), use_container_width=True)
            else:
                st.info("Altitude profile is not available.")

            st.divider()

            c1_det, c2_det = st.columns(2)
            with c1_det:
                st.markdown("**Risk & Exposure Analysis**")
                st.metric("Average Point Risk", f"{detailed_analysis.get('avg_risk', 0):.3f}")
                st.metric("Maximum Point Risk", f"{detailed_analysis.get('max_risk_point', 0):.3f}")
                risk_df = pd.DataFrame.from_dict(detailed_analysis.get('risk_exposure', {}), orient='index', columns=['Distance (m)', 'Percentage (%)'])
                st.dataframe(risk_df.style.format({'Distance (m)': '{:.1f}', 'Percentage (%)': '{:.1f}%'}), use_container_width=True)

            with c2_det:
                st.markdown("**Terrain & Slope Analysis**")
                st.metric("Average Slope", f"{detailed_analysis.get('avg_slope', 0):.1f}%")
                st.metric("Maximum Slope", f"{detailed_analysis.get('max_slope', 0):.1f}%")
                terrain_df = pd.DataFrame.from_dict(detailed_analysis.get('terrain_composition', {}), orient='index', columns=['Distance (m)', 'Percentage (%)'])
                st.dataframe(terrain_df.style.format({'Distance (m)': '{:.1f}', 'Percentage (%)': '{:.1f}%'}), use_container_width=True)

            if 'cpa_analysis' in detailed_analysis:
                st.divider()
                st.markdown("**Closest Point of Approach (CPA) to Threats**")
                cpa_df = pd.DataFrame(detailed_analysis.get('cpa_analysis', []))
                if not cpa_df.empty:
                    cpa_df.rename(columns={'Ameaça': 'Threat', 'Dist. Mínima (CPA)': 'CPA Distance (m)'}, inplace=True)
                    st.dataframe(cpa_df.style.format({'CPA Distance (m)': '{:.1f}'}), use_container_width=True)

            st.divider()

            # --- FINAL WAYPOINTS EXPORT (QGC FORMAT) ---
            waypoints_to_export = results.get("waypoints_for_export")
            export_is_possible = bool(waypoints_to_export)

            waypoints_content = ""
            if export_is_possible:
                waypoints_content = generate_waypoints_file_content(waypoints_to_export)

            _, col_dl_center, _ = st.columns([1, 2, 1])
            with col_dl_center:
                st.download_button(
                    "⬇️ Download FINAL Mission (.waypoints)",
                    data=waypoints_content,
                    file_name="argus_mission_final.waypoints",
                    mime="text/plain",
                    use_container_width=True,
                    disabled=not export_is_possible
                )
                if not export_is_possible:
                    st.warning(
                        "Waypoint export is unavailable. Please ensure UTM settings are correct in 'Advanced Settings' and re-run the analysis.",
                        icon="⚠️"
                    )
            # --- END ---

        with tab3:
            st.subheader("Immersive 3D Terrain Visualization")
            col3d1, col3d2 = st.columns(2)
            with col3d1:
                if "fig_3d_risk" in figures and figures.get("fig_3d_risk") is not None:
                    st.pyplot(figures.get("fig_3d_risk"), use_container_width=True)
            with col3d2:
                if "fig_3d_cos" in figures and figures.get("fig_3d_cos") is not None:
                    st.pyplot(figures.get("fig_3d_cos"), use_container_width=True)

        with tab4:
            st.subheader("Dynamic Threat Response Analysis")
            dyn_info = results.get("dynamic_patch")
            if dyn_info and dyn_info.get("applied"):
                st.success(f"Dynamic Re-planning Executed. Reason: {dyn_info.get('reason','')}")

                if dyn_info.get("fig_cmp") is not None:
                    st.pyplot(dyn_info["fig_cmp"], use_container_width=True)
                else:
                    st.info("Comparison figure is not available.")

                st.markdown("**Pre vs. Post-Patch Metrics**")
                cpre, cpos = st.columns(2)
                pre = dyn_info.get("metrics_pre") or {}
                pos = dyn_info.get("metrics_post") or pre

                with cpre:
                    st.markdown("**ORIGINAL (CORE) PATH**")
                    st.metric("Distance", f"{pre.get('dist_m', 0):.1f} m")
                    st.metric("Time", f"{pre.get('time_s', 0):.0f} s")
                    st.metric("Survival Probability", f"{pre.get('ps', 1.0):.2%}")
                    st.metric("Risk (log)", f"{pre.get('risk_log', 0):.3f}")

                with cpos:
                    st.markdown("**FINAL (PATCHED) PATH**")
                    st.metric("Distance", f"{pos.get('dist_m', 0):.1f} m", delta=f"{pos.get('dist_m', 0) - pre.get('dist_m', 0):.1f} m")
                    st.metric("Time", f"{pos.get('time_s', 0):.0f} s", delta=f"{pos.get('time_s', 0) - pre.get('time_s', 0):.1f} s")
                    st.metric("Survival Probability", f"{pos.get('ps', 1.0):.2%}", delta=f"{(pos.get('ps', 1.0) - pre.get('ps', 1.0))*100:.2f}%")
                    st.metric("Risk (log)", f"{pos.get('risk_log', 0):.3f}", delta=f"{pos.get('risk_log', 0) - pre.get('risk_log', 0):.3f}")

                if dyn_info.get("patch_summaries"):
                    st.markdown("**Applied Patches Summary**")
                    summary_df = pd.DataFrame(dyn_info["patch_summaries"])
                    summary_df.rename(columns={'threat_id': 'Threat ID', 'algo': 'Algorithm', 'risk_log': 'Risk (log)', 'time_s': 'Time (s)'}, inplace=True)
                    st.dataframe(summary_df.style.format({'Risk (log)': '{:.3f}', 'Time (s)': '{:.1f}'}), use_container_width=True)

            elif dyn_info:
                st.info(f"No dynamic changes were applied. Reason: {dyn_info.get('reason','N/A')}")
            else:
                st.info("Dynamic re-planning module was not executed or produced no output.")

else:
    st.info("Welcome to the ARGUS Mission Planner. Please configure parameters and upload files via the Control Panel to begin.")