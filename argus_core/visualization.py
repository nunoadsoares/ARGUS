# Funções para gerar visualizações realistas e informativas.
# VERSÃO OTIMIZADA: Remove elementos 3D pesados para garantir rapidez.

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import ListedColormap, BoundaryNorm, Normalize, LightSource, LinearSegmentedColormap
import matplotlib.patches as mpatches
import matplotlib.patheffects as path_effects
import numpy as np
import geopandas as gpd
from shapely.geometry import LineString, Point
from scipy.interpolate import griddata
import traceback
import os

# Tenta importar a configuração do projeto
try:
    import config
except ImportError:
    print("⚠️  [visualization] Aviso: 'config.py' não encontrado. A usar config dummy.")
    class DummyConfig:
        DEBUG = True; EPSILON_SIMP = 5.0; OBSTACLE_BUFFER_METERS = 1.6
        CORNER_CUT_FACTOR = 0.3; NUM_CURVE_PTS_CORNER = 5; MIN_SEGMENT_LEN_SMOOTH = 0.5
        PLOT_TYPE_2D = 'RISK'; PLOT_TYPE_3D = 'RISK'; RESOLUTION_3D = 150
        EXAGGERATION_3D = 1.5; PATH_OFFSET_3D = 5.0; GRUPO_CORES = {'A': '#555555'}
        GRUPO_NUMERIC = {'A': 1}; GRUPO_LABELS = {1: 'Grupo A'}
        PONTO_INICIAL = Point(0, 0); PONTO_FINAL = Point(1, 1); PLOT_SHOW_THREATS = True
        THREAT_MARKER_SIZE_3D = 120; THREAT_MARKER_OFFSET_Z_3D = 25.0
        THREAT_MARKER_RADAR_STYLE = '^'; THREAT_MARKER_UNIT_STYLE = 'v'
    config = DummyConfig()

# Colormap para risco (Verde -> Amarelo -> Vermelho)
custom_risk_colormap = plt.cm.get_cmap('RdYlGn_r')

# --- FUNÇÕES DE APOIO INTERNAS ---

def _plot_common_2d_elements(ax, obstaculos_gdf, threats_gdf, raw_path_coords, smoothed_path_coords, **kwargs):
    """Função auxiliar para desenhar elementos comuns aos mapas 2D."""
    formation_width = kwargs.get('formation_width', 0)

    if obstaculos_gdf is not None and not obstaculos_gdf.empty:
        obstaculos_gdf.boundary.plot(ax=ax, edgecolor='#EAEAEA', lw=1.5, label='Obstacles', zorder=4)
    
    if threats_gdf is not None and config.PLOT_SHOW_THREATS:
        threat_types_in_legend = set()
        for idx, threat in threats_gdf.iterrows():
            x, y = threat.geometry.x, threat.geometry.y
            threat_type = threat.get('Tipo', 'unknown').capitalize()
            marker_style = config.THREAT_MARKER_RADAR_STYLE if 'radar' in threat_type.lower() else config.THREAT_MARKER_UNIT_STYLE
            marker_color = 'cyan' if 'radar' in threat_type.lower() else 'magenta'
            
            label = threat_type if threat_type not in threat_types_in_legend else None
            if label:
                threat_types_in_legend.add(threat_type)
            
            ax.scatter(x, y, marker=marker_style, s=150, c=marker_color, edgecolors='white', label=label, zorder=10)

    # Desenhar a área da formação (rápido em 2D)
    if smoothed_path_coords is not None and formation_width > 0:
        try:
            path_line = LineString(smoothed_path_coords)
            formation_area = path_line.buffer(formation_width / 2, cap_style=2, join_style=1)
            gpd.GeoSeries([formation_area]).plot(ax=ax, color='cyan', alpha=0.15, zorder=7)
        except Exception as e:
            print(f"⚠️ Warning: Failed to draw 2D formation area. {e}")

    if raw_path_coords is not None:
       ax.plot(raw_path_coords[:, 0], raw_path_coords[:, 1], color='red', linestyle='--', lw=1.5, alpha=0.8, label='Raw Path', zorder=8)
    if smoothed_path_coords is not None:
        path_x, path_y = smoothed_path_coords[:, 0], smoothed_path_coords[:, 1]
        ax.plot(path_x, path_y, color='white', lw=4, label='Optimized Path', zorder=9, path_effects=[path_effects.withStroke(linewidth=6, foreground='#333333')])
        ax.plot(path_x, path_y, color='cyan', lw=2.5, zorder=10)
        ax.scatter(path_x[0], path_y[0], marker='o', c='lime', s=150, ec='k', label='Start', zorder=12)
        ax.scatter(path_x[-1], path_y[-1], marker='X', c='red', s=150, ec='k', label='End', zorder=12)

    ax.set_xlabel("X Coordinate (UTM)", fontsize=12)
    ax.set_ylabel("Y Coordinate (UTM)", fontsize=12)
    
    handles, labels = ax.get_legend_handles_labels()
    legend_dict = dict(zip(labels, handles))
    if smoothed_path_coords is not None and formation_width > 0:
        legend_dict['Formation Width'] = mpatches.Patch(color='cyan', alpha=0.3, label='Formation Width')
    if legend_dict:
        ax.legend(legend_dict.values(), legend_dict.keys(), loc='upper right', bbox_to_anchor=(1.35, 1))
    
    ax.set_aspect('equal', adjustable='box')

def plot_2d_path_comparison_map(
    risk_matrix_post: np.ndarray,
    extent_info: tuple,
    common_pre_elements: dict,
    final_path_coords: np.ndarray | None,
    dyn_threats_gdf: gpd.GeoDataFrame | None = None,
):
    """
    Mapa 2D comparativo: mostra a heatmap de risco *pós* dinâmica,
    o percurso PRE (via _plot_common_2d_elements) e o percurso FINAL (dinâmico).
    Opcionalmente desenha os pinos das ameaças dinâmicas.

    Args:
        risk_matrix_post: matriz de risco já atualizada com as ameaças dinâmicas
        extent_info: (xmin, xmax, ymin, ymax)
        common_pre_elements: dicionário com chaves do _plot_common_2d_elements:
            - obstaculos_gdf
            - threats_gdf   (estáticas)
            - raw_path_coords
            - smoothed_path_coords
            - formation_width
        final_path_coords: np.ndarray N×2 com o percurso final (pós remendo)
        dyn_threats_gdf: GeoDataFrame com ameaças dinâmicas (opcional)
    """
    try:
        if risk_matrix_post is None:
            return None

        # clamp defensivo
        risk_clamped = np.clip(risk_matrix_post, 0.0, 1.0)

        fig, ax = plt.subplots(figsize=(12, 12))
        ax.set_title("2D Comparison - Core vs. Final (Dynamic)", fontsize=18, pad=20, weight='bold')

        # Heatmap de risco (PÓS)
        im = ax.imshow(
            risk_clamped,
            extent=extent_info,
            origin='upper',
            cmap=custom_risk_colormap,
            norm=Normalize(0, 1),
            interpolation='gaussian',
            aspect='equal'
        )
        cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04, label="Risk Level (Post-Dynamic)")

        # Elementos comuns + percurso PRE (bruto/otimizado, obstáculos, ameaças estáticas, etc.)
        _plot_common_2d_elements(ax, **common_pre_elements)

        # Percurso FINAL (dinâmico), com estilo destacado
        if final_path_coords is not None and len(final_path_coords) >= 2:
            # suavização leve para consistência visual
            try:
                final_smoothed = smooth_path(
                    final_path_coords,
                    common_pre_elements.get("obstaculos_gdf"),
                    tolerance=getattr(config, "EPSILON_SIMP", 5.0)
                )
            except Exception:
                final_smoothed = final_path_coords

            fx, fy = final_smoothed[:, 0], final_smoothed[:, 1]
            # traço principal (amarelo) com "stroke" escuro por baixo
            ax.plot(
                fx, fy,
                color='#FFD447', lw=4.5, zorder=12,
                path_effects=[path_effects.withStroke(linewidth=7, foreground='#2b2b2b', alpha=0.85)],
                label='Final Path (Dynamic)'
            )
            # pequenos marcadores início/fim do FINAL (para não confundir com os do PRE)
            ax.scatter(fx[0],  fy[0],  c='lime', s=140, marker='o',  ec='black', linewidths=0.8, zorder=13)
            ax.scatter(fx[-1], fy[-1], c='red',  s=160, marker='X',  ec='black', linewidths=0.8, zorder=13)

        # Ameaças dinâmicas (se fornecidas)
        if dyn_threats_gdf is not None and not dyn_threats_gdf.empty and config.PLOT_SHOW_THREATS:
            # usar um único label na legenda
            added_label = False
            for _, r in dyn_threats_gdf.iterrows():
                g = r.get("geometry", None)
                if g is None or g.is_empty:
                    continue
                x, y = g.x, g.y
                lbl = "Dynamic Threat" if not added_label else None
                ax.scatter(
                    x, y,
                    marker='*', s=220,
                    c='#FF7F50',  # coral
                    edgecolors='white', linewidths=1.2,
                    zorder=14, label=lbl
                )
                added_label = True

        ax.set_xlabel("X Coordinate (UTM)", fontsize=12)
        ax.set_ylabel("Y Coordinate (UTM)", fontsize=12)
        ax.set_aspect('equal', adjustable='box')

        # Legenda sem duplicados
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            uniq = dict(zip(labels, handles))
            ax.legend(
                uniq.values(), uniq.keys(),
                loc='upper right', bbox_to_anchor=(1.35, 1),
                title="Elements"
            )

        plt.tight_layout()
        return fig

    except Exception as e:
        print(f"❌ [ERROR][plot_2d_path_comparison_map] {e}")
        if getattr(config, "DEBUG", False):
            traceback.print_exc()
        return None


def _setup_3d_plot_details(ax, title, gz_data, common_3d_elements, legend_patches=None):
    """Função auxiliar para configurar os detalhes comuns aos plots 3D."""
    gx, gy, gz_ex = gz_data['gx'], gz_data['gy'], gz_data['gz_ex']
    
    threats_gdf = common_3d_elements.get('threats_gdf')
    smoothed_path_coords_3d = common_3d_elements.get('smoothed_path_coords_3d')

    if threats_gdf is not None and config.PLOT_SHOW_THREATS and not threats_gdf.empty:
        threat_points = np.array([g.coords[0] for g in threats_gdf.geometry])
        threat_z_values = griddata(common_3d_elements['src_points'], common_3d_elements['src_values'], threat_points, method='linear', fill_value=np.nanmin(common_3d_elements['src_values']))
        
        for idx, threat in threats_gdf.iterrows():
            x, y = threat.geometry.x, threat.geometry.y
            threat_type = threat.get('Tipo', 'unknown').capitalize()
            z_marker = threat_z_values[idx] * config.EXAGGERATION_3D + config.THREAT_MARKER_OFFSET_Z_3D
            z_base = threat_z_values[idx] * config.EXAGGERATION_3D
            marker_style = '^' if 'radar' in threat_type.lower() else 'v'
            marker_color = 'cyan' if 'radar' in threat_type.lower() else 'magenta'
            
            ax.plot([x, x], [y, y], [z_base, z_marker], color='white', linestyle=':', linewidth=1.5, alpha=0.8, zorder=101)
            ax.scatter(x, y, z_marker, marker=marker_style, s=config.THREAT_MARKER_SIZE_3D, c=marker_color, edgecolors='white', linewidths=1.5, depthshade=False, zorder=102)
            ax.text(x, y, z_marker + 5, f"  {threat_type} {idx}", color=marker_color, zorder=103, ha='center', path_effects=[path_effects.withStroke(linewidth=3, foreground='black')])

    if smoothed_path_coords_3d is not None:
        px, py = smoothed_path_coords_3d[:, 0], smoothed_path_coords_3d[:, 1]
        pz = griddata(common_3d_elements['src_points'], common_3d_elements['src_values'], (px, py), method='linear', fill_value=np.nanmin(common_3d_elements['src_values']))
        
        # **REMOVIDO**: A visualização da "fita" 3D foi removida para melhorar a performance.
        
        pz_ex = pz * config.EXAGGERATION_3D + config.PATH_OFFSET_3D
        ax.plot(px, py, pz_ex, color='cyan', lw=4, zorder=100, path_effects=[path_effects.withStroke(linewidth=8, foreground='white', alpha=0.5)])
        ax.scatter(px[0], py[0], pz_ex[0], c='lime', s=200, marker='o', ec='white', linewidths=1.5, zorder=101, depthshade=False)
        ax.scatter(px[-1], py[-1], pz_ex[-1], c='red', s=200, marker='X', ec='white', linewidths=1.5, zorder=101, depthshade=False)

    ax.set_title(title, fontsize=24, pad=20, weight='bold')
    ax.set_xlabel("X (UTM)", fontsize=12); ax.set_ylabel("Y (UTM)", fontsize=12); ax.set_zlabel("Altitude (m)", fontsize=12)
    ax.set_box_aspect((np.ptp(gx), np.ptp(gy), np.ptp(gz_ex) * 0.5))
    ax.view_init(elev=40, azim=-65)
    ax.xaxis.pane.fill = False; ax.yaxis.pane.fill = False; ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('w'); ax.yaxis.pane.set_edgecolor('w'); ax.zaxis.pane.set_edgecolor('w')
    ax.grid(color='#444444', linestyle=':', linewidth=1, alpha=0.5)
    
    if legend_patches:
        ax.legend(handles=legend_patches, title="Terrain Legend", loc='center left', bbox_to_anchor=(1.02, 0.5), facecolor='#333333', edgecolor='white', fontsize=12)


# --- FUNÇÕES DE VISUALIZAÇÃO PRINCIPAIS ---

def plot_2d_risk_map(risk_matrix, extent_info, common_elements):
    try:
        fig, ax = plt.subplots(figsize=(12, 12))
        ax.set_title("Operational Risk Map", fontsize=18, pad=20, weight='bold')
        im = ax.imshow(risk_matrix, extent=extent_info, origin='upper', cmap=custom_risk_colormap, norm=Normalize(0,1), interpolation='gaussian', aspect='equal')
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04, label="Risk Level")
        _plot_common_2d_elements(ax, **common_elements)
        plt.tight_layout()
        return fig
    except Exception as e:
        print(f"❌ [ERROR][plot_2d_risk_map] {e}"); traceback.print_exc()
        return None

def plot_2d_cos_map(gdf_grid, common_elements, extent_info):
    try:
        fig, ax = plt.subplots(figsize=(12, 12))
        title = "Land Cover Map (COS)"
        X = gdf_grid["POINT_X"].values
        Y = gdf_grid["POINT_Y"].values
        T = gdf_grid["Grupo_Terreno"].map(config.GRUPO_NUMERIC).fillna(0).values
        grid_x, grid_y = np.meshgrid(np.linspace(extent_info[0], extent_info[1], 200), np.linspace(extent_info[2], extent_info[3], 200))
        grid_t = griddata((X, Y), T, (grid_x, grid_y), method='nearest')
        
        sorted_keys = sorted(config.GRUPO_CORES.keys(), key=lambda k: config.GRUPO_NUMERIC[k])
        colors = [config.GRUPO_CORES[k] for k in sorted_keys]
        nums = [config.GRUPO_NUMERIC[k] for k in sorted_keys]
        cos_cmap = ListedColormap(colors)
        norm = BoundaryNorm(np.array(nums) - 0.5, cos_cmap.N)
        
        im = ax.imshow(grid_t, extent=extent_info, origin='lower', cmap=cos_cmap, norm=norm, interpolation='nearest', aspect='equal')
        
        cbar = fig.colorbar(im, ax=ax, ticks=nums, fraction=0.04, pad=0.04)
        cbar.ax.set_yticklabels([config.GRUPO_LABELS.get(v, f"Group {v}") for v in nums])
        cbar.set_label("Terrain Type")
        
        ax.set_title(title, fontsize=18, pad=20)
        _plot_common_2d_elements(ax, **common_elements)
        plt.tight_layout()
        return fig
    except Exception as e:
        print(f"❌ [ERROR][plot_2d_cos_map] {e}"); traceback.print_exc()
        return None

def plot_3d_risk_model(risk_matrix, gz_data, common_3d_elements):
    try:
        fig = plt.figure(figsize=(18, 14))
        ax = fig.add_subplot(111, projection='3d', facecolor='#111111')
        title = "3D Model - Risk Analysis"
        gx, gy, gz_ex = gz_data['gx'], gz_data['gy'], gz_data['gz_ex']
        ls = LightSource(azdeg=315, altdeg=45)
        risk_grid = griddata(common_3d_elements['src_points'], risk_matrix.ravel()[common_3d_elements['valid_mask']], (gx, gy), method='nearest')
        risk_colors = custom_risk_colormap(Normalize(vmin=0, vmax=1)(risk_grid))
        intensity = ls.hillshade(gz_ex, vert_exag=config.EXAGGERATION_3D, fraction=0.8)
        facecolors = risk_colors.copy()
        facecolors[..., :3] *= intensity[..., np.newaxis]
        ax.plot_surface(gx, gy, gz_ex, facecolors=facecolors, rstride=1, cstride=1, antialiased=True, shade=False)
        _setup_3d_plot_details(ax, title, gz_data, common_3d_elements)
        plt.tight_layout()
        return fig
    except Exception as e:
        print(f"❌ [ERROR][plot_3d_risk_model] {e}"); traceback.print_exc()
        return None

def plot_3d_cos_model(gdf_grid, gz_data, common_3d_elements):
    try:
        fig = plt.figure(figsize=(18, 14))
        ax = fig.add_subplot(111, projection='3d', facecolor='#111111')
        title = "3D Model - Terrain Analysis (COS)"
        gx, gy, gz_ex = gz_data['gx'], gz_data['gy'], gz_data['gz_ex']
        ls = LightSource(azdeg=315, altdeg=45)
        grid_t = griddata((gdf_grid['POINT_X'], gdf_grid['POINT_Y']), gdf_grid['Grupo_Terreno'].map(config.GRUPO_NUMERIC).fillna(0), (gx, gy), method='nearest')
        sorted_keys = sorted(config.GRUPO_CORES.keys(), key=lambda k: config.GRUPO_NUMERIC[k])
        colors = [config.GRUPO_CORES[k] for k in sorted_keys]
        nums = [config.GRUPO_NUMERIC[k] for k in sorted_keys]
        cos_cmap = ListedColormap(colors)
        norm = BoundaryNorm(np.array(nums) - 0.5, cos_cmap.N)
        rgba_colors = cos_cmap(norm(grid_t))
        facecolors = ls.shade_rgb(rgba_colors, gz_ex, blend_mode='overlay', fraction=0.7)
        legend_patches = [mpatches.Patch(color=config.GRUPO_CORES[key], label=config.GRUPO_LABELS.get(config.GRUPO_NUMERIC[key], f"Group {key}")) for key in sorted_keys]
        ax.plot_surface(gx, gy, gz_ex, facecolors=facecolors, rstride=1, cstride=1, antialiased=True, shade=False)
        _setup_3d_plot_details(ax, title, gz_data, common_3d_elements, legend_patches)
        plt.tight_layout()
        return fig
    except Exception as e:
        print(f"❌ [ERROR][plot_3d_cos_model] {e}"); traceback.print_exc()
        return None

def plot_altitude_profile(caminho_coords, altitudes_caminho):
    if caminho_coords is None or altitudes_caminho is None or len(caminho_coords) < 2: return None
    try:
        fig, ax = plt.subplots(figsize=(12, 5))
        dist_segmentos = np.linalg.norm(np.diff(caminho_coords, axis=0), axis=1)
        dist_acumulada = np.insert(np.cumsum(dist_segmentos), 0, 0)
        ax.plot(dist_acumulada, altitudes_caminho, color='cyan', lw=2.5, label='Path Altitude')
        ax.fill_between(dist_acumulada, altitudes_caminho, color='cyan', alpha=0.2)
        ax.scatter(dist_acumulada[0], altitudes_caminho[0], c='lime', s=100, ec='k', marker='o', zorder=10, label='Start')
        ax.scatter(dist_acumulada[-1], altitudes_caminho[-1], c='red', s=100, ec='k', marker='X', zorder=10, label='End')
        ax.set_title("Path Altitude Profile", fontsize=16)
        ax.set_xlabel("Cumulative Distance (m)", fontsize=12)
        ax.set_ylabel("Altitude (m)", fontsize=12)
        ax.legend()
        plt.tight_layout()
        return fig
    except Exception as e:
        print(f"❌ [ERROR][plot_altitude_profile] {e}")
        if config.DEBUG: traceback.print_exc()
        return None

def _generate_and_validate_bezier_segment(pt_connect_from, pt_bezier_start, pt_bezier_control, pt_bezier_end, pt_connect_to, obstacles_unary_union, num_curve_pts):
    try:
        t_values = np.linspace(0, 1, num_curve_pts)
        p0, p1, p2 = np.array(pt_bezier_start), np.array(pt_bezier_control), np.array(pt_bezier_end)
        bezier_pts = np.array([(1-t)**2 * p0 + 2*(1-t)*t * p1 + t**2 * p2 for t in t_values])
        path_line = LineString(np.vstack([pt_connect_from, bezier_pts, pt_connect_to]))
        if obstacles_unary_union and path_line.intersects(obstacles_unary_union): return None
        return list(bezier_pts)
    except Exception as e:
        if config.DEBUG: print(f"[DEBUG][viz_bezier_val] Exception: {e}")
        return None

def smooth_path(coords, obstaculos_gdf, tolerance=None, corner_cut_factor=None, num_curve_pts_corner=None, min_segment_len_smooth=None):
    tol = tolerance if tolerance is not None else config.EPSILON_SIMP
    cut = corner_cut_factor if corner_cut_factor is not None else config.CORNER_CUT_FACTOR
    pts = num_curve_pts_corner if num_curve_pts_corner is not None else config.NUM_CURVE_PTS_CORNER
    min_len = min_segment_len_smooth if min_segment_len_smooth is not None else config.MIN_SEGMENT_LEN_SMOOTH
    if coords is None or len(coords) < 2: return coords
    try:
        uni = None
        if obstaculos_gdf is not None and not obstaculos_gdf.empty:
            valid = obstaculos_gdf[obstaculos_gdf.is_valid & ~obstaculos_gdf.is_empty]
            if not valid.empty: uni = valid.geometry.buffer(config.OBSTACLE_BUFFER_METERS).unary_union
        ls = LineString(coords)
        arr = np.array(ls.simplify(tol, preserve_topology=True).coords)
        if len(arr) < 3: return arr
        final_path = [arr[0]]
        for i in range(1, len(arr) - 1):
            A, B, C = np.array(final_path[-1]), arr[i], arr[i+1]
            vec_AB, vec_BC = B - A, C - B
            if np.linalg.norm(vec_AB) >= min_len and np.linalg.norm(vec_BC) >= min_len:
                p_start = A + vec_AB * (1 - cut)
                p_end = B + vec_BC * cut
                curve_pts = _generate_and_validate_bezier_segment(A, p_start, B, p_end, C, uni, pts)
                if curve_pts: final_path.extend(curve_pts)
                else: final_path.append(B)
            else:
                final_path.append(B)
        final_path.append(arr[-1])
        final_arr = np.array(final_path)
        mask = np.concatenate(([True], np.any(np.diff(final_arr, axis=0) != 0, axis=1)))
        return final_arr[mask]
    except Exception as e:
        print(f"❌ [ERROR][viz_smooth_path] {e}")
        if config.DEBUG: traceback.print_exc()
        return coords