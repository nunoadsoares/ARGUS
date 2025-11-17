import numpy as np
import plotly.graph_objects as go

def plot_interactive_risk(risk_matrix: np.ndarray,
                          pd_matrix: np.ndarray,
                          impact_matrix: np.ndarray,
                          ref_x: float,
                          ref_y: float,
                          cell_size: float,
                          rows: int,
                          cols: int,
                          path_coords: np.ndarray = None,
                          start_point: tuple = None,
                          end_point: tuple = None):
    """
    Plota um heatmap interativo de risco (verde→amarelo→vermelho) + linha de caminho + marcadores de Início/Fim.

    Args:
        risk_matrix:      (rows x cols) matriz de risco [0–1]
        pd_matrix:        (rows x cols) Pd de deteção
        impact_matrix:    (rows x cols) Impacto total
        ref_x, ref_y:     canto superior-esquerdo em UTM
        cell_size:        tamanho da célula (m)
        rows, cols:       dimensão da grelha
        path_coords:      Nx2 array de coords do caminho (opcional)
        start_point:      (x,y) tuplo do ponto inicial (opcional)
        end_point:        (x,y) tuplo do ponto final (opcional)
    """
    # Centros das células
    cx = ref_x + (np.arange(cols) + 0.5) * cell_size
    cy = ref_y - (np.arange(rows) + 0.5) * cell_size  # desce de top→bottom

    # Monta customdata (Pd, Impacto) para hover
    cd = np.stack([pd_matrix, impact_matrix], axis=-1)  # shape (rows,cols,2)

    fig = go.Figure()

    # 1) Heatmap de risco com escala verde→amarelo→vermelho
    fig.add_trace(go.Heatmap(
        z=risk_matrix,
        x=cx,
        y=cy,
        colorscale='RdYlGn_r',
        colorbar=dict(title='Risco'),
        customdata=cd,
        hovertemplate=(
            "Pd: %{customdata[0]:.3f}<br>"
            "Impacto: %{customdata[1]:.3f}<br>"
            "Risco: %{z:.3f}<extra></extra>"
        )
    ))

    # — NÃO inverter o eixo Y aqui —

    # 2) Linha do caminho
    if path_coords is not None and len(path_coords) > 1:
        fig.add_trace(go.Scatter(
            x=path_coords[:, 0],
            y=path_coords[:, 1],
            mode='lines',
            line=dict(color='cyan', width=3),
            name='Caminho',
            hoverinfo='skip'
        ))

    # 3) Marcador Início
    if start_point is not None:
        fig.add_trace(go.Scatter(
            x=[start_point[0]],
            y=[start_point[1]],
            mode='markers',
            marker=dict(symbol='triangle-up', size=16,
                        color='green', line=dict(width=2, color='white')),
            name='Início'
        ))

    # 4) Marcador Fim
    if end_point is not None:
        fig.add_trace(go.Scatter(
            x=[end_point[0]],
            y=[end_point[1]],
            mode='markers',
            marker=dict(symbol='x', size=16,
                        color='red', line=dict(width=2, color='white')),
            name='Fim'
        ))

    fig.update_layout(
        title="Mapa Interativo de Risco",
        xaxis_title="UTM X",
        yaxis_title="UTM Y",
        hovermode='closest',
        margin=dict(t=50, l=60, r=20, b=40)
    )

    fig.show()
