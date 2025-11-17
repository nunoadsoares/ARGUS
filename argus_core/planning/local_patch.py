"""
Utilitários mínimos para patches locais (janela + merge).
Mantém tudo KISS e sem tocar no CORE.
"""

from __future__ import annotations
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Iterable, Tuple, Dict, Any

import math
import numpy as np
import networkx as nx
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
from shapely import geometry as sgeom

# imports do projeto
try:
    import config
except Exception:
    # defaults muito conservadores se config não estiver carregado
    class _Cfg:
        TRUNCATION_DELTA = 0.20
        PATCH_GUARD_METERS = 75.0
        PATCH_LATERAL_BUFFER_METERS = 200.0
        CELL_SIZE = 25.0
    config = _Cfg()  # type: ignore


@dataclass
class PatchSpec:
    """Especificação geométrica mínima para construir o corredor/local patch."""
    cx: float
    cy: float
    alcance_m: float
    guard_m: float
    lateral_buffer_m: float
    formation_half: float  # metade da formação
    # raios derivados
    r_influence: float     # alcance + formation_half + guard
    r_corridor: float      # lateral_buffer para a “manga”


@dataclass
class PatchWindow:
    """Resultado do preparo da janela de patch."""
    entry_idx: int
    exit_idx: int
    entry_node: int
    exit_node: int
    G_patch: nx.Graph
    suggested_budget_s: float


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _nearest_node_in_graph(G: nx.Graph, xy: Tuple[float, float]) -> int:
    """Encontra o nó mais próximo (por Euclidiana a G.nodes[n]['pos'])."""
    best = None
    best_d = float("inf")
    x, y = xy
    for n, d in G.nodes(data=True):
        px, py = d.get("pos", (None, None))
        if px is None:
            continue
        dd = (px - x) * (px - x) + (py - y) * (py - y)
        if dd < best_d:
            best_d = dd
            best = n
    return best  # type: ignore


# ─────────────────────────────────────────────────────────────────────────────
# API pedida nas specs
# ─────────────────────────────────────────────────────────────────────────────

def spec_from_threat_row(
    row: Any,
    formation_width_m: float,
    guard_m: float = None,
    lateral_buffer_m: float = None,
) -> PatchSpec:
    guard = float(guard_m if guard_m is not None else getattr(config, "PATCH_GUARD_METERS", 75.0))
    lat  = float(lateral_buffer_m if lateral_buffer_m is not None else getattr(config, "PATCH_LATERAL_BUFFER_METERS", 200.0))
    cx = float(row.get("UTM_X"))
    cy = float(row.get("UTM_Y"))
    alcance = float(row.get("Alcance_m", 0.0))
    formation_half = max(0.0, float(formation_width_m) * 0.5)
    r_infl = alcance + formation_half + guard
    r_corr = max(1.0, lat)
    return PatchSpec(cx=cx, cy=cy, alcance_m=alcance, guard_m=guard, lateral_buffer_m=lat,
                     formation_half=formation_half, r_influence=r_infl, r_corridor=r_corr)


def find_patch_window(
    core_coords: np.ndarray,
    spec: PatchSpec,
) -> Tuple[int, int]:
    """
    Determina o intervalo [entry_idx, exit_idx] do CORE a substituir.
    A janela cobre os pontos do caminho que entram na “bola de influência”.
    """
    if core_coords is None or len(core_coords) < 2:
        return 0, 0

    c = np.asarray(core_coords, dtype=float)
    center = np.array([spec.cx, spec.cy], dtype=float)
    r = float(spec.r_influence)

    # pontos do caminho dentro da zona de influência
    dists = np.hypot(c[:, 0] - center[0], c[:, 1] - center[1])
    inside = np.where(dists <= r)[0]
    if inside.size == 0:
        # sem interseção — devolvemos janela mínima vazia
        return 0, 0

    # primeira e última amostra “dentro”
    start_idx = int(inside.min())
    end_idx   = int(inside.max())

    # expandir um pouco para dar contexto
    entry_idx = max(0, start_idx - 1)
    exit_idx  = min(len(core_coords) - 1, end_idx + 1)
    if entry_idx >= exit_idx:
        # garante pelo menos 1 segmento
        exit_idx = min(len(core_coords) - 1, entry_idx + 1)
    return entry_idx, exit_idx


def build_local_subgraph(
    G: nx.Graph,
    core_coords: np.ndarray,
    entry_idx: int,
    exit_idx: int,
    spec: PatchSpec,
    expand_factor: float = 1.0,
) -> nx.Graph:
    """
    Constrói o subgrafo dentro de um “corredor” (buffer) do segmento CORE[entry:exit].
    - Corredor: buffer do LineString(entry->exit) com largura = r_corridor * expand_factor
                unido a um disco à volta da ameaça (r_influence * 1.2 * expand_factor)
    """
    if entry_idx < 0 or exit_idx >= len(core_coords) or entry_idx >= exit_idx:
        return nx.Graph()

    seg_ls = LineString(core_coords[entry_idx: exit_idx + 1])
    corridor = seg_ls.buffer(spec.r_corridor * expand_factor, cap_style=2, join_style=2)

    threat_disc = Point(spec.cx, spec.cy).buffer(spec.r_influence * 1.2 * expand_factor, resolution=32)
    area = unary_union([corridor, threat_disc])

    # selecionar nós dentro do polígono
    keep_nodes = []
    for n, d in G.nodes(data=True):
        pos = d.get("pos", None)
        if not pos:
            continue
        if area.contains(Point(pos[0], pos[1])):
            keep_nodes.append(n)

    sub = G.subgraph(keep_nodes).copy()
    return sub


def estimate_segment_time(G: nx.Graph, core_path_gids: Iterable[int], entry_idx: int, exit_idx: int) -> float:
    """Soma do tempo do segmento CORE[entry:exit]."""
    gids = list(core_path_gids)
    entry_idx = max(0, entry_idx)
    exit_idx = min(len(gids) - 1, exit_idx)
    if entry_idx >= exit_idx:
        return 0.0
    total = 0.0
    for i in range(entry_idx, exit_idx):
        u, v = gids[i], gids[i + 1]
        ed = G.get_edge_data(u, v, default={})
        total += float(ed.get("time", 0.0))
    return total


def merge_core_with_patch(
    core_path_gids: Iterable[int],
    patch_path_gids: Iterable[int],
    entry_idx: int,
    exit_idx: int,
) -> list[int]:
    """
    Substitui o troço CORE[entry:exit] pelos nós do patch.
    Garante que o primeiro/último do patch casam com os nós de entrada/saída.
    """
    core = list(core_path_gids)
    patch = list(patch_path_gids)

    if not core or not patch:
        return core

    entry_node = core[entry_idx]
    exit_node  = core[exit_idx]

    # força o patch a começar/terminar nos nós corretos
    if patch[0] != entry_node:
        patch = [entry_node] + patch
    if patch[-1] != exit_node:
        patch = patch + [exit_node]

    new_path = core[:entry_idx] + patch + core[exit_idx + 1:]

    # remove duplicados consecutivos
    dedup = [new_path[0]]
    for n in new_path[1:]:
        if n != dedup[-1]:
            dedup.append(n)
    return dedup


def prepare_patch_window(
    G: nx.Graph,
    core_path_gids: Iterable[int],
    core_coords: np.ndarray,
    threat_row: Any,
    formation_width_m: float,
    guard_m: float,
    lateral_buffer_m: float,
) -> PatchWindow | None:
    """
    Pipeline “janela”:
      1) spec_from_threat_row
      2) find_patch_window → entry/exit idx
      3) build_local_subgraph (+1 expansão x2 se faltar entry/exit)
      4) orçamento sugerido = tempo_original * (1 + TRUNCATION_DELTA)
    """
    spec = spec_from_threat_row(threat_row, formation_width_m, guard_m, lateral_buffer_m)

    entry_idx, exit_idx = find_patch_window(core_coords, spec)
    entry_node = list(core_path_gids)[entry_idx] if entry_idx < len(list(core_path_gids)) else None
    exit_node  = list(core_path_gids)[exit_idx]  if exit_idx  < len(list(core_path_gids)) else None

    if entry_node is None or exit_node is None or entry_idx >= exit_idx:
        return None

    # subgrafo com fator 1
    Gp = build_local_subgraph(G, core_coords, entry_idx, exit_idx, spec, expand_factor=1.0)
    if (entry_node not in Gp) or (exit_node not in Gp):
        # tentar 1x com expansão 2x
        Gp = build_local_subgraph(G, core_coords, entry_idx, exit_idx, spec, expand_factor=2.0)
        if (entry_node not in Gp) or (exit_node not in Gp):
            return None

    seg_time = estimate_segment_time(G, list(core_path_gids), entry_idx, exit_idx)
    trunc = float(getattr(config, "TRUNCATION_DELTA", 0.20))
    suggested_budget_s = seg_time * (1.0 + trunc)

    return PatchWindow(
        entry_idx=entry_idx,
        exit_idx=exit_idx,
        entry_node=entry_node,
        exit_node=exit_node,
        G_patch=Gp,
        suggested_budget_s=suggested_budget_s,
    )


def choose_best_patch_candidate(
    results: Dict[str, Dict[str, Any]],
    prefer: Iterable[str] | None = ("APULSE_LTA", "DSTAR_LITE", "LTA_STAR"),
) -> Tuple[str | None, Dict[str, Any]]:
    """
    Seleciona o melhor candidato.
    - Se 'prefer' vier vazio/None  → escolhe por métrica: menor (risk_log, time_s)
    - Caso contrário               → tenta ordem 'prefer'; se falhar, cai para a métrica.
    """
    if not results:
        return None, {}

    # filtra só candidatos viáveis
    viable = {
        name: cand for name, cand in results.items()
        if cand and cand.get("ok") and cand.get("path")
    }
    if not viable:
        return None, {}

    # 1) se prefer estiver definido e não-vazio, tenta nessa ordem
    if prefer:
        for name in prefer:
            if name in viable:
                return name, viable[name]

    # 2) seleção por métrica → minimiza risco-log e, em caso de empate, tempo
    def key_fn(n: str):
        c = viable[n]
        rlog = float(c.get("risk_log", float("inf")))
        tsec = float(c.get("time_s", float("inf")))
        return (rlog, tsec)

    best_name = min(viable.keys(), key=key_fn)
    return best_name, viable[best_name]
