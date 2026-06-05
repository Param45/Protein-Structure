
import sys
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import logging
import math
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.feature_extractor import ProteinFeatures, ResidueFeatures
from src.frame_algebra import relative_frame_transform, rotation_to_6d
from configs.biochem_tables import HYDROPHOBIC_RESIDUES, AA_VOCAB

logger = logging.getLogger(__name__)

SPATIAL_CUTOFF = 8.0
HBOND_CUTOFF = 3.5
HYDROPHOBIC_CUTOFF = 5.0

NODE_DIM = 25
EDGE_DIM = 18
GLOBAL_DIM = 27
SSE_NODE_DIM = 8

@dataclass
class ProteinGraph:
    pdb_id: str
    n_nodes: int
    node_features: np.ndarray
    edge_index: np.ndarray
    edge_features: np.ndarray
    global_features: np.ndarray
    centroid: np.ndarray
    residue_metadata: List[Dict]
    sse_graph_nodes: np.ndarray
    sse_graph_edges: Tuple[np.ndarray, np.ndarray]
    residue_to_sse: np.ndarray

def _angle_to_sincos(angle_deg: float) -> Tuple[float, float]:
    if math.isnan(angle_deg):
        return 0.0, 0.0
    angle_rad = math.radians(angle_deg)
    return math.sin(angle_rad), math.cos(angle_rad)

def _get_relative_frame_features(
    res_i: ResidueFeatures, res_j: ResidueFeatures
) -> Tuple[np.ndarray, np.ndarray]:
    if res_i.frame_R is not None and res_j.frame_R is not None:
        R_ij, t_ij = relative_frame_transform(
            res_i.frame_R, res_i.frame_t,
            res_j.frame_R, res_j.frame_t
        )
        return R_ij.flatten(), t_ij
    else:
        return np.zeros(9, dtype=np.float64), np.zeros(3, dtype=np.float64)

def build_graph(features: ProteinFeatures) -> ProteinGraph:
    N = features.n_residues
    residues = features.residues
    centroid = features.centroid

    node_features = np.zeros((N, NODE_DIM), dtype=np.float32)

    for i, res in enumerate(residues):
        phi_sin, phi_cos = _angle_to_sincos(res.phi)
        psi_sin, psi_cos = _angle_to_sincos(res.psi)
        omega_sin, omega_cos = _angle_to_sincos(res.omega)

        if res.frame_R is not None:
            r6d = rotation_to_6d(res.frame_R)
        else:
            r6d = np.zeros(6)

        ca_norm = res.ca_coords - centroid

        node_features[i] = [
            res.vocab_idx / 20.0,
            res.hydrophobicity,
            float(res.charge),
            float(res.aromatic),
            float(res.polarity),
            res.mol_weight / 200.0,
            phi_sin,
            phi_cos,
            psi_sin,
            psi_cos,
            omega_sin,
            omega_cos,
            res.ss_onehot[0],
            res.ss_onehot[1],
            res.ss_onehot[2],
            res.local_density,
            ca_norm[0],
            ca_norm[1],
            ca_norm[2],
            r6d[0], r6d[1], r6d[2],
            r6d[3], r6d[4], r6d[5],
        ]

    edge_sources = []
    edge_targets = []
    edge_feats_list = []

    ca_matrix = features.ca_coords_matrix
    ca_norm_matrix = ca_matrix - centroid

    chain_of_residue = [res.chain_id for res in residues]

    for i in range(N - 1):
        if chain_of_residue[i] == chain_of_residue[i + 1]:
            _add_edge(
                edge_sources, edge_targets, edge_feats_list,
                i, i + 1, edge_type=0, N=N,
                ca_norm_matrix=ca_norm_matrix,
                residues=residues
            )
            _add_edge(
                edge_sources, edge_targets, edge_feats_list,
                i + 1, i, edge_type=0, N=N,
                ca_norm_matrix=ca_norm_matrix,
                residues=residues
            )

    for i in range(N):
        for j in range(i + 1, N):
            if abs(i - j) <= 1:
                continue
            dist = np.linalg.norm(ca_matrix[i] - ca_matrix[j])
            if dist < SPATIAL_CUTOFF:
                _add_edge(
                    edge_sources, edge_targets, edge_feats_list,
                    i, j, edge_type=1, N=N,
                    ca_norm_matrix=ca_norm_matrix,
                    residues=residues, distance=dist
                )
                _add_edge(
                    edge_sources, edge_targets, edge_feats_list,
                    j, i, edge_type=1, N=N,
                    ca_norm_matrix=ca_norm_matrix,
                    residues=residues, distance=dist
                )

    for i in range(N):
        N_i = residues[i].atom_coords.get('N', None)
        O_i = residues[i].atom_coords.get('O', None)
        for j in range(i + 1, N):
            if abs(i - j) <= 2:
                continue

            N_j = residues[j].atom_coords.get('N', None)
            O_j = residues[j].atom_coords.get('O', None)

            hbond = False
            hbond_dist = float('inf')

            if N_i is not None and O_j is not None:
                d = np.linalg.norm(N_i - O_j)
                if d < HBOND_CUTOFF:
                    hbond = True
                    hbond_dist = min(hbond_dist, d)

            if N_j is not None and O_i is not None:
                d = np.linalg.norm(N_j - O_i)
                if d < HBOND_CUTOFF:
                    hbond = True
                    hbond_dist = min(hbond_dist, d)

            if hbond:
                _add_edge(
                    edge_sources, edge_targets, edge_feats_list,
                    i, j, edge_type=2, N=N,
                    ca_norm_matrix=ca_norm_matrix,
                    residues=residues, distance=hbond_dist
                )
                _add_edge(
                    edge_sources, edge_targets, edge_feats_list,
                    j, i, edge_type=2, N=N,
                    ca_norm_matrix=ca_norm_matrix,
                    residues=residues, distance=hbond_dist
                )

    for i in range(N):
        if residues[i].resname not in HYDROPHOBIC_RESIDUES:
            continue
        cb_i = residues[i].atom_coords.get(
            'CB', residues[i].atom_coords.get('CA', None)
        )
        if cb_i is None:
            continue

        for j in range(i + 1, N):
            if abs(i - j) <= 1:
                continue
            if residues[j].resname not in HYDROPHOBIC_RESIDUES:
                continue

            cb_j = residues[j].atom_coords.get(
                'CB', residues[j].atom_coords.get('CA', None)
            )
            if cb_j is None:
                continue

            dist = np.linalg.norm(cb_i - cb_j)
            if dist < HYDROPHOBIC_CUTOFF:
                _add_edge(
                    edge_sources, edge_targets, edge_feats_list,
                    i, j, edge_type=3, N=N,
                    ca_norm_matrix=ca_norm_matrix,
                    residues=residues, distance=dist
                )
                _add_edge(
                    edge_sources, edge_targets, edge_feats_list,
                    j, i, edge_type=3, N=N,
                    ca_norm_matrix=ca_norm_matrix,
                    residues=residues, distance=dist
                )

    if edge_sources:
        edge_index = np.array([edge_sources, edge_targets], dtype=np.int32)
        edge_features = np.array(edge_feats_list, dtype=np.float32)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int32)
        edge_features = np.zeros((0, EDGE_DIM), dtype=np.float32)

    global_features = np.zeros(GLOBAL_DIM, dtype=np.float32)
    global_features[0] = features.n_residues / 1000.0
    global_features[1] = features.n_chains / 10.0
    global_features[2] = features.radius_of_gyration / 50.0

    sorted_aa = sorted(
        [(name, idx) for name, idx in AA_VOCAB.items() if name != 'UNK'],
        key=lambda x: x[1]
    )
    for k, (aa_name, aa_idx) in enumerate(sorted_aa):
        global_features[3 + k] = features.residue_composition.get(aa_name, 0.0)

    global_features[23] = features.ss_distribution.get('H', 0.0)
    global_features[24] = features.ss_distribution.get('E', 0.0)
    global_features[25] = features.ss_distribution.get('C', 0.0)

    global_features[26] = float(features.n_chains)

    residue_metadata = [
        {
            'chain_id': res.chain_id,
            'resname': res.resname,
            'resseq': res.resseq,
            'vocab_idx': res.vocab_idx,
        }
        for res in residues
    ]

    sse_nodes, sse_edge_index, sse_edge_features, residue_to_sse = _build_sse_graph(
        residues, N
    )

    n_edges = edge_index.shape[1] if edge_index.ndim == 2 else 0
    edge_type_col = edge_features[:, 0] * 3.0 if n_edges > 0 else np.array([])
    edge_counts = {}
    for t in range(4):
        edge_counts[t] = int(np.sum(np.abs(edge_type_col - t) < 0.1))

    logger.info(
        f"Built graph for {features.pdb_id}: "
        f"{N} nodes, {n_edges} edges "
        f"(seq:{edge_counts.get(0,0)}, sp:{edge_counts.get(1,0)}, "
        f"hb:{edge_counts.get(2,0)}, hy:{edge_counts.get(3,0)}), "
        f"{sse_nodes.shape[0]} SSE nodes"
    )

    return ProteinGraph(
        pdb_id=features.pdb_id,
        n_nodes=N,
        node_features=node_features,
        edge_index=edge_index,
        edge_features=edge_features,
        global_features=global_features,
        centroid=centroid,
        residue_metadata=residue_metadata,
        sse_graph_nodes=sse_nodes,
        sse_graph_edges=(sse_edge_index, sse_edge_features),
        residue_to_sse=residue_to_sse,
    )

def _add_edge(
    sources: list, targets: list, feats_list: list,
    i: int, j: int, edge_type: int, N: int,
    ca_norm_matrix: np.ndarray,
    residues: List[ResidueFeatures],
    distance: float = None,
):
    sources.append(i)
    targets.append(j)

    if distance is None:
        diff = ca_norm_matrix[j] - ca_norm_matrix[i]
        distance = float(np.linalg.norm(diff))

    diff = ca_norm_matrix[j] - ca_norm_matrix[i]
    dist_norm_val = np.linalg.norm(diff)
    if dist_norm_val > 1e-8:
        direction = diff / dist_norm_val
    else:
        direction = np.zeros(3)

    R_ij_flat, t_ij = _get_relative_frame_features(residues[i], residues[j])

    feat = np.zeros(EDGE_DIM, dtype=np.float32)
    feat[0] = edge_type / 3.0
    feat[1] = distance / 20.0
    feat[2] = direction[0]
    feat[3] = direction[1]
    feat[4] = direction[2]
    feat[5] = abs(i - j) / float(N)
    feat[6:15] = R_ij_flat.astype(np.float32)
    feat[15:18] = t_ij.astype(np.float32)

    feats_list.append(feat)

def _build_sse_graph(
    residues: List[ResidueFeatures], N: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if N == 0:
        return (
            np.zeros((0, SSE_NODE_DIM), dtype=np.float32),
            np.zeros((2, 0), dtype=np.int32),
            np.zeros((0, 1), dtype=np.float32),
            np.zeros(0, dtype=np.int32),
        )

    runs = []
    current_label = residues[0].ss_label
    current_start = 0

    for i in range(1, N):
        if residues[i].ss_label != current_label:
            runs.append((current_label, current_start, i))
            current_label = residues[i].ss_label
            current_start = i
    runs.append((current_label, current_start, N))

    S = len(runs)
    residue_to_sse = np.zeros(N, dtype=np.int32)

    sse_nodes = np.zeros((S, SSE_NODE_DIM), dtype=np.float32)

    for s_idx, (ss_label, start, end) in enumerate(runs):
        length = end - start

        for r in range(start, end):
            residue_to_sse[r] = s_idx

        ss_onehot = [0.0, 0.0, 0.0]
        if ss_label == 'H':
            ss_onehot[0] = 1.0
        elif ss_label == 'E':
            ss_onehot[1] = 1.0
        else:
            ss_onehot[2] = 1.0

        mean_hydro = np.mean([residues[r].hydrophobicity for r in range(start, end)])
        mean_charge = np.mean([residues[r].charge for r in range(start, end)])

        sse_nodes[s_idx] = [
            ss_onehot[0],
            ss_onehot[1],
            ss_onehot[2],
            length / float(N),
            mean_hydro,
            mean_charge,
            start / float(N),
            end / float(N),
        ]

    sse_sources = []
    sse_targets = []
    for s in range(S - 1):
        sse_sources.extend([s, s + 1])
        sse_targets.extend([s + 1, s])

    if sse_sources:
        sse_edge_index = np.array([sse_sources, sse_targets], dtype=np.int32)
        sse_edge_features = np.ones((len(sse_sources), 1), dtype=np.float32)
    else:
        sse_edge_index = np.zeros((2, 0), dtype=np.int32)
        sse_edge_features = np.zeros((0, 1), dtype=np.float32)

    return sse_nodes, sse_edge_index, sse_edge_features, residue_to_sse
