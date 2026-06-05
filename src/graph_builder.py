"""Hierarchical multi-typed contact graph construction."""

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

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SPATIAL_CUTOFF = 8.0       # Angstroms, CA-CA
HBOND_CUTOFF = 3.5         # Angstroms, N...O backbone
HYDROPHOBIC_CUTOFF = 5.0   # Angstroms, CB-CB

NODE_DIM = 25
EDGE_DIM = 18
GLOBAL_DIM = 27
SSE_NODE_DIM = 8


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class ProteinGraph:
    """Hierarchical multi-typed protein contact graph."""
    pdb_id: str
    n_nodes: int                          # number of residues
    node_features: np.ndarray             # (N, 25) float32
    edge_index: np.ndarray                # (2, E) int array
    edge_features: np.ndarray             # (E, 18) float32
    global_features: np.ndarray           # (27,) float32
    centroid: np.ndarray                  # (3,) stored for decoder
    residue_metadata: List[Dict]          # per-residue: chain_id, resname, resseq, vocab_idx
    sse_graph_nodes: np.ndarray           # SSE-level node features
    sse_graph_edges: Tuple[np.ndarray, np.ndarray]  # SSE-level (edge_index, edge_features)
    residue_to_sse: np.ndarray            # (N,) int mapping residue → SSE node


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _angle_to_sincos(angle_deg: float) -> Tuple[float, float]:
    """Convert angle in degrees to (sin, cos). Returns (0, 0) if NaN."""
    if math.isnan(angle_deg):
        return 0.0, 0.0
    angle_rad = math.radians(angle_deg)
    return math.sin(angle_rad), math.cos(angle_rad)


def _get_relative_frame_features(
    res_i: ResidueFeatures, res_j: ResidueFeatures
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute relative frame transform features between two residues."""
    if res_i.frame_R is not None and res_j.frame_R is not None:
        R_ij, t_ij = relative_frame_transform(
            res_i.frame_R, res_i.frame_t,
            res_j.frame_R, res_j.frame_t
        )
        return R_ij.flatten(), t_ij  # row-major flatten for R
    else:
        return np.zeros(9, dtype=np.float64), np.zeros(3, dtype=np.float64)


# ---------------------------------------------------------------------------
# Main graph construction
# ---------------------------------------------------------------------------

def build_graph(features: ProteinFeatures) -> ProteinGraph:
    """Build a hierarchical multi-typed contact graph from protein features."""
    N = features.n_residues
    residues = features.residues
    centroid = features.centroid

    # -------------------------------------------------------------------
    # 1. Build node features (N, 25)
    # -------------------------------------------------------------------
    node_features = np.zeros((N, NODE_DIM), dtype=np.float32)

    for i, res in enumerate(residues):
        phi_sin, phi_cos = _angle_to_sincos(res.phi)
        psi_sin, psi_cos = _angle_to_sincos(res.psi)
        omega_sin, omega_cos = _angle_to_sincos(res.omega)

        # 6D rotation representation
        if res.frame_R is not None:
            r6d = rotation_to_6d(res.frame_R)
        else:
            r6d = np.zeros(6)

        # Centroid-normalized CA coordinates
        ca_norm = res.ca_coords - centroid

        node_features[i] = [
            res.vocab_idx / 20.0,           # 0: vocab_idx_norm
            res.hydrophobicity,             # 1: hydrophobicity
            float(res.charge),              # 2: charge
            float(res.aromatic),            # 3: aromatic
            float(res.polarity),            # 4: polarity
            res.mol_weight / 200.0,         # 5: mol_weight_norm
            phi_sin,                        # 6: phi_sin
            phi_cos,                        # 7: phi_cos
            psi_sin,                        # 8: psi_sin
            psi_cos,                        # 9: psi_cos
            omega_sin,                      # 10: omega_sin
            omega_cos,                      # 11: omega_cos
            res.ss_onehot[0],               # 12: ss_H
            res.ss_onehot[1],               # 13: ss_E
            res.ss_onehot[2],               # 14: ss_C
            res.local_density,              # 15: local_density
            ca_norm[0],                     # 16: ca_x (centroid-normalized)
            ca_norm[1],                     # 17: ca_y
            ca_norm[2],                     # 18: ca_z
            r6d[0], r6d[1], r6d[2],        # 19-21: r6d_0..2
            r6d[3], r6d[4], r6d[5],        # 22-24: r6d_3..5
        ]

    # -------------------------------------------------------------------
    # 2. Build edges (four types)
    # -------------------------------------------------------------------
    edge_sources = []
    edge_targets = []
    edge_feats_list = []

    # Precompute CA coordinate matrix (centroid-normalized)
    ca_matrix = features.ca_coords_matrix  # (N, 3) global coords
    ca_norm_matrix = ca_matrix - centroid   # centroid-normalized

    # Build chain membership for sequential edge filtering
    chain_of_residue = [res.chain_id for res in residues]

    # ---- Type 0: Sequential edges ----
    for i in range(N - 1):
        if chain_of_residue[i] == chain_of_residue[i + 1]:
            # Forward edge i → i+1
            _add_edge(
                edge_sources, edge_targets, edge_feats_list,
                i, i + 1, edge_type=0, N=N,
                ca_norm_matrix=ca_norm_matrix,
                residues=residues
            )
            # Backward edge i+1 → i
            _add_edge(
                edge_sources, edge_targets, edge_feats_list,
                i + 1, i, edge_type=0, N=N,
                ca_norm_matrix=ca_norm_matrix,
                residues=residues
            )

    # ---- Type 1: Spatial edges (CA-CA < 8 Å, |i-j| > 1) ----
    # Compute pairwise CA distances
    for i in range(N):
        for j in range(i + 1, N):
            if abs(i - j) <= 1:
                continue
            dist = np.linalg.norm(ca_matrix[i] - ca_matrix[j])
            if dist < SPATIAL_CUTOFF:
                # Bidirectional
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

    # ---- Type 2: Hydrogen bond edges (N...O < 3.5 Å, |i-j| > 2) ----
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

            # Check N_i ... O_j
            if N_i is not None and O_j is not None:
                d = np.linalg.norm(N_i - O_j)
                if d < HBOND_CUTOFF:
                    hbond = True
                    hbond_dist = min(hbond_dist, d)

            # Check N_j ... O_i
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

    # ---- Type 3: Hydrophobic contact edges (CB-CB < 5 Å, |i-j| > 1) ----
    for i in range(N):
        if residues[i].resname not in HYDROPHOBIC_RESIDUES:
            continue
        # Use CB for most residues, CA for GLY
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

    # Assemble edge arrays
    if edge_sources:
        edge_index = np.array([edge_sources, edge_targets], dtype=np.int32)
        edge_features = np.array(edge_feats_list, dtype=np.float32)
    else:
        edge_index = np.zeros((2, 0), dtype=np.int32)
        edge_features = np.zeros((0, EDGE_DIM), dtype=np.float32)

    # -------------------------------------------------------------------
    # 3. Build global features (27,)
    # -------------------------------------------------------------------
    global_features = np.zeros(GLOBAL_DIM, dtype=np.float32)
    global_features[0] = features.n_residues / 1000.0          # n_residues_norm
    global_features[1] = features.n_chains / 10.0              # n_chains_norm
    global_features[2] = features.radius_of_gyration / 50.0    # Rg_norm

    # Residue composition (20 values) — ordered by AA_VOCAB index
    sorted_aa = sorted(
        [(name, idx) for name, idx in AA_VOCAB.items() if name != 'UNK'],
        key=lambda x: x[1]
    )
    for k, (aa_name, aa_idx) in enumerate(sorted_aa):
        global_features[3 + k] = features.residue_composition.get(aa_name, 0.0)

    # SS distribution (3 values)
    global_features[23] = features.ss_distribution.get('H', 0.0)
    global_features[24] = features.ss_distribution.get('E', 0.0)
    global_features[25] = features.ss_distribution.get('C', 0.0)

    # Chain count
    global_features[26] = float(features.n_chains)

    # -------------------------------------------------------------------
    # 4. Build residue metadata
    # -------------------------------------------------------------------
    residue_metadata = [
        {
            'chain_id': res.chain_id,
            'resname': res.resname,
            'resseq': res.resseq,
            'vocab_idx': res.vocab_idx,
        }
        for res in residues
    ]

    # -------------------------------------------------------------------
    # 5. Build SSE graph
    # -------------------------------------------------------------------
    sse_nodes, sse_edge_index, sse_edge_features, residue_to_sse = _build_sse_graph(
        residues, N
    )

    # -------------------------------------------------------------------
    # 6. Log summary
    # -------------------------------------------------------------------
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
    """Add a single directed edge (i -> j) with computed features."""
    sources.append(i)
    targets.append(j)

    # Distance (CA-CA if not provided)
    if distance is None:
        diff = ca_norm_matrix[j] - ca_norm_matrix[i]
        distance = float(np.linalg.norm(diff))

    # Direction vector (unit vector from i to j in centroid-normalized coords)
    diff = ca_norm_matrix[j] - ca_norm_matrix[i]
    dist_norm_val = np.linalg.norm(diff)
    if dist_norm_val > 1e-8:
        direction = diff / dist_norm_val
    else:
        direction = np.zeros(3)

    # Relative frame transform
    R_ij_flat, t_ij = _get_relative_frame_features(residues[i], residues[j])

    # Assemble edge feature vector
    feat = np.zeros(EDGE_DIM, dtype=np.float32)
    feat[0] = edge_type / 3.0                     # edge_type_norm
    feat[1] = distance / 20.0                     # distance_norm
    feat[2] = direction[0]                         # dir_x
    feat[3] = direction[1]                         # dir_y
    feat[4] = direction[2]                         # dir_z
    feat[5] = abs(i - j) / float(N)               # seq_gap_norm
    feat[6:15] = R_ij_flat.astype(np.float32)      # R_ij_flat (9)
    feat[15:18] = t_ij.astype(np.float32)          # t_ij (3)

    feats_list.append(feat)


def _build_sse_graph(
    residues: List[ResidueFeatures], N: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build secondary structure element (SSE) coarse graph."""
    if N == 0:
        return (
            np.zeros((0, SSE_NODE_DIM), dtype=np.float32),
            np.zeros((2, 0), dtype=np.int32),
            np.zeros((0, 1), dtype=np.float32),
            np.zeros(0, dtype=np.int32),
        )

    # Identify contiguous runs of same SS label
    runs = []  # list of (ss_label, start_idx, end_idx)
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

    # SSE node features: [ss_type_onehot(3), length_norm(1),
    #                     mean_hydrophobicity(1), mean_charge(1),
    #                     start_idx_norm(1), end_idx_norm(1)] = 8 dims
    sse_nodes = np.zeros((S, SSE_NODE_DIM), dtype=np.float32)

    for s_idx, (ss_label, start, end) in enumerate(runs):
        length = end - start

        # Map residues to this SSE
        for r in range(start, end):
            residue_to_sse[r] = s_idx

        # SS type one-hot
        ss_onehot = [0.0, 0.0, 0.0]
        if ss_label == 'H':
            ss_onehot[0] = 1.0
        elif ss_label == 'E':
            ss_onehot[1] = 1.0
        else:
            ss_onehot[2] = 1.0

        # Mean hydrophobicity and charge over run
        mean_hydro = np.mean([residues[r].hydrophobicity for r in range(start, end)])
        mean_charge = np.mean([residues[r].charge for r in range(start, end)])

        sse_nodes[s_idx] = [
            ss_onehot[0],                    # ss_H
            ss_onehot[1],                    # ss_E
            ss_onehot[2],                    # ss_C
            length / float(N),               # length_norm
            mean_hydro,                      # mean_hydrophobicity
            mean_charge,                     # mean_charge
            start / float(N),                # start_idx_norm
            end / float(N),                  # end_idx_norm
        ]

    # SSE edges: connect adjacent SSE nodes (|sse_i - sse_j| == 1)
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
