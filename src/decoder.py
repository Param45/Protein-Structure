import sys
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import logging
import math
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.encoder import EncodedProtein
from configs.biochem_tables import (
    AA_VOCAB, HYDROPHOBICITY, CHARGE, AROMATIC, POLARITY, MOL_WEIGHT,
    SS_LABELS, AA_3TO1
)

logger = logging.getLogger(__name__)

VOCAB_TO_RESNAME = {v: k for k, v in AA_VOCAB.items()}


# Data class
@dataclass
class DecodedProtein:
    pdb_id: str
    residue_sequence: List[str]                                     # 3-letter resnames
    chain_structure: Dict[str, List[int]]                           # chain_id → residue global indices
    ca_coords: np.ndarray                                           # (N, 3) reconstructed CA coords (global)
    pairwise_distances: np.ndarray                                  # (N, N) float32
    node_features: np.ndarray                                       # (N, 25)
    edge_index: np.ndarray                                          # (2, E)
    edge_features: np.ndarray                                       # (E, 18)
    global_features: np.ndarray                                     # (27,)
    backbone_frames: List[Optional[Tuple[np.ndarray, np.ndarray]]]  # (R, t) per residue
    vocab_indices: np.ndarray                                       # (N,) int32
    sse_assignment: np.ndarray                                      # (N,) residue_to_sse
    physicochemical_summary: pd.DataFrame                           # N rows


# Decoding
def decode(encoded: EncodedProtein) -> DecodedProtein:
    N = encoded.ca_coords_normalized.shape[0]

    residue_sequence = [m['resname'] for m in encoded.residue_metadata]

    chain_structure = {}
    for idx, m in enumerate(encoded.residue_metadata):
        chain_id = m['chain_id']
        if chain_id not in chain_structure:
            chain_structure[chain_id] = []
        chain_structure[chain_id].append(idx)

    ca_coords_norm = encoded.ca_coords_normalized.astype(np.float64)
    centroid = encoded.centroid.astype(np.float64)
    ca_coords = ca_coords_norm + centroid  # (N, 3)

    from src.frame_algebra import rotation_from_6d
    frame_rotations = np.zeros((N, 9), dtype=np.float32)
    for i in range(N):
        r6d = encoded.r6d_features[i].astype(np.float64)
        if np.any(r6d != 0):
            R = rotation_from_6d(r6d)
            frame_rotations[i] = R.flatten().astype(np.float32)

    backbone_frames = []
    for i in range(N):
        rot_flat = frame_rotations[i].astype(np.float64)
        if np.any(rot_flat != 0):
            R = rot_flat.reshape(3, 3)
            t = ca_coords[i].copy()
            backbone_frames.append((R, t))
        else:
            backbone_frames.append(None)

    node_features = np.zeros((N, 25), dtype=np.float32)
    node_features[:, 0] = encoded.vocab_indices.astype(np.float32) / 20.0
    node_features[:, 1:6] = encoded.physicochemical_features.astype(np.float32)
    node_features[:, 6:12] = encoded.torsion_features.astype(np.float32)
    
    ss_onehot = np.zeros((N, 3), dtype=np.float32)
    ss_onehot[np.arange(N), encoded.ss_labels] = 1.0
    node_features[:, 12:15] = ss_onehot
    
    node_features[:, 15] = encoded.local_density.astype(np.float32)
    node_features[:, 16:19] = encoded.ca_coords_normalized
    node_features[:, 19:25] = encoded.r6d_features

    E = encoded.edge_index.shape[1] if encoded.edge_index.ndim == 2 else 0
    edge_index = encoded.edge_index.astype(np.int32)
    edge_features = np.zeros((E, 18), dtype=np.float32)
    
    if E > 0:
        src = edge_index[0]
        dst = edge_index[1]
        
        diff = encoded.ca_coords_normalized[dst] - encoded.ca_coords_normalized[src]
        distances = np.linalg.norm(diff, axis=1)
        
        direction = np.zeros((E, 3), dtype=np.float32)
        non_zero = distances > 1e-8
        direction[non_zero] = diff[non_zero] / distances[non_zero][:, np.newaxis]
        
        edge_features[:, 0] = encoded.edge_types.astype(np.float32) / 3.0
        edge_features[:, 1] = distances / 20.0
        edge_features[:, 2:5] = direction
        edge_features[:, 5:18] = encoded.edge_features_compact.astype(np.float32)

    diff_matrix = ca_coords[:, np.newaxis, :] - ca_coords[np.newaxis, :, :]  # (N, N, 3)
    pairwise_distances = np.sqrt(np.sum(diff_matrix ** 2, axis=2)).astype(np.float32)

    global_features = encoded.global_features.copy()
    vocab_indices = encoded.vocab_indices.astype(np.int32)
    sse_assignment = encoded.residue_to_sse.astype(np.int32)

    records = []
    for i in range(N):
        resname = residue_sequence[i]
        phi_sin = float(node_features[i, 6])
        phi_cos = float(node_features[i, 7])
        psi_sin = float(node_features[i, 8])
        psi_cos = float(node_features[i, 9])

        if abs(phi_sin) < 1e-7 and abs(phi_cos) < 1e-7:
            phi = float('nan')
        else:
            phi = math.degrees(math.atan2(phi_sin, phi_cos))

        if abs(psi_sin) < 1e-7 and abs(psi_cos) < 1e-7:
            psi = float('nan')
        else:
            psi = math.degrees(math.atan2(psi_sin, psi_cos))

        ss_h = float(node_features[i, 12])
        ss_e = float(node_features[i, 13])
        ss_c = float(node_features[i, 14])
        if ss_h > ss_e and ss_h > ss_c:
            ss_label = 'H'
        elif ss_e > ss_c:
            ss_label = 'E'
        else:
            ss_label = 'C'

        records.append({
            'resname': resname,
            'hydrophobicity': float(node_features[i, 1]),
            'charge': float(node_features[i, 2]),
            'aromatic': int(round(float(node_features[i, 3]))),
            'polarity': int(round(float(node_features[i, 4]))),
            'phi': phi,
            'psi': psi,
            'ss_label': ss_label,
        })

    physicochemical_summary = pd.DataFrame(records)

    logger.info(
        f"Decoded {encoded.pdb_id}: {N} residues, "
        f"{len(chain_structure)} chain(s), "
        f"CA coords shape {ca_coords.shape}"
    )

    return DecodedProtein(
        pdb_id=encoded.pdb_id,
        residue_sequence=residue_sequence,
        chain_structure=chain_structure,
        ca_coords=ca_coords.astype(np.float32),
        pairwise_distances=pairwise_distances,
        node_features=node_features,
        edge_index=edge_index,
        edge_features=edge_features,
        global_features=global_features,
        backbone_frames=backbone_frames,
        vocab_indices=vocab_indices,
        sse_assignment=sse_assignment,
        physicochemical_summary=physicochemical_summary,
    )
