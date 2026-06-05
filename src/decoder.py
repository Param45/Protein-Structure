"""Deterministic feature decoder for protein graphs."""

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

# Reverse lookup: vocab_idx → resname
VOCAB_TO_RESNAME = {v: k for k, v in AA_VOCAB.items()}


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class DecodedProtein:
    """Decoded protein representation from EncodedProtein."""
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


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

def decode(encoded: EncodedProtein) -> DecodedProtein:
    """Decode EncodedProtein back to a full DecodedProtein representation."""
    N = encoded.node_features.shape[0]

    # -------------------------------------------------------------------
    # Step 1: Recover residue sequence
    # -------------------------------------------------------------------
    residue_sequence = [m['resname'] for m in encoded.residue_metadata]

    # -------------------------------------------------------------------
    # Step 2: Recover chain structure
    # -------------------------------------------------------------------
    chain_structure = {}
    for idx, m in enumerate(encoded.residue_metadata):
        chain_id = m['chain_id']
        if chain_id not in chain_structure:
            chain_structure[chain_id] = []
        chain_structure[chain_id].append(idx)

    # -------------------------------------------------------------------
    # Step 3: Reconstruct CA coordinates
    # -------------------------------------------------------------------
    ca_coords_norm = encoded.ca_coords_normalized.astype(np.float64)
    centroid = encoded.centroid.astype(np.float64)
    ca_coords = ca_coords_norm + centroid  # (N, 3)

    # -------------------------------------------------------------------
    # Step 4: Reconstruct backbone frames
    # -------------------------------------------------------------------
    backbone_frames = []
    for i in range(N):
        rot_flat = encoded.frame_rotations[i].astype(np.float64)
        if np.any(rot_flat != 0):
            R = rot_flat.reshape(3, 3)
            t = ca_coords[i].copy()
            backbone_frames.append((R, t))
        else:
            backbone_frames.append(None)

    # -------------------------------------------------------------------
    # Step 5: Compute pairwise distance matrix
    # -------------------------------------------------------------------
    # Efficient vectorized computation
    diff = ca_coords[:, np.newaxis, :] - ca_coords[np.newaxis, :, :]  # (N, N, 3)
    pairwise_distances = np.sqrt(np.sum(diff ** 2, axis=2)).astype(np.float32)

    # -------------------------------------------------------------------
    # Step 6: Pass through features directly
    # -------------------------------------------------------------------
    node_features = encoded.node_features.copy()
    edge_index = encoded.edge_index.copy()
    edge_features = encoded.edge_features.copy()
    global_features = encoded.global_features.copy()
    vocab_indices = encoded.vocab_indices.copy()
    sse_assignment = encoded.residue_to_sse.copy()

    # -------------------------------------------------------------------
    # Step 7: Build physicochemical summary DataFrame
    # -------------------------------------------------------------------
    records = []
    for i in range(N):
        resname = residue_sequence[i]
        # Recover torsion angles from sin/cos in node_features
        phi_sin = float(node_features[i, 6])
        phi_cos = float(node_features[i, 7])
        psi_sin = float(node_features[i, 8])
        psi_cos = float(node_features[i, 9])

        # Recover angles (0, 0 means NaN)
        if abs(phi_sin) < 1e-7 and abs(phi_cos) < 1e-7:
            phi = float('nan')
        else:
            phi = math.degrees(math.atan2(phi_sin, phi_cos))

        if abs(psi_sin) < 1e-7 and abs(psi_cos) < 1e-7:
            psi = float('nan')
        else:
            psi = math.degrees(math.atan2(psi_sin, psi_cos))

        # Recover SS label from one-hot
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
