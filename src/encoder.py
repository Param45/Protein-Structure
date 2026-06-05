"""Canonical encoding schema for protein graphs."""

import sys
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
from datetime import datetime
import logging
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.graph_builder import ProteinGraph

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class EncodedProtein:
    """Canonical encoded representation of a protein."""
    pdb_id: str
    schema_version: str                     # "1.0.0"
    node_features: np.ndarray               # (N, 25) float32
    edge_index: np.ndarray                  # (2, E) int32
    edge_features: np.ndarray               # (E, 18) float32
    global_features: np.ndarray             # (27,) float32
    centroid: np.ndarray                    # (3,) float64 — full precision for coord recovery
    vocab_indices: np.ndarray               # (N,) int32 — raw integer vocab indices
    ca_coords_normalized: np.ndarray        # (N, 3) float32 — centroid-subtracted
    residue_metadata: List[Dict]            # chain_id, resname, resseq per residue
    frame_rotations: np.ndarray             # (N, 9) float32 — flattened rotation matrices
    frame_translations: np.ndarray          # (N, 3) float32 — = CA coords normalized
    sse_nodes: np.ndarray                   # (S, 8) float32
    sse_edges: np.ndarray                   # (2, E_sse) int32
    residue_to_sse: np.ndarray              # (N,) int32
    encoding_stats: Dict                    # summary statistics


# ---------------------------------------------------------------------------
# Encoding
# ---------------------------------------------------------------------------

def encode(graph: ProteinGraph) -> EncodedProtein:
    """Encode a ProteinGraph into the canonical EncodedProtein format."""
    N = graph.n_nodes

    # Node features (already float32 from graph builder)
    node_features = graph.node_features.astype(np.float32)

    # Edge data
    edge_index = graph.edge_index.astype(np.int32)
    edge_features = graph.edge_features.astype(np.float32)

    # Global features
    global_features = graph.global_features.astype(np.float32)

    # Centroid at full precision for exact coordinate recovery
    centroid = graph.centroid.astype(np.float64)

    # Vocabulary indices (raw integers for lossless discrete recovery)
    vocab_indices = np.array(
        [m['vocab_idx'] for m in graph.residue_metadata],
        dtype=np.int32
    )

    # CA coordinates (centroid-normalized) — from node_features columns 16-18
    ca_coords_normalized = node_features[:, 16:19].copy()

    # Frame rotations and translations
    frame_rotations = np.zeros((N, 9), dtype=np.float32)
    frame_translations = np.zeros((N, 3), dtype=np.float32)

    # Reconstruct from node_features: r6d is in columns 19-24
    # But we need full 9-element rotation, which we can get from the
    # edge features' R_ij relative to identity, or from the original features.
    # Actually, we stored r6d (6D) in node_features. For lossless storage,
    # we need the full 3x3 rotation. We reconstruct from the 6D representation.
    from src.frame_algebra import rotation_from_6d

    for i in range(N):
        r6d = node_features[i, 19:25].astype(np.float64)
        if np.any(r6d != 0):
            R = rotation_from_6d(r6d)
            frame_rotations[i] = R.flatten().astype(np.float32)
        # else stays zeros

    frame_translations = ca_coords_normalized.copy()

    # SSE data
    sse_nodes = graph.sse_graph_nodes.astype(np.float32)
    sse_edge_index = graph.sse_graph_edges[0].astype(np.int32)
    residue_to_sse = graph.residue_to_sse.astype(np.int32)

    # Compute encoding statistics
    E = edge_index.shape[1] if edge_index.ndim == 2 and edge_index.shape[1] > 0 else 0

    edge_type_counts = {}
    if E > 0:
        edge_types_raw = (edge_features[:, 0] * 3.0).astype(np.int32)
        for t in range(4):
            edge_type_counts[t] = int(np.sum(edge_types_raw == t))
    else:
        for t in range(4):
            edge_type_counts[t] = 0

    # Check if all frames are valid (non-zero)
    has_all_frames = bool(np.all(np.any(frame_rotations != 0, axis=1)))

    # Mean of each node feature column
    mean_node_feature = node_features.mean(axis=0).tolist()

    encoding_stats = {
        'n_residues': int(N),
        'n_edges': int(E),
        'n_sse_nodes': int(sse_nodes.shape[0]),
        'edge_type_counts': {str(k): v for k, v in edge_type_counts.items()},
        'has_all_frames': has_all_frames,
        'mean_node_feature': mean_node_feature,
        'encoded_at': datetime.utcnow().isoformat() + 'Z',
    }

    logger.info(
        f"Encoded {graph.pdb_id}: {N} residues, {E} edges, "
        f"{sse_nodes.shape[0]} SSE nodes"
    )

    return EncodedProtein(
        pdb_id=graph.pdb_id,
        schema_version="1.0.0",
        node_features=node_features,
        edge_index=edge_index,
        edge_features=edge_features,
        global_features=global_features,
        centroid=centroid,
        vocab_indices=vocab_indices,
        ca_coords_normalized=ca_coords_normalized,
        residue_metadata=graph.residue_metadata,
        frame_rotations=frame_rotations,
        frame_translations=frame_translations,
        sse_nodes=sse_nodes,
        sse_edges=sse_edge_index,
        residue_to_sse=residue_to_sse,
        encoding_stats=encoding_stats,
    )


# ---------------------------------------------------------------------------
# Save / Load
# ---------------------------------------------------------------------------

def save_encoded(encoded: EncodedProtein, output_dir: str) -> str:
    """Save EncodedProtein to disk as .npz + JSON sidecar."""
    os.makedirs(output_dir, exist_ok=True)

    pdb_id = encoded.pdb_id.lower()
    npz_path = os.path.join(output_dir, f"{pdb_id}_encoded.npz")
    json_path = os.path.join(output_dir, f"{pdb_id}_residue_metadata.json")

    # Save arrays to npz
    np.savez_compressed(
        npz_path,
        node_features=encoded.node_features,
        edge_index=encoded.edge_index,
        edge_features=encoded.edge_features,
        global_features=encoded.global_features,
        centroid=encoded.centroid,
        vocab_indices=encoded.vocab_indices,
        ca_coords_normalized=encoded.ca_coords_normalized,
        frame_rotations=encoded.frame_rotations,
        frame_translations=encoded.frame_translations,
        sse_nodes=encoded.sse_nodes,
        sse_edges=encoded.sse_edges,
        residue_to_sse=encoded.residue_to_sse,
        schema_version=np.array([encoded.schema_version]),
        pdb_id=np.array([encoded.pdb_id]),
    )

    # Save metadata as JSON sidecar
    sidecar = {
        'pdb_id': encoded.pdb_id,
        'schema_version': encoded.schema_version,
        'residue_metadata': encoded.residue_metadata,
        'encoding_stats': encoded.encoding_stats,
    }
    with open(json_path, 'w') as f:
        json.dump(sidecar, f, indent=2)

    logger.info(f"Saved encoded protein to {npz_path} and {json_path}")
    return npz_path

