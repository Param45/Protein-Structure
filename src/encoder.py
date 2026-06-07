import sys
import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
from datetime import datetime
import logging
import json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.graph_builder import ProteinGraph

logger = logging.getLogger(__name__)


# Data class
@dataclass
class EncodedProtein:
    pdb_id: str
    schema_version: str                   
    
    # Compact Node Features
    vocab_indices: np.ndarray             
    physicochemical_features: np.ndarray   
    torsion_features: np.ndarray           
    ss_labels: np.ndarray                   
    local_density: np.ndarray               
    ca_coords_normalized: np.ndarray        
    r6d_features: np.ndarray                
    
    # Compact Edge Features
    edge_index: np.ndarray                  
    edge_types: np.ndarray                  
    edge_features_compact: np.ndarray       
    
    # Global and other features
    global_features: np.ndarray             
    centroid: np.ndarray                    
    residue_metadata: List[Dict]            
    
    # SSE Graph
    sse_nodes: np.ndarray                   
    sse_edges: np.ndarray                   
    residue_to_sse: np.ndarray              
    
    encoding_stats: Dict                   


# Encoding
def encode(graph: ProteinGraph) -> EncodedProtein:
    N = graph.n_nodes
    node_features = graph.node_features.astype(np.float32)
    
    vocab_indices = np.array(
        [m['vocab_idx'] for m in graph.residue_metadata],
        dtype=np.uint8
    )
    physicochemical_features = node_features[:, 1:6].astype(np.float16)
    torsion_features = node_features[:, 6:12].astype(np.float16)
    ss_labels = np.argmax(node_features[:, 12:15], axis=1).astype(np.uint8)
    local_density = node_features[:, 15].astype(np.float16)
    ca_coords_normalized = node_features[:, 16:19].astype(np.float32)
    r6d_features = node_features[:, 19:25].astype(np.float32)
    
    edge_index = graph.edge_index.astype(np.int16)
    
    if graph.edge_features.shape[0] > 0:
        edge_types = np.round(graph.edge_features[:, 0] * 3.0).astype(np.uint8)
        edge_features_compact = graph.edge_features[:, 5:18].astype(np.float16)
    else:
        edge_types = np.zeros(0, dtype=np.uint8)
        edge_features_compact = np.zeros((0, 13), dtype=np.float16)
        
    global_features = graph.global_features.astype(np.float32)
    centroid = graph.centroid.astype(np.float64)
    
    sse_nodes = graph.sse_graph_nodes.astype(np.float16)
    sse_edge_index = graph.sse_graph_edges[0].astype(np.int16)
    residue_to_sse = graph.residue_to_sse.astype(np.int16)
    
    E = edge_index.shape[1] if edge_index.ndim == 2 and edge_index.shape[1] > 0 else 0
    
    edge_type_counts = {}
    for t in range(4):
        edge_type_counts[t] = int(np.sum(edge_types == t)) if E > 0 else 0
        
    has_all_frames = bool(np.all(np.any(r6d_features != 0, axis=1)))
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
        vocab_indices=vocab_indices,
        physicochemical_features=physicochemical_features,
        torsion_features=torsion_features,
        ss_labels=ss_labels,
        local_density=local_density,
        ca_coords_normalized=ca_coords_normalized,
        r6d_features=r6d_features,
        edge_index=edge_index,
        edge_types=edge_types,
        edge_features_compact=edge_features_compact,
        global_features=global_features,
        centroid=centroid,
        residue_metadata=graph.residue_metadata,
        sse_nodes=sse_nodes,
        sse_edges=sse_edge_index,
        residue_to_sse=residue_to_sse,
        encoding_stats=encoding_stats,
    )


def save_encoded(encoded: EncodedProtein, output_dir: str) -> str:
    """Save EncodedProtein to disk as .npz + JSON sidecar."""
    os.makedirs(output_dir, exist_ok=True)
    
    pdb_id = encoded.pdb_id.lower()
    npz_path = os.path.join(output_dir, f"{pdb_id}_encoded.npz")
    json_path = os.path.join(output_dir, f"{pdb_id}_residue_metadata.json")
    
    np.savez_compressed(
        npz_path,
        vocab_indices=encoded.vocab_indices,
        physicochemical_features=encoded.physicochemical_features,
        torsion_features=encoded.torsion_features,
        ss_labels=encoded.ss_labels,
        local_density=encoded.local_density,
        ca_coords_normalized=encoded.ca_coords_normalized,
        r6d_features=encoded.r6d_features,
        edge_index=encoded.edge_index,
        edge_types=encoded.edge_types,
        edge_features_compact=encoded.edge_features_compact,
        global_features=encoded.global_features,
        centroid=encoded.centroid,
        sse_nodes=encoded.sse_nodes,
        sse_edges=encoded.sse_edges,
        residue_to_sse=encoded.residue_to_sse,
        schema_version=np.array([encoded.schema_version]),
        pdb_id=np.array([encoded.pdb_id]),
    )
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


def load_encoded(npz_path: str, json_path: Optional[str] = None) -> EncodedProtein:
    """Load EncodedProtein from disk."""
    if json_path is None:
        json_path = npz_path.replace('_encoded.npz', '_residue_metadata.json')
        
    data = np.load(npz_path, allow_pickle=True)
    with open(json_path, 'r') as f:
        sidecar = json.load(f)
        
    pdb_id = str(data['pdb_id'][0]) if 'pdb_id' in data else sidecar['pdb_id']
    schema_version = str(data['schema_version'][0]) if 'schema_version' in data else sidecar['schema_version']
    
    return EncodedProtein(
        pdb_id=pdb_id,
        schema_version=schema_version,
        vocab_indices=data['vocab_indices'],
        physicochemical_features=data['physicochemical_features'],
        torsion_features=data['torsion_features'],
        ss_labels=data['ss_labels'],
        local_density=data['local_density'],
        ca_coords_normalized=data['ca_coords_normalized'],
        r6d_features=data['r6d_features'],
        edge_index=data['edge_index'],
        edge_types=data['edge_types'],
        edge_features_compact=data['edge_features_compact'],
        global_features=data['global_features'],
        centroid=data['centroid'],
        residue_metadata=sidecar['residue_metadata'],
        sse_nodes=data['sse_nodes'],
        sse_edges=data['sse_edges'],
        residue_to_sse=data['residue_to_sse'],
        encoding_stats=sidecar['encoding_stats'],
    )

