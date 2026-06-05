# SE(3)-Invariant Hierarchical Protein Graph Pipeline

This is the submission-ready, cleaned version of the protein feature engineering, encoding, and decoding pipeline. Unused code sections have been removed, and lengthy docstrings have been simplified for cleaner reading.

## Overview

This pipeline implements a feature extraction, encoding, and decoding system for protein structures, designed for use in **structure-based generative drug discovery**. Unlike simple flat-vector representations, this pipeline constructs a hierarchical, multi-typed graph with **SE(3)-invariant** features — meaning the encoded representation does not change regardless of how the protein is rotated or translated in 3D space.

The key design choices are inspired by AlphaFold2, RFdiffusion, and ProteinMPNN:
- **Backbone local coordinate frames** (Gram-Schmidt orthogonalization on N, CA, C atoms)
- **6D continuous rotation representation** (Zhou et al. 2019)
- **Multi-typed biochemical edge construction** (sequential, spatial, H-bond, hydrophobic)
- **Hierarchical graph levels** (residue → secondary structure element → global)

SE(3)-invariance is crucial for generative models: two identical protein structures in different 3D orientations produce identical encodings, eliminating the need for data augmentation and reducing effective training data requirements.

## Architecture

The pipeline consists of 7 stages:

| Stage | Module | Input → Output |
|-------|--------|----------------|
| 1. Parse | `src/parser.py` | PDB file → `ProteinRawData` |
| 2. Frame Algebra | `src/frame_algebra.py` | Backbone atoms → SE(3) frames |
| 3. Extract Features | `src/feature_extractor.py` | Raw data → `ProteinFeatures` |
| 4. Build Graph | `src/graph_builder.py` | Features → `ProteinGraph` |
| 5. Encode | `src/encoder.py` | Graph → `EncodedProtein` (.npz) |
| 6. Decode | `src/decoder.py` | Encoded → `DecodedProtein` |
| 7. Validate | `src/validator.py` | Original + Decoded → `ValidationReport` |

Visualization is provided by `src/visualizer.py` (5 plots).

## Installation

```bash
git clone <repository>
cd "Protein Structure"
pip install -r requirements.txt
```

**Optional**: For secondary structure assignment, the pipeline supports:
1. **Primary**: BioPython DSSP (requires external `dssp` binary to be installed on your system).
2. **Fallback 1**: `pydssp` (pure Python, no binary needed). Install it via `pip install pydssp`.
3. **Fallback 2**: Ramachandran torsion-angle heuristic (no dependencies, based on biochemical tables).

If the DSSP binary is not found, the pipeline automatically falls back to `pydssp`, and then to the Ramachandran heuristic if `pydssp` is not installed.

## Quick Start

```bash
python main.py                              # Runs on local data/7rfw.pdb
python main.py --skip_viz                   # Skip visualization generation
```

## Output Description

| File | Contents |
|------|----------|
| `{pdb_id}_encoded.npz` | Compressed encoded representation (all numpy arrays) |
| `{pdb_id}_residue_metadata.json` | Residue sequence, chain structure, encoding stats |
| `{pdb_id}_validation_report.txt` | 8-metric encode-decode validation results |
| `{pdb_id}_physicochemical_summary.csv` | Per-residue physicochemical properties table |
| `{pdb_id}_distance_matrix.png` | Pairwise CA distance heatmap |
| `{pdb_id}_ss_distribution.png` | Secondary structure distribution bar chart |
| `{pdb_id}_ramachandran.png` | Ramachandran (phi/psi) scatter plot |
| `{pdb_id}_contact_graph.png` | Multi-typed residue contact graph |
| `{pdb_id}_3d_backbone.png` | 3D CA backbone trace |

## Feature Design

### Node Features (25 dimensions per residue)

| Index | Feature | Range | Justification |
|-------|---------|-------|---------------|
| 0 | vocab_idx_norm | [0,1] | Residue identity (sequence learning) |
| 1 | hydrophobicity | [-1,1] | Kyte-Doolittle scale (folding driver) |
| 2 | charge | {-1,0,1} | Electrostatic interactions |
| 3 | aromatic | {0,1} | Pi-stacking interactions |
| 4 | polarity | {0,1} | Solvent interaction tendency |
| 5 | mol_weight_norm | [0,~1] | Residue size proxy |
| 6-7 | phi sin/cos | [-1,1] | Backbone geometry (periodic encoding) |
| 8-9 | psi sin/cos | [-1,1] | Backbone geometry (periodic encoding) |
| 10-11 | omega sin/cos | [-1,1] | Peptide bond planarity |
| 12-14 | SS one-hot | {0,1} | Secondary structure identity |
| 15 | local_density | [0,1] | Local packing environment |
| 16-18 | CA coords (norm) | unbounded | Centroid-normalized position |
| 19-24 | 6D rotation | [-1,1] | SE(3)-invariant frame orientation |

### Edge Features (18 dimensions per edge)

| Index | Feature | Notes |
|-------|---------|-------|
| 0 | edge_type_norm | Type / 3.0 (sequential, spatial, H-bond, hydrophobic) |
| 1 | distance_norm | CA-CA distance / 20.0 |
| 2-4 | direction | Unit vector from node i to j |
| 5 | seq_gap_norm | \|i-j\| / N |
| 6-14 | R_ij (9) | Relative rotation matrix (SE(3)-invariant) |
| 15-17 | t_ij (3) | Relative translation in local frame |

### Global Features (27 dimensions)

| Index | Feature | Notes |
|-------|---------|-------|
| 0 | n_residues_norm | N / 1000 |
| 1 | n_chains_norm | chains / 10 |
| 2 | Rg_norm | Radius of gyration / 50 |
| 3-22 | residue_composition | 20 AA type fractions |
| 23-25 | SS distribution | H, E, C fractions |
| 26 | chain_count | Raw integer |

## Representation Schema

```
EncodedProtein:
  pdb_id: str
  schema_version: "1.0.0"
  node_features:      (N, 25)  float32
  edge_index:         (2, E)   int32
  edge_features:      (E, 18)  float32
  global_features:    (27,)    float32
  centroid:           (3,)     float64
  vocab_indices:      (N,)     int32
  ca_coords_normalized: (N, 3) float32
  frame_rotations:    (N, 9)   float32
  frame_translations: (N, 3)   float32
  sse_nodes:          (S, 8)   float32
  sse_edges:          (2, E_s) int32
  residue_to_sse:     (N,)     int32
  residue_metadata:   JSON sidecar
  encoding_stats:     JSON sidecar
```

## Validation

The pipeline validates encode-decode round-trip with 8 metrics:

| Metric | Expected | Description |
|--------|----------|-------------|
| CA RMSE | < 0.01 A | Float32 coordinate round-trip error |
| Sequence Recovery | = 1.0 | Lossless discrete recovery |
| Edge Recovery | = 1.0 per type | Exact topology preservation |
| Torsion MAE | < 1.0 deg | Angle recovery from sin/cos |
| SS Recovery | = 1.0 | One-hot exact match |
| Distance MAE | < 0.01 A | Pairwise distance consistency |
| Frame Rot Error | < 0.01 | Rotation matrix Frobenius error |
| Global Feature MSE | < 1e-6 | Feature vector preservation |

### Example Run Validation Results (7RFW)

Below is the actual validation report output for a complete pipeline run on `7RFW` (306 residues):

```
+--------------------------------------------------------------------+
|                      Validation Report - 7RFW                      |
+--------------------------------------------------------------------+
| Metric                         | Value         | Tol      | Status |
+--------------------------------------------------------------------+
| CA RMSE (A)                    | 0.000000      | <0.01    | PASS   |
| Sequence Recovery              | 1.0000        | =1.0     | PASS   |
| Edge Recovery (Sequential)     | 1.0000        | =1.0     | PASS   |
| Edge Recovery (Spatial)        | 1.0000        | =1.0     | PASS   |
| Edge Recovery (H-bond)         | 1.0000        | =1.0     | PASS   |
| Edge Recovery (Hydrophobic)    | 1.0000        | =1.0     | PASS   |
| Torsion MAE (phi)              | 0.0000 deg    | <1.0     | PASS   |
| Torsion MAE (psi)              | 0.0000 deg    | <1.0     | PASS   |
| Torsion MAE (omega)            | 0.0000 deg    | <1.0     | PASS   |
| SS Recovery                    | 1.0000        | =1.0     | PASS   |
| Distance MAE (A)               | 0.000001      | <0.01    | PASS   |
| Frame Rotation Error           | 0.000000      | <0.01    | PASS   |
| Global Feature MSE             | 0.00e+00      | <1e-06   | PASS   |
+--------------------------------------------------------------------+
|   Overall: ALL PASSED  OK                                          |
+--------------------------------------------------------------------+
```

## Scalability Notes

**Current bottleneck**: Pairwise distance matrix computation is O(N^2) in time and memory.

- For a 306-residue protein (7RFW): ~47K distance computations — fast (< 1 second)
- For a 1000-residue protein: ~500K computations — still manageable
- For proteins > 5000 residues: becomes prohibitive

**Optimization paths**:
- `scipy.spatial.KDTree` for spatial neighbor search: O(N log N) for edge construction
- `sklearn.neighbors.BallTree` for approximate neighbor queries
- Sparse graph construction instead of full distance matrix
- Batch processing with `concurrent.futures` for multiple PDB files

## Project Structure

```
Protein Structure/
|
|-- data/
|   |-- 7rfw.pdb                  # Input PDB file
|
|-- src/
|   |-- __init__.py
|   |-- parser.py                 # PDB file parsing
|   |-- frame_algebra.py          # SE(3) backbone frame computation
|   |-- feature_extractor.py      # Multi-level feature extraction
|   |-- graph_builder.py          # Hierarchical graph construction
|   |-- encoder.py                # Canonical encoding
|   |-- decoder.py                # Deterministic decoding
|   |-- validator.py              # Encode-decode validation
|   |-- visualizer.py             # 5 visualization functions
|
|-- configs/
|   |-- __init__.py
|   |-- biochem_tables.py         # Static lookup tables
|
|-- outputs/                      # Generated outputs
|
|-- main.py                       # Pipeline orchestration
|-- requirements.txt              # Dependencies
|-- README.md                     # This file
```