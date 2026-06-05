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