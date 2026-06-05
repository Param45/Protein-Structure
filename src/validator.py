"""Encoding-decoding consistency validation."""

import sys
import os
from dataclasses import dataclass, field
from typing import Dict
import logging
import math
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.feature_extractor import ProteinFeatures
from src.graph_builder import ProteinGraph
from src.encoder import EncodedProtein
from src.decoder import DecodedProtein

logger = logging.getLogger(__name__)

# Tolerances
TOL_CA_RMSE = 0.01         # Angstroms
TOL_SEQ_RECOVERY = 1.0     # exact
TOL_EDGE_RECOVERY = 1.0    # exact
TOL_TORSION_MAE = 1.0      # degrees
TOL_SS_RECOVERY = 1.0      # exact
TOL_DIST_MAE = 0.01        # Angstroms
TOL_FRAME_ERROR = 0.01     # Frobenius
TOL_GLOBAL_MSE = 1e-6      # near-exact


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class ValidationReport:
    """Results of encode-decode validation."""
    pdb_id: str
    ca_rmse: float
    sequence_recovery: float
    edge_recovery_by_type: Dict[int, float]
    torsion_mae: Dict[str, float]          # keys: 'phi', 'psi', 'omega'
    ss_recovery: float
    distance_mae: float
    frame_rotation_error: float
    global_feature_mse: float
    all_passed: bool
    summary: str


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate(
    original_features: ProteinFeatures,
    original_graph: ProteinGraph,
    encoded: EncodedProtein,
    decoded: DecodedProtein
) -> ValidationReport:
    """Validate the encode-decode round-trip consistency."""
    N = original_features.n_residues

    # -------------------------------------------------------------------
    # Metric 1: CA Coordinate RMSE
    # -------------------------------------------------------------------
    ca_orig = original_features.ca_coords_matrix.astype(np.float64)
    ca_decoded = decoded.ca_coords.astype(np.float64)
    ca_rmse = float(np.sqrt(np.mean(np.sum((ca_orig - ca_decoded) ** 2, axis=1))))

    # -------------------------------------------------------------------
    # Metric 2: Sequence Recovery Rate
    # -------------------------------------------------------------------
    orig_vocab = np.array([r.vocab_idx for r in original_features.residues], dtype=np.int32)
    decoded_vocab = decoded.vocab_indices
    sequence_recovery = float(np.sum(orig_vocab == decoded_vocab)) / N

    # -------------------------------------------------------------------
    # Metric 3: Edge Recovery Rate (per type)
    # -------------------------------------------------------------------
    edge_recovery_by_type = {}
    orig_edge_features = original_graph.edge_features
    decoded_edge_features = decoded.edge_features

    for t in range(4):
        # Count original edges of this type
        orig_types = (orig_edge_features[:, 0] * 3.0).astype(np.int32)
        decoded_types = (decoded_edge_features[:, 0] * 3.0).astype(np.int32)

        orig_count = int(np.sum(orig_types == t))
        decoded_count = int(np.sum(decoded_types == t))

        if orig_count == 0:
            edge_recovery_by_type[t] = 1.0  # no edges to recover
        else:
            # Build edge sets for comparison
            orig_mask = orig_types == t
            decoded_mask = decoded_types == t

            orig_edges = set()
            for idx in np.where(orig_mask)[0]:
                src = int(original_graph.edge_index[0, idx])
                tgt = int(original_graph.edge_index[1, idx])
                orig_edges.add((src, tgt))

            decoded_edges = set()
            for idx in np.where(decoded_mask)[0]:
                src = int(decoded.edge_index[0, idx])
                tgt = int(decoded.edge_index[1, idx])
                decoded_edges.add((src, tgt))

            intersection = len(orig_edges & decoded_edges)
            edge_recovery_by_type[t] = intersection / len(orig_edges) if orig_edges else 1.0

    # -------------------------------------------------------------------
    # Metric 4: Torsion Angle Recovery
    # -------------------------------------------------------------------
    torsion_errors = {'phi': [], 'psi': [], 'omega': []}

    for i in range(N):
        res = original_features.residues[i]

        # Recover from decoded node features
        phi_sin = float(decoded.node_features[i, 6])
        phi_cos = float(decoded.node_features[i, 7])
        psi_sin = float(decoded.node_features[i, 8])
        psi_cos = float(decoded.node_features[i, 9])
        omega_sin = float(decoded.node_features[i, 10])
        omega_cos = float(decoded.node_features[i, 11])

        # Original sin/cos
        orig_phi_sin = float(original_graph.node_features[i, 6])
        orig_phi_cos = float(original_graph.node_features[i, 7])
        orig_psi_sin = float(original_graph.node_features[i, 8])
        orig_psi_cos = float(original_graph.node_features[i, 9])
        orig_omega_sin = float(original_graph.node_features[i, 10])
        orig_omega_cos = float(original_graph.node_features[i, 11])

        # Compute angular error from sin/cos pairs
        for name, o_sin, o_cos, d_sin, d_cos in [
            ('phi', orig_phi_sin, orig_phi_cos, phi_sin, phi_cos),
            ('psi', orig_psi_sin, orig_psi_cos, psi_sin, psi_cos),
            ('omega', orig_omega_sin, orig_omega_cos, omega_sin, omega_cos),
        ]:
            if abs(o_sin) < 1e-7 and abs(o_cos) < 1e-7:
                # NaN angle — decoded should also be (0,0)
                if abs(d_sin) < 1e-7 and abs(d_cos) < 1e-7:
                    torsion_errors[name].append(0.0)
                else:
                    torsion_errors[name].append(180.0)  # worst case
            else:
                orig_angle = math.atan2(o_sin, o_cos)
                decoded_angle = math.atan2(d_sin, d_cos)
                diff = abs(orig_angle - decoded_angle)
                # Wrap to [0, pi]
                diff = min(diff, 2 * math.pi - diff)
                torsion_errors[name].append(math.degrees(diff))

    torsion_mae = {
        k: float(np.mean(v)) if v else 0.0
        for k, v in torsion_errors.items()
    }

    # -------------------------------------------------------------------
    # Metric 5: Secondary Structure Recovery
    # -------------------------------------------------------------------
    ss_correct = 0
    for i in range(N):
        # Original SS from one-hot in graph node features
        orig_ss_h = float(original_graph.node_features[i, 12])
        orig_ss_e = float(original_graph.node_features[i, 13])
        orig_ss_c = float(original_graph.node_features[i, 14])

        dec_ss_h = float(decoded.node_features[i, 12])
        dec_ss_e = float(decoded.node_features[i, 13])
        dec_ss_c = float(decoded.node_features[i, 14])

        # Compare one-hot vectors directly
        if (abs(orig_ss_h - dec_ss_h) < 1e-3 and
            abs(orig_ss_e - dec_ss_e) < 1e-3 and
            abs(orig_ss_c - dec_ss_c) < 1e-3):
            ss_correct += 1

    ss_recovery = ss_correct / N if N > 0 else 1.0

    # -------------------------------------------------------------------
    # Metric 6: Pairwise Distance Matrix MAE
    # -------------------------------------------------------------------
    # Original pairwise distances from original CA coords
    diff_orig = ca_orig[:, np.newaxis, :] - ca_orig[np.newaxis, :, :]
    dist_orig = np.sqrt(np.sum(diff_orig ** 2, axis=2))
    dist_decoded = decoded.pairwise_distances.astype(np.float64)
    distance_mae = float(np.mean(np.abs(dist_orig - dist_decoded)))

    # -------------------------------------------------------------------
    # Metric 7: Frame Rotation Matrix Frobenius Error
    # -------------------------------------------------------------------
    frame_errors = []
    for i in range(N):
        res = original_features.residues[i]
        if res.frame_R is not None:
            R_orig = res.frame_R
            decoded_frame = decoded.backbone_frames[i]
            if decoded_frame is not None:
                R_decoded = decoded_frame[0]
                frob = float(np.linalg.norm(R_orig - R_decoded, 'fro'))
                frame_errors.append(frob)
            else:
                frame_errors.append(3.0)  # worst case ~sqrt(18)
        # If original frame is None, no error to measure

    frame_rotation_error = float(np.mean(frame_errors)) if frame_errors else 0.0

    # -------------------------------------------------------------------
    # Metric 8: Global Feature Recovery MSE
    # -------------------------------------------------------------------
    global_orig = original_graph.global_features.astype(np.float64)
    global_decoded = decoded.global_features.astype(np.float64)
    global_feature_mse = float(np.mean((global_orig - global_decoded) ** 2))

    # -------------------------------------------------------------------
    # Overall pass/fail
    # -------------------------------------------------------------------
    all_passed = (
        ca_rmse < TOL_CA_RMSE and
        sequence_recovery == TOL_SEQ_RECOVERY and
        all(v == TOL_EDGE_RECOVERY for v in edge_recovery_by_type.values()) and
        all(v < TOL_TORSION_MAE for v in torsion_mae.values()) and
        ss_recovery == TOL_SS_RECOVERY and
        distance_mae < TOL_DIST_MAE and
        frame_rotation_error < TOL_FRAME_ERROR and
        global_feature_mse < TOL_GLOBAL_MSE
    )

    # Build summary string
    status = "ALL PASSED" if all_passed else "SOME FAILED"
    summary = (
        f"Validation Report for {encoded.pdb_id}\n"
        f"  CA RMSE:           {ca_rmse:.6f} A  ({'PASS' if ca_rmse < TOL_CA_RMSE else 'FAIL'})\n"
        f"  Sequence Recovery: {sequence_recovery:.4f}  ({'PASS' if sequence_recovery == TOL_SEQ_RECOVERY else 'FAIL'})\n"
        f"  Edge Recovery:     {edge_recovery_by_type}  ({'PASS' if all(v == 1.0 for v in edge_recovery_by_type.values()) else 'FAIL'})\n"
        f"  Torsion MAE:       phi={torsion_mae['phi']:.4f} psi={torsion_mae['psi']:.4f} omega={torsion_mae['omega']:.4f}  ({'PASS' if all(v < TOL_TORSION_MAE for v in torsion_mae.values()) else 'FAIL'})\n"
        f"  SS Recovery:       {ss_recovery:.4f}  ({'PASS' if ss_recovery == TOL_SS_RECOVERY else 'FAIL'})\n"
        f"  Distance MAE:      {distance_mae:.6f} A  ({'PASS' if distance_mae < TOL_DIST_MAE else 'FAIL'})\n"
        f"  Frame Rot Error:   {frame_rotation_error:.6f}  ({'PASS' if frame_rotation_error < TOL_FRAME_ERROR else 'FAIL'})\n"
        f"  Global Feature MSE:{global_feature_mse:.2e}  ({'PASS' if global_feature_mse < TOL_GLOBAL_MSE else 'FAIL'})\n"
        f"  Overall:           {status}"
    )

    return ValidationReport(
        pdb_id=encoded.pdb_id,
        ca_rmse=ca_rmse,
        sequence_recovery=sequence_recovery,
        edge_recovery_by_type=edge_recovery_by_type,
        torsion_mae=torsion_mae,
        ss_recovery=ss_recovery,
        distance_mae=distance_mae,
        frame_rotation_error=frame_rotation_error,
        global_feature_mse=global_feature_mse,
        all_passed=all_passed,
        summary=summary,
    )


def print_validation_report(report: ValidationReport) -> None:
    """Print a formatted validation report table."""
    print()
    print("+" + "-" * 68 + "+")
    print("|{:^68s}|".format(f"Validation Report - {report.pdb_id}"))
    print("+" + "-" * 68 + "+")
    print("| {:<30s} | {:<15s} | {:<8s} | {:<5s} |".format(
        "Metric", "Value", "Tol", "Status"
    ))
    print("+" + "-" * 68 + "+")

    def _row(name, val, tol, passed):
        status = "PASS" if passed else "FAIL"
        print("| {:<30s} | {:<15s} | {:<8s} | {:<5s} |".format(
            name, val, tol, status
        ))

    _row("CA RMSE (A)", f"{report.ca_rmse:.6f}",
         f"<{TOL_CA_RMSE}", report.ca_rmse < TOL_CA_RMSE)

    _row("Sequence Recovery", f"{report.sequence_recovery:.4f}",
         "=1.0", report.sequence_recovery == 1.0)

    for t in range(4):
        name = ['Sequential', 'Spatial', 'H-bond', 'Hydrophobic'][t]
        val = report.edge_recovery_by_type.get(t, 1.0)
        _row(f"Edge Recovery ({name})", f"{val:.4f}",
             "=1.0", val == 1.0)

    for angle in ['phi', 'psi', 'omega']:
        val = report.torsion_mae.get(angle, 0.0)
        _row(f"Torsion MAE ({angle})", f"{val:.4f} deg",
             f"<{TOL_TORSION_MAE}", val < TOL_TORSION_MAE)

    _row("SS Recovery", f"{report.ss_recovery:.4f}",
         "=1.0", report.ss_recovery == 1.0)

    _row("Distance MAE (A)", f"{report.distance_mae:.6f}",
         f"<{TOL_DIST_MAE}", report.distance_mae < TOL_DIST_MAE)

    _row("Frame Rotation Error", f"{report.frame_rotation_error:.6f}",
         f"<{TOL_FRAME_ERROR}", report.frame_rotation_error < TOL_FRAME_ERROR)

    _row("Global Feature MSE", f"{report.global_feature_mse:.2e}",
         f"<{TOL_GLOBAL_MSE}", report.global_feature_mse < TOL_GLOBAL_MSE)

    print("+" + "-" * 68 + "+")

    overall = "ALL PASSED" if report.all_passed else "SOME FAILED"
    marker = "OK" if report.all_passed else "!!"
    print("| {:<66s} |".format(f"  Overall: {overall}  {marker}"))
    print("+" + "-" * 68 + "+")
    print()
