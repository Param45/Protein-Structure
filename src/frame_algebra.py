"""Backbone local coordinate frame computation and SO(3) operations."""

from typing import Dict, List, Optional, Tuple
import logging
import numpy as np

logger = logging.getLogger(__name__)


def compute_backbone_frame(
    N: np.ndarray, CA: np.ndarray, C: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute local coordinate frame from N, CA, C coordinates."""
    # b1 = normalize(CA - N)
    b1 = CA - N
    b1_norm = np.linalg.norm(b1)

    if b1_norm < 1e-8:
        logger.warning("Degenerate frame: CA and N are coincident. Returning identity frame.")
        return np.eye(3, dtype=np.float64), CA.copy()

    b1 = b1 / b1_norm

    # b2_raw = C - N
    b2_raw = C - N

    # Gram-Schmidt: remove component along b1
    b2 = b2_raw - np.dot(b2_raw, b1) * b1
    b2_norm = np.linalg.norm(b2)

    if b2_norm < 1e-8:
        # N, CA, C are collinear — degenerate case
        logger.warning(
            "Degenerate frame: N, CA, C are collinear (angle < 1e-6). "
            "Returning identity frame."
        )
        return np.eye(3, dtype=np.float64), CA.copy()

    b2 = b2 / b2_norm

    # b3 = cross(b1, b2) — right-handed system
    b3 = np.cross(b1, b2)

    # R = [b1 | b2 | b3] (columns)
    R = np.column_stack([b1, b2, b3])

    return R, CA.copy()


def rotation_to_6d(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to 6D continuous representation."""
    # First two columns, each of shape (3,), concatenated
    return np.concatenate([R[:, 0], R[:, 1]])


def rotation_from_6d(r6d: np.ndarray) -> np.ndarray:
    """Reconstruct 3x3 rotation matrix from 6D representation."""
    a = r6d[:3].copy()
    b = r6d[3:6].copy()

    # Normalize a
    a_norm = np.linalg.norm(a)
    if a_norm < 1e-8:
        return np.eye(3, dtype=np.float64)
    a = a / a_norm

    # Gram-Schmidt: b' = b - (a·b)a, then normalize
    b = b - np.dot(a, b) * a
    b_norm = np.linalg.norm(b)
    if b_norm < 1e-8:
        return np.eye(3, dtype=np.float64)
    b = b / b_norm

    # c = cross(a, b)
    c = np.cross(a, b)

    return np.column_stack([a, b, c])


def relative_frame_transform(
    Ri: np.ndarray, ti: np.ndarray,
    Rj: np.ndarray, tj: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute SE(3)-invariant relative transform between two frames."""
    R_ij = Ri.T @ Rj
    t_ij = Ri.T @ (tj - ti)
    return R_ij, t_ij



def compute_all_frames(raw_protein) -> Dict[str, List[Optional[Tuple[np.ndarray, np.ndarray]]]]:
    """Compute backbone frames for all residues in the protein."""
    frames = {}

    for chain_id, residues in raw_protein.chains.items():
        chain_frames = []

        for residue in residues:
            # Check for all three backbone atoms
            has_N = 'N' in residue.atoms
            has_CA = 'CA' in residue.atoms
            has_C = 'C' in residue.atoms

            if has_N and has_CA and has_C:
                N_coords = residue.atoms['N'].coords
                CA_coords = residue.atoms['CA'].coords
                C_coords = residue.atoms['C'].coords

                R, t = compute_backbone_frame(N_coords, CA_coords, C_coords)
                chain_frames.append((R, t))
            else:
                missing = []
                if not has_N:
                    missing.append('N')
                if not has_CA:
                    missing.append('CA')
                if not has_C:
                    missing.append('C')
                logger.warning(
                    f"Chain {chain_id}, residue {residue.resname} {residue.resseq}: "
                    f"missing backbone atoms {missing}. Frame set to None."
                )
                chain_frames.append(None)

        frames[chain_id] = chain_frames

    return frames
