from typing import Dict, List, Optional, Tuple
import logging
import numpy as np

logger = logging.getLogger(__name__)


def compute_backbone_frame(
    N: np.ndarray, CA: np.ndarray, C: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    # b1 = normalize(CA - N)
    b1 = CA - N
    b1_norm = np.linalg.norm(b1)

    if b1_norm < 1e-8:
        logger.warning("Degenerate frame: CA and N are coincident. Returning identity frame.")
        return np.eye(3, dtype=np.float64), CA.copy()

    b1 = b1 / b1_norm
    b2_raw = C - N

    b2 = b2_raw - np.dot(b2_raw, b1) * b1
    b2_norm = np.linalg.norm(b2)

    if b2_norm < 1e-8:
        logger.warning(
            "Degenerate frame: N, CA, C are collinear (angle < 1e-6). "
            "Returning identity frame."
        )
        return np.eye(3, dtype=np.float64), CA.copy()

    b2 = b2 / b2_norm
    b3 = np.cross(b1, b2)

    R = np.column_stack([b1, b2, b3])

    return R, CA.copy()


def rotation_to_6d(R: np.ndarray) -> np.ndarray:
    return np.concatenate([R[:, 0], R[:, 1]])


def rotation_from_6d(r6d: np.ndarray) -> np.ndarray:
    a = r6d[:3].copy()
    b = r6d[3:6].copy()

    a_norm = np.linalg.norm(a)
    if a_norm < 1e-8:
        return np.eye(3, dtype=np.float64)
    a = a / a_norm

    b = b - np.dot(a, b) * a
    b_norm = np.linalg.norm(b)
    if b_norm < 1e-8:
        return np.eye(3, dtype=np.float64)
    b = b / b_norm

    c = np.cross(a, b)

    return np.column_stack([a, b, c])


def relative_frame_transform(
    Ri: np.ndarray, ti: np.ndarray,
    Rj: np.ndarray, tj: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    R_ij = Ri.T @ Rj
    t_ij = Ri.T @ (tj - ti)
    return R_ij, t_ij



def compute_all_frames(raw_protein) -> Dict[str, List[Optional[Tuple[np.ndarray, np.ndarray]]]]:
    frames = {}

    for chain_id, residues in raw_protein.chains.items():
        chain_frames = []

        for residue in residues:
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
