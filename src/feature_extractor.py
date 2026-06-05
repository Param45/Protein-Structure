"""Multi-level feature extraction from protein structures."""

import sys
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import logging
import math
import numpy as np

# Add project root to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.frame_algebra import compute_all_frames
from src.parser import ProteinRawData, ResidueRaw
from configs.biochem_tables import (
    AA_VOCAB, HYDROPHOBICITY, CHARGE, AROMATIC, POLARITY, MOL_WEIGHT,
    SS_ONEHOT, DSSP_TO_SS3,
    RAMA_HELIX_PHI, RAMA_HELIX_PSI,
    RAMA_SHEET_PHI, RAMA_SHEET_PSI_1, RAMA_SHEET_PSI_2
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class ResidueFeatures:
    """Feature vector for a single residue."""
    res_idx: int                          # global sequential index (0-based, across all chains)
    chain_id: str
    resname: str
    resseq: int
    vocab_idx: int                        # AA_VOCAB lookup, 20 for UNK
    ca_coords: np.ndarray                 # (3,) CA position
    centroid_coords: np.ndarray           # (3,) mean of all heavy atom positions
    hydrophobicity: float
    charge: float
    aromatic: int
    polarity: int
    mol_weight: float
    phi: float                            # in degrees, NaN if terminal residue
    psi: float                            # in degrees, NaN if terminal residue
    omega: float                          # in degrees, NaN if terminal residue
    ss_label: str                         # 'H', 'E', or 'C'
    ss_onehot: np.ndarray                 # (3,) one-hot
    local_density: float                  # number of residues with CA within 10 Å, normalized by protein length
    frame_R: Optional[np.ndarray]         # (3,3) rotation matrix, None if backbone atoms missing
    frame_t: Optional[np.ndarray]         # (3,) translation = CA coords
    atom_coords: Dict[str, np.ndarray] = field(default_factory=dict)   # atom_name → coords for decoder


@dataclass
class ProteinFeatures:
    """Complete feature set for a protein."""
    pdb_id: str
    residues: List[ResidueFeatures]       # all residues across all chains, in order
    n_residues: int
    n_chains: int
    chain_ids: List[str]
    chain_boundaries: Dict[str, Tuple[int, int]]  # chain_id → (start_idx, end_idx) in residues list
    centroid: np.ndarray                  # (3,) protein geometric center (mean of CA coords)
    radius_of_gyration: float
    residue_composition: Dict[str, float] # fraction of each amino acid type (20 entries)
    ss_distribution: Dict[str, float]     # fraction H, E, C
    ca_coords_matrix: np.ndarray          # (N, 3) all CA coords stacked


# ---------------------------------------------------------------------------
# Torsion angle computation
# ---------------------------------------------------------------------------

def compute_torsion_angle(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> float:
    """Compute the dihedral angle defined by 4 points in degrees."""
    b1 = p2 - p1
    b2 = p3 - p2
    b3 = p4 - p3

    # Check for degenerate cases (consecutive points identical)
    if np.linalg.norm(b1) < 1e-8 or np.linalg.norm(b2) < 1e-8 or np.linalg.norm(b3) < 1e-8:
        return float('nan')

    # Normal vectors to planes
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)

    # Normalize b2 for m1 computation
    b2_normalized = b2 / np.linalg.norm(b2)

    m1 = np.cross(n1, b2_normalized)

    # Compute angle; negate to match IUPAC / PDB sign convention
    x = np.dot(n1, n2)
    y = np.dot(m1, n2)

    angle_rad = math.atan2(y, x)
    return -math.degrees(angle_rad)


def compute_backbone_torsions(residues: List[ResidueRaw]) -> List[Dict]:
    """Compute backbone torsion angles (phi, psi, omega) for residues."""
    n = len(residues)
    torsions = []

    def _get_atom_coords(res: ResidueRaw, atom_name: str) -> Optional[np.ndarray]:
        """Get atom coordinates or None if not present."""
        if atom_name in res.atoms:
            return res.atoms[atom_name].coords
        return None

    for i in range(n):
        phi = float('nan')
        psi = float('nan')
        omega = float('nan')

        # Current residue atoms
        N_i = _get_atom_coords(residues[i], 'N')
        CA_i = _get_atom_coords(residues[i], 'CA')
        C_i = _get_atom_coords(residues[i], 'C')

        # phi[i] = dihedral(C_{i-1}, N_i, CA_i, C_i)
        if i > 0:
            C_prev = _get_atom_coords(residues[i - 1], 'C')
            if all(x is not None for x in [C_prev, N_i, CA_i, C_i]):
                phi = compute_torsion_angle(C_prev, N_i, CA_i, C_i)

        # psi[i] = dihedral(N_i, CA_i, C_i, N_{i+1})
        if i < n - 1:
            N_next = _get_atom_coords(residues[i + 1], 'N')
            if all(x is not None for x in [N_i, CA_i, C_i, N_next]):
                psi = compute_torsion_angle(N_i, CA_i, C_i, N_next)

        # omega[i] = dihedral(CA_{i-1}, C_{i-1}, N_i, CA_i)
        if i > 0:
            CA_prev = _get_atom_coords(residues[i - 1], 'CA')
            C_prev = _get_atom_coords(residues[i - 1], 'C')
            if all(x is not None for x in [CA_prev, C_prev, N_i, CA_i]):
                omega = compute_torsion_angle(CA_prev, C_prev, N_i, CA_i)

        torsions.append({'phi': phi, 'psi': psi, 'omega': omega})

    return torsions


# ---------------------------------------------------------------------------
# Secondary structure assignment
# ---------------------------------------------------------------------------

def assign_secondary_structure_heuristic(phi: float, psi: float, resname: str = '') -> str:
    """Assign secondary structure using Ramachandran angle bins heuristic."""
    # GLY and PRO are always coil in the heuristic
    if resname in ('GLY', 'PRO'):
        return 'C'

    # If either angle is NaN, classify as coil
    if math.isnan(phi) or math.isnan(psi):
        return 'C'

    # Check alpha helix region
    if (RAMA_HELIX_PHI[0] <= phi <= RAMA_HELIX_PHI[1] and
            RAMA_HELIX_PSI[0] <= psi <= RAMA_HELIX_PSI[1]):
        return 'H'

    # Check beta sheet region (two ranges for psi)
    if RAMA_SHEET_PHI[0] <= phi <= RAMA_SHEET_PHI[1]:
        if (RAMA_SHEET_PSI_1[0] <= psi <= RAMA_SHEET_PSI_1[1] or
                RAMA_SHEET_PSI_2[0] <= psi <= RAMA_SHEET_PSI_2[1]):
            return 'E'

    return 'C'


def try_dssp_assignment(structure, chain_id: str, resseq_list: list, residues_raw: list, ca_coords: list, pdb_path: Optional[str] = None) -> Optional[Dict[int, str]]:
    """Try assigning secondary structure using DSSP or pydssp."""
    # --- Attempt 1: BioPython DSSP ---
    try:
        from Bio.PDB.DSSP import DSSP
        actual_pdb_path = pdb_path or getattr(structure, 'pdb_path', None)
        if actual_pdb_path is None:
            raise ValueError("pdb_path is required for BioPython DSSP")
        dssp = DSSP(structure[0], actual_pdb_path)
        result = {}
        for key in dssp.keys():
            if key[0] == chain_id:
                resseq = key[1][1]
                ss_raw = dssp[key][2]
                result[resseq] = DSSP_TO_SS3.get(ss_raw, 'C')
        if result:
            return result
    except Exception:
        pass

    # --- Attempt 2: pydssp ---
    try:
        import pydssp
        import numpy as np
        # pydssp.assign() takes an (N, 4, 3) array: [N, CA, C, O] coords per residue
        atom_order = ['N', 'CA', 'C', 'O']
        coords_list = []
        valid_indices = []
        for i, res in enumerate(residues_raw):
            if all(a in res.atoms for a in atom_order):
                coords_list.append([res.atoms[a].coords for a in atom_order])
                valid_indices.append(i)
        if len(coords_list) < 4:
            return None
        coords_arr = np.array(coords_list, dtype=np.float64)  # (M, 4, 3)
        ss_codes = pydssp.assign(coords_arr, out_type='onehot')  # (M, 3): H, E, C
        result = {}
        PYDSSP_IDX = {0: 'H', 1: 'E', 2: 'C'}
        for local_i, global_i in enumerate(valid_indices):
            ss_idx = int(np.argmax(ss_codes[local_i]))
            result[resseq_list[global_i]] = PYDSSP_IDX[ss_idx]
        return result
    except Exception:
        return None  # caller falls back to torsion heuristic


# ---------------------------------------------------------------------------
# Main feature extraction
# ---------------------------------------------------------------------------

def extract_features(
    raw: ProteinRawData, pdb_path: str, structure=None
) -> ProteinFeatures:
    """Extract multi-level features from parsed raw protein data."""
    # -------------------------------------------------------------------
    # 1. Compute backbone frames for all chains
    # -------------------------------------------------------------------
    all_frames = compute_all_frames(raw)

    # -------------------------------------------------------------------
    # 2. Flatten all residues across chains into ordered list
    # -------------------------------------------------------------------
    residue_features_list = []
    chain_ids = list(raw.chains.keys())
    chain_boundaries = {}
    global_idx = 0

    # Try DSSP once for the whole structure
    dssp_available = False
    dssp_results = {}  # chain_id → {resseq → ss3}

    if structure is not None:
        for chain_id in chain_ids:
            resseq_list = [r.resseq for r in raw.chains[chain_id]]
            residues_raw = raw.chains[chain_id]
            ca_coords = []
            for r in residues_raw:
                if 'CA' in r.atoms:
                    ca_coords.append(r.atoms['CA'].coords)
                else:
                    all_coords = [a.coords for a in r.atoms.values()]
                    ca_coords.append(np.mean(all_coords, axis=0))
            
            dssp_map = try_dssp_assignment(
                structure, chain_id, resseq_list, residues_raw, ca_coords, pdb_path=pdb_path
            )
            if dssp_map is not None:
                dssp_results[chain_id] = dssp_map
                dssp_available = True

    if dssp_available:
        logger.info("Using DSSP for secondary structure assignment.")
    else:
        logger.info("Using Ramachandran heuristic for secondary structure assignment.")

    # -------------------------------------------------------------------
    # 3. Process each chain
    # -------------------------------------------------------------------
    for chain_id in chain_ids:
        chain_residues = raw.chains[chain_id]
        chain_frames = all_frames.get(chain_id, [None] * len(chain_residues))
        chain_start = global_idx

        # Compute torsion angles for the chain
        torsions = compute_backbone_torsions(chain_residues)

        for i, res_raw in enumerate(chain_residues):
            resname = res_raw.resname
            resseq = res_raw.resseq

            # Vocabulary index
            vocab_idx = AA_VOCAB.get(resname, AA_VOCAB['UNK'])

            # CA coordinates
            if 'CA' in res_raw.atoms:
                ca_coords = res_raw.atoms['CA'].coords.copy()
            else:
                # Fallback: use mean of all atom coordinates
                all_coords = [a.coords for a in res_raw.atoms.values()]
                ca_coords = np.mean(all_coords, axis=0)
                logger.warning(
                    f"Chain {chain_id}, residue {resname} {resseq}: "
                    f"missing CA atom, using centroid of all atoms."
                )

            # Centroid coordinates (mean of all heavy atom positions)
            all_atom_coords = [a.coords for a in res_raw.atoms.values()]
            centroid_coords = np.mean(all_atom_coords, axis=0)

            # Physicochemical properties
            hydrophobicity = HYDROPHOBICITY.get(resname, HYDROPHOBICITY['UNK'])
            charge = CHARGE.get(resname, CHARGE['UNK'])
            aromatic = AROMATIC.get(resname, AROMATIC['UNK'])
            polarity = POLARITY.get(resname, POLARITY['UNK'])
            mol_weight = MOL_WEIGHT.get(resname, MOL_WEIGHT['UNK'])

            # Torsion angles
            phi = torsions[i]['phi']
            psi = torsions[i]['psi']
            omega = torsions[i]['omega']

            # Secondary structure
            if dssp_available and chain_id in dssp_results:
                ss_label = dssp_results[chain_id].get(resseq, 'C')
            else:
                ss_label = assign_secondary_structure_heuristic(phi, psi, resname)

            ss_onehot = np.array(SS_ONEHOT.get(ss_label, SS_ONEHOT['C']), dtype=np.float64)

            # Backbone frame
            frame = chain_frames[i] if i < len(chain_frames) else None
            frame_R = frame[0] if frame is not None else None
            frame_t = frame[1] if frame is not None else None

            # All atom coordinates (for decoder)
            atom_coords = {
                name: atom.coords.copy()
                for name, atom in res_raw.atoms.items()
            }

            res_feat = ResidueFeatures(
                res_idx=global_idx,
                chain_id=chain_id,
                resname=resname,
                resseq=resseq,
                vocab_idx=vocab_idx,
                ca_coords=ca_coords,
                centroid_coords=centroid_coords,
                hydrophobicity=hydrophobicity,
                charge=charge,
                aromatic=aromatic,
                polarity=polarity,
                mol_weight=mol_weight,
                phi=phi,
                psi=psi,
                omega=omega,
                ss_label=ss_label,
                ss_onehot=ss_onehot,
                local_density=0.0,  # computed below after all residues are collected
                frame_R=frame_R,
                frame_t=frame_t,
                atom_coords=atom_coords,
            )
            residue_features_list.append(res_feat)
            global_idx += 1

        chain_boundaries[chain_id] = (chain_start, global_idx)

    n_residues = len(residue_features_list)
    n_chains = len(chain_ids)

    # -------------------------------------------------------------------
    # 4. Build CA coordinate matrix
    # -------------------------------------------------------------------
    ca_coords_matrix = np.array(
        [r.ca_coords for r in residue_features_list], dtype=np.float64
    )  # (N, 3)

    # -------------------------------------------------------------------
    # 5. Compute local density for each residue
    # -------------------------------------------------------------------
    # Brute force: for each residue, count how many other residues
    # have CA within 10 Å, normalized by protein length
    DENSITY_CUTOFF = 10.0  # Angstroms
    for i in range(n_residues):
        diffs = ca_coords_matrix - ca_coords_matrix[i]  # (N, 3)
        dists = np.linalg.norm(diffs, axis=1)            # (N,)
        # Count neighbors within cutoff (excluding self)
        n_neighbors = np.sum(dists < DENSITY_CUTOFF) - 1  # -1 to exclude self
        residue_features_list[i].local_density = float(n_neighbors) / float(n_residues)

    # -------------------------------------------------------------------
    # 6. Compute global descriptors
    # -------------------------------------------------------------------
    # Centroid (mean of CA coords)
    centroid = np.mean(ca_coords_matrix, axis=0)  # (3,)

    # Radius of gyration: Rg = sqrt( sum_i ||ca_i - centroid||^2 / N )
    diffs_from_centroid = ca_coords_matrix - centroid
    sq_dists = np.sum(diffs_from_centroid ** 2, axis=1)
    radius_of_gyration = float(np.sqrt(np.mean(sq_dists)))

    # Residue composition: fraction of each amino acid type
    residue_composition = {}
    for aa_name, aa_idx in AA_VOCAB.items():
        if aa_name == 'UNK':
            continue
        count = sum(1 for r in residue_features_list if r.resname == aa_name)
        residue_composition[aa_name] = count / n_residues if n_residues > 0 else 0.0

    # Secondary structure distribution
    ss_counts = {'H': 0, 'E': 0, 'C': 0}
    for r in residue_features_list:
        ss_counts[r.ss_label] = ss_counts.get(r.ss_label, 0) + 1
    ss_distribution = {
        k: v / n_residues if n_residues > 0 else 0.0
        for k, v in ss_counts.items()
    }

    # -------------------------------------------------------------------
    # 7. Assemble ProteinFeatures
    # -------------------------------------------------------------------
    protein_features = ProteinFeatures(
        pdb_id=raw.pdb_id,
        residues=residue_features_list,
        n_residues=n_residues,
        n_chains=n_chains,
        chain_ids=chain_ids,
        chain_boundaries=chain_boundaries,
        centroid=centroid,
        radius_of_gyration=radius_of_gyration,
        residue_composition=residue_composition,
        ss_distribution=ss_distribution,
        ca_coords_matrix=ca_coords_matrix,
    )

    logger.info(
        f"Extracted features for {raw.pdb_id}: "
        f"{n_residues} residues, {n_chains} chain(s), "
        f"Rg = {radius_of_gyration:.2f} Å, "
        f"SS distribution: H={ss_distribution['H']:.1%} "
        f"E={ss_distribution['E']:.1%} C={ss_distribution['C']:.1%}"
    )

    return protein_features
