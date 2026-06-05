import sys
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import logging
import math
import numpy as np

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


@dataclass
class ResidueFeatures:
    res_idx: int                         
    chain_id: str
    resname: str
    resseq: int
    vocab_idx: int                        
    ca_coords: np.ndarray               
    centroid_coords: np.ndarray          
    hydrophobicity: float
    charge: float
    aromatic: int
    polarity: int
    mol_weight: float
    phi: float                       
    psi: float
    omega: float
    ss_label: str
    ss_onehot: np.ndarray
    local_density: float
    frame_R: Optional[np.ndarray]
    frame_t: Optional[np.ndarray]
    atom_coords: Dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class ProteinFeatures:
    pdb_id: str
    residues: List[ResidueFeatures]
    n_residues: int
    n_chains: int
    chain_ids: List[str]
    chain_boundaries: Dict[str, Tuple[int, int]]
    centroid: np.ndarray 
    radius_of_gyration: float
    residue_composition: Dict[str, float]
    ss_distribution: Dict[str, float]
    ca_coords_matrix: np.ndarray

def compute_torsion_angle(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, p4: np.ndarray
) -> float:
    b1 = p2 - p1
    b2 = p3 - p2
    b3 = p4 - p3

    if np.linalg.norm(b1) < 1e-8 or np.linalg.norm(b2) < 1e-8 or np.linalg.norm(b3) < 1e-8:
        return float('nan')

    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)

    b2_normalized = b2 / np.linalg.norm(b2)

    m1 = np.cross(n1, b2_normalized)

    x = np.dot(n1, n2)
    y = np.dot(m1, n2)

    angle_rad = math.atan2(y, x)
    return -math.degrees(angle_rad)


def compute_backbone_torsions(residues: List[ResidueRaw]) -> List[Dict]:
    n = len(residues)
    torsions = []

    def _get_atom_coords(res: ResidueRaw, atom_name: str) -> Optional[np.ndarray]:
        if atom_name in res.atoms:
            return res.atoms[atom_name].coords
        return None

    for i in range(n):
        phi = float('nan')
        psi = float('nan')
        omega = float('nan')

        N_i = _get_atom_coords(residues[i], 'N')
        CA_i = _get_atom_coords(residues[i], 'CA')
        C_i = _get_atom_coords(residues[i], 'C')

        if i > 0:
            C_prev = _get_atom_coords(residues[i - 1], 'C')
            if all(x is not None for x in [C_prev, N_i, CA_i, C_i]):
                phi = compute_torsion_angle(C_prev, N_i, CA_i, C_i)

        if i < n - 1:
            N_next = _get_atom_coords(residues[i + 1], 'N')
            if all(x is not None for x in [N_i, CA_i, C_i, N_next]):
                psi = compute_torsion_angle(N_i, CA_i, C_i, N_next)

        if i > 0:
            CA_prev = _get_atom_coords(residues[i - 1], 'CA')
            C_prev = _get_atom_coords(residues[i - 1], 'C')
            if all(x is not None for x in [CA_prev, C_prev, N_i, CA_i]):
                omega = compute_torsion_angle(CA_prev, C_prev, N_i, CA_i)

        torsions.append({'phi': phi, 'psi': psi, 'omega': omega})

    return torsions

# Secondary structure assignment
def assign_secondary_structure_heuristic(phi: float, psi: float, resname: str = '') -> str:
    if resname in ('GLY', 'PRO'):
        return 'C'

    if math.isnan(phi) or math.isnan(psi):
        return 'C'

    if (RAMA_HELIX_PHI[0] <= phi <= RAMA_HELIX_PHI[1] and
            RAMA_HELIX_PSI[0] <= psi <= RAMA_HELIX_PSI[1]):
        return 'H'

    if RAMA_SHEET_PHI[0] <= phi <= RAMA_SHEET_PHI[1]:
        if (RAMA_SHEET_PSI_1[0] <= psi <= RAMA_SHEET_PSI_1[1] or
                RAMA_SHEET_PSI_2[0] <= psi <= RAMA_SHEET_PSI_2[1]):
            return 'E'

    return 'C'


def try_dssp_assignment(structure, chain_id: str, resseq_list: list, residues_raw: list, ca_coords: list, pdb_path: Optional[str] = None) -> Optional[Dict[int, str]]:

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

    try:
        import pydssp
        import numpy as np
        atom_order = ['N', 'CA', 'C', 'O']
        coords_list = []
        valid_indices = []
        for i, res in enumerate(residues_raw):
            if all(a in res.atoms for a in atom_order):
                coords_list.append([res.atoms[a].coords for a in atom_order])
                valid_indices.append(i)
        if len(coords_list) < 4:
            return None
        coords_arr = np.array(coords_list, dtype=np.float64)
        ss_codes = pydssp.assign(coords_arr, out_type='onehot')
        result = {}
        PYDSSP_IDX = {0: 'H', 1: 'E', 2: 'C'}
        for local_i, global_i in enumerate(valid_indices):
            ss_idx = int(np.argmax(ss_codes[local_i]))
            result[resseq_list[global_i]] = PYDSSP_IDX[ss_idx]
        return result
    except Exception:
        return None 


def extract_features(
    raw: ProteinRawData, pdb_path: str, structure=None
) -> ProteinFeatures:
    # 1. Compute backbone frames for all chains
    all_frames = compute_all_frames(raw)

    # 2. Flatten all residues across chains into ordered list
    residue_features_list = []
    chain_ids = list(raw.chains.keys())
    chain_boundaries = {}
    global_idx = 0

    dssp_available = False
    dssp_results = {} 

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

    # 3. Process each chain
    for chain_id in chain_ids:
        chain_residues = raw.chains[chain_id]
        chain_frames = all_frames.get(chain_id, [None] * len(chain_residues))
        chain_start = global_idx

        torsions = compute_backbone_torsions(chain_residues)

        for i, res_raw in enumerate(chain_residues):
            resname = res_raw.resname
            resseq = res_raw.resseq

            vocab_idx = AA_VOCAB.get(resname, AA_VOCAB['UNK'])

            if 'CA' in res_raw.atoms:
                ca_coords = res_raw.atoms['CA'].coords.copy()
            else:
                all_coords = [a.coords for a in res_raw.atoms.values()]
                ca_coords = np.mean(all_coords, axis=0)
                logger.warning(
                    f"Chain {chain_id}, residue {resname} {resseq}: "
                    f"missing CA atom, using centroid of all atoms."
                )

            all_atom_coords = [a.coords for a in res_raw.atoms.values()]
            centroid_coords = np.mean(all_atom_coords, axis=0)

            hydrophobicity = HYDROPHOBICITY.get(resname, HYDROPHOBICITY['UNK'])
            charge = CHARGE.get(resname, CHARGE['UNK'])
            aromatic = AROMATIC.get(resname, AROMATIC['UNK'])
            polarity = POLARITY.get(resname, POLARITY['UNK'])
            mol_weight = MOL_WEIGHT.get(resname, MOL_WEIGHT['UNK'])

            phi = torsions[i]['phi']
            psi = torsions[i]['psi']
            omega = torsions[i]['omega']

            if dssp_available and chain_id in dssp_results:
                ss_label = dssp_results[chain_id].get(resseq, 'C')
            else:
                ss_label = assign_secondary_structure_heuristic(phi, psi, resname)

            ss_onehot = np.array(SS_ONEHOT.get(ss_label, SS_ONEHOT['C']), dtype=np.float64)

            frame = chain_frames[i] if i < len(chain_frames) else None
            frame_R = frame[0] if frame is not None else None
            frame_t = frame[1] if frame is not None else None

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
                local_density=0.0, 
                frame_R=frame_R,
                frame_t=frame_t,
                atom_coords=atom_coords,
            )
            residue_features_list.append(res_feat)
            global_idx += 1

        chain_boundaries[chain_id] = (chain_start, global_idx)

    n_residues = len(residue_features_list)
    n_chains = len(chain_ids)

    # 4. Build CA coordinate matrix
    ca_coords_matrix = np.array(
        [r.ca_coords for r in residue_features_list], dtype=np.float64
    )

    # 5. Compute local density for each residue
    DENSITY_CUTOFF = 10.0 
    for i in range(n_residues):
        diffs = ca_coords_matrix - ca_coords_matrix[i] 
        dists = np.linalg.norm(diffs, axis=1)          
        n_neighbors = np.sum(dists < DENSITY_CUTOFF) - 1  
        residue_features_list[i].local_density = float(n_neighbors) / float(n_residues)

    # 6. Compute global descriptors
    centroid = np.mean(ca_coords_matrix, axis=0) 

    diffs_from_centroid = ca_coords_matrix - centroid
    sq_dists = np.sum(diffs_from_centroid ** 2, axis=1)
    radius_of_gyration = float(np.sqrt(np.mean(sq_dists)))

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
