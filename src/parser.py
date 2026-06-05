from dataclasses import dataclass, field
from typing import Dict, List, Optional
import os
import logging
import numpy as np
from Bio.PDB import PDBParser as BioPDBParser

logger = logging.getLogger(__name__)


@dataclass
class AtomRaw:
    name: str          
    element: str       
    coords: np.ndarray 
    occupancy: float
    bfactor: float


@dataclass
class ResidueRaw:
    resname: str              
    resseq: int               
    icode: str                
    atoms: Dict[str, AtomRaw] = field(default_factory=dict)


@dataclass
class ProteinRawData:
    pdb_id: str
    chains: Dict[str, List[ResidueRaw]] = field(default_factory=dict)  # chain_id → residues



def parse_pdb(pdb_path: str) -> ProteinRawData:
    basename = os.path.basename(pdb_path)
    pdb_id = os.path.splitext(basename)[0].upper()

    parser = BioPDBParser(QUIET=True)
    structure = parser.get_structure(pdb_id, pdb_path)

    model = structure[0]

    protein = ProteinRawData(pdb_id=pdb_id, chains={})

    for chain in model:
        chain_id = chain.get_id()
        residues = []

        for residue in chain:
            hetflag = residue.get_id()[0]
            if hetflag != ' ':
                continue

            resname = residue.get_resname().strip()
            resseq = residue.get_id()[1]
            icode = residue.get_id()[2].strip()

            res_raw = ResidueRaw(
                resname=resname,
                resseq=resseq,
                icode=icode,
                atoms={}
            )

            for atom in residue:
                altloc = atom.get_altloc()
                if altloc not in (' ', '', 'A'):
                    continue

                atom_name = atom.get_name().strip()

                if atom_name in res_raw.atoms:
                    continue

                coords = np.array(atom.get_vector().get_array(), dtype=np.float64)

                atom_raw = AtomRaw(
                    name=atom_name,
                    element=atom.element.strip(),
                    coords=coords,
                    occupancy=atom.get_occupancy(),
                    bfactor=atom.get_bfactor()
                )
                res_raw.atoms[atom_name] = atom_raw

            if res_raw.atoms:
                residues.append(res_raw)

        if residues:
            protein.chains[chain_id] = residues

    logger.info(
        f"Parsed {pdb_path}: {len(protein.chains)} chain(s), "
        f"{sum(len(r) for r in protein.chains.values())} residues total"
    )

    return protein

