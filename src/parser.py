"""PDB file parser using BioPython."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import os
import logging
import numpy as np
from Bio.PDB import PDBParser as BioPDBParser

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class AtomRaw:
    """Raw atom record from PDB file."""
    name: str          # atom name e.g. 'CA', 'N', 'C', 'O', 'CB'
    element: str       # element symbol
    coords: np.ndarray # shape (3,), float64
    occupancy: float
    bfactor: float


@dataclass
class ResidueRaw:
    """Raw residue record from PDB file."""
    resname: str                   # 3-letter code
    resseq: int                    # residue sequence number
    icode: str                     # insertion code, '' if none
    atoms: Dict[str, AtomRaw] = field(default_factory=dict)  # atom_name → AtomRaw


@dataclass
class ProteinRawData:
    """Complete raw protein data parsed from a PDB file."""
    pdb_id: str
    chains: Dict[str, List[ResidueRaw]] = field(default_factory=dict)  # chain_id → residues


# ---------------------------------------------------------------------------
# Parsing functions
# ---------------------------------------------------------------------------

def parse_pdb(pdb_path: str) -> ProteinRawData:
    """Parse a PDB file and return a ProteinRawData object."""
    # Derive PDB ID from filename
    basename = os.path.basename(pdb_path)
    pdb_id = os.path.splitext(basename)[0].upper()

    parser = BioPDBParser(QUIET=True)
    structure = parser.get_structure(pdb_id, pdb_path)

    # Take only the first model (NMR structures may have multiple)
    model = structure[0]

    protein = ProteinRawData(pdb_id=pdb_id, chains={})

    for chain in model:
        chain_id = chain.get_id()
        residues = []

        for residue in chain:
            # Skip HETATM residues: standard amino acids have hetflag ' '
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
                # Handle disordered atoms: keep only altloc ' ' or 'A'
                altloc = atom.get_altloc()
                if altloc not in (' ', '', 'A'):
                    continue

                atom_name = atom.get_name().strip()

                # Skip if we already have this atom (keep first encountered)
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

            # Only add residues that have at least one atom
            if res_raw.atoms:
                residues.append(res_raw)

        if residues:
            protein.chains[chain_id] = residues

    logger.info(
        f"Parsed {pdb_path}: {len(protein.chains)} chain(s), "
        f"{sum(len(r) for r in protein.chains.values())} residues total"
    )

    return protein

