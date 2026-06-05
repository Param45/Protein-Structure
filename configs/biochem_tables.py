"""Biochemical lookup tables for amino acids."""


# Standard amino acid 1-letter to 3-letter mapping
AA_1TO3 = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL',
    'X': 'UNK'
}

AA_3TO1 = {v: k for k, v in AA_1TO3.items()}

# Integer vocabulary index (0-indexed, UNK = 20)
AA_VOCAB = {
    'ALA': 0, 'ARG': 1, 'ASN': 2, 'ASP': 3, 'CYS': 4,
    'GLN': 5, 'GLU': 6, 'GLY': 7, 'HIS': 8, 'ILE': 9,
    'LEU': 10, 'LYS': 11, 'MET': 12, 'PHE': 13, 'PRO': 14,
    'SER': 15, 'THR': 16, 'TRP': 17, 'TYR': 18, 'VAL': 19,
    'UNK': 20
}
VOCAB_SIZE = 21

# Kyte-Doolittle hydrophobicity scale (normalized to [-1, 1])
# Raw range is [-4.5, 4.5], we divide by 4.5
HYDROPHOBICITY = {
    'ALA':  0.400, 'ARG': -1.000, 'ASN': -0.778, 'ASP': -0.778, 'CYS':  0.556,
    'GLN': -0.778, 'GLU': -0.778, 'GLY': -0.089, 'HIS': -0.711, 'ILE':  1.000,
    'LEU':  0.844, 'LYS': -0.844, 'MET':  0.422, 'PHE':  0.622, 'PRO': -0.356,
    'SER': -0.178, 'THR': -0.156, 'TRP': -0.200, 'TYR': -0.333, 'VAL':  0.933,
    'UNK':  0.000
}

# Formal charge at physiological pH (pH 7.4)
# +1: ARG, LYS, HIS (partial)
# -1: ASP, GLU
# 0: all others
CHARGE = {
    'ALA':  0, 'ARG':  1, 'ASN':  0, 'ASP': -1, 'CYS':  0,
    'GLN':  0, 'GLU': -1, 'GLY':  0, 'HIS':  0, 'ILE':  0,
    'LEU':  0, 'LYS':  1, 'MET':  0, 'PHE':  0, 'PRO':  0,
    'SER':  0, 'THR':  0, 'TRP':  0, 'TYR':  0, 'VAL':  0,
    'UNK':  0
}

# Aromaticity: 1 if aromatic ring present, 0 otherwise
AROMATIC = {
    'ALA': 0, 'ARG': 0, 'ASN': 0, 'ASP': 0, 'CYS': 0,
    'GLN': 0, 'GLU': 0, 'GLY': 0, 'HIS': 1, 'ILE': 0,
    'LEU': 0, 'LYS': 0, 'MET': 0, 'PHE': 1, 'PRO': 0,
    'SER': 0, 'THR': 0, 'TRP': 1, 'TYR': 1, 'VAL': 0,
    'UNK': 0
}

# Polarity: 1 if polar, 0 if nonpolar
POLARITY = {
    'ALA': 0, 'ARG': 1, 'ASN': 1, 'ASP': 1, 'CYS': 1,
    'GLN': 1, 'GLU': 1, 'GLY': 0, 'HIS': 1, 'ILE': 0,
    'LEU': 0, 'LYS': 1, 'MET': 0, 'PHE': 0, 'PRO': 0,
    'SER': 1, 'THR': 1, 'TRP': 0, 'TYR': 1, 'VAL': 0,
    'UNK': 0
}

# Residue molecular weight (Daltons, approximate)
MOL_WEIGHT = {
    'ALA':  89.1, 'ARG': 174.2, 'ASN': 132.1, 'ASP': 133.1, 'CYS': 121.2,
    'GLN': 146.2, 'GLU': 147.1, 'GLY':  75.1, 'HIS': 155.2, 'ILE': 131.2,
    'LEU': 131.2, 'LYS': 146.2, 'MET': 149.2, 'PHE': 165.2, 'PRO': 115.1,
    'SER': 105.1, 'THR': 119.1, 'TRP': 204.2, 'TYR': 181.2, 'VAL': 117.1,
    'UNK': 128.0
}

# Hydrophobic residues (used for hydrophobic contact edge construction)
HYDROPHOBIC_RESIDUES = {'ALA', 'VAL', 'ILE', 'LEU', 'MET', 'PHE', 'TRP', 'PRO', 'TYR'}

# Secondary structure one-hot encoding
SS_ONEHOT = {
    'H': [1, 0, 0],   # Alpha helix
    'E': [0, 1, 0],   # Beta strand
    'C': [0, 0, 1],   # Coil / loop
    '-': [0, 0, 1],   # DSSP default for coil
}
SS_LABELS = ['H', 'E', 'C']

# DSSP codes mapped to simplified 3-class scheme
DSSP_TO_SS3 = {
    'H': 'H', 'G': 'H', 'I': 'H',  # all helix types → H
    'E': 'E', 'B': 'E',              # all strand types → E
    'T': 'C', 'S': 'C', 'C': 'C', '-': 'C', ' ': 'C'  # all others → C
}

# Torsion angle bins for Ramachandran-based SS heuristic (fallback if no DSSP)
# Alpha helix region: phi in [-80,-40], psi in [-60,-20]
# Beta sheet region: phi in [-160,-60], psi in [100,180] or [-180,-150]
RAMA_HELIX_PHI = (-80, -40)
RAMA_HELIX_PSI = (-60, -20)
RAMA_SHEET_PHI = (-160, -60)
RAMA_SHEET_PSI_1 = (100, 180)
RAMA_SHEET_PSI_2 = (-180, -150)
