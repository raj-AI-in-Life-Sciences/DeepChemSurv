import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors


class MoleculeFeaturizer:
    """Extracts physicochemical ADMET descriptors from SMILES strings via RDKit."""

    def __init__(self, radius=2, n_bits=1024):
        self.radius = radius
        self.n_bits = n_bits

    def fit_transform(self, smiles_list):
        features = []
        valid_indices = []

        for idx, smiles in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue

            desc_vector = [
                Descriptors.MolLogP(mol),
                Descriptors.MolWt(mol),
                Descriptors.NumHAcceptors(mol),
                Descriptors.NumHDonors(mol),
                Descriptors.TPSA(mol),
            ]
            features.append(desc_vector)
            valid_indices.append(idx)

        cols = ['LogP', 'MW', 'HAcceptors', 'HDonors', 'TPSA']
        return pd.DataFrame(features, columns=cols), valid_indices
