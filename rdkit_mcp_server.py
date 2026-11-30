# rdkit_mcp_server.py
from functools import cache
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors
from mcp.server.mcpserver import MCPServer
mcp = MCPServer("rdkit")

@mcp.tool()
def molecular_weight(smiles: str) -> float:
    """Molecular weight of a SMILES string."""
    ...

if __name__ == "__main__":
    mcp.run()

@mcp.tool()
@cache
def is_valid_smiles(smiles):
    """Return True if RDKit can parse the string as a valid SMILES, otherwise False."""
    return Chem.MolFromSmiles(smiles) is not None

@mcp.tool()
@cache
def molecular_weight(smiles):
    """Return the molecular weight (g/mol) of the molecule."""
    return Descriptors.MolWt(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def logp(smiles):
    """Return the Crippen logP (lipophilicity/hydrophobicity) of the molecule."""
    return Crippen.MolLogP(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def tpsa(smiles):
    """Return the topological polar surface area (Å²) of the molecule."""
    return rdMolDescriptors.CalcTPSA(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def h_bond_donors(smiles):
    """Return the number of hydrogen bond donors in the molecule."""
    return Lipinski.NumHDonors(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def h_bond_acceptors(smiles):
    """Return the number of hydrogen bond acceptors in the molecule."""
    return Lipinski.NumHAcceptors(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def rotatable_bonds(smiles):
    """Return the number of rotatable bonds in the molecule."""
    return Lipinski.NumRotatableBonds(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def ring_count(smiles):
    """Return the total number of rings in the molecule."""
    return rdMolDescriptors.CalcNumRings(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def aromatic_ring_count(smiles):
    """Return the number of aromatic rings in the molecule."""
    return rdMolDescriptors.CalcNumAromaticRings(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def heavy_atom_count(smiles):
    """Return the number of heavy (non-hydrogen) atoms in the molecule."""
    return Lipinski.HeavyAtomCount(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def fraction_sp3(smiles):
    """Return the fraction of carbons that are sp3-hybridized (Fsp3)."""
    return rdMolDescriptors.CalcFractionCSP3(Chem.MolFromSmiles(smiles))