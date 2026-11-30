# rdkit_mcp_server.py
from functools import cache
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen, Lipinski, rdMolDescriptors
from mcp.server.mcpserver import MCPServer
mcp = MCPServer("rdkit")

@mcp.tool()
@cache
def is_valid_smiles(smiles: str):
    """Return True if RDKit can parse the string as a valid SMILES, otherwise False."""
    return Chem.MolFromSmiles(smiles) is not None

@mcp.tool()
@cache
def molecular_weight(smiles: str):
    """Return the molecular weight (g/mol) of the molecule."""
    return Descriptors.MolWt(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def logp(smiles: str):
    """Return the Crippen logP (lipophilicity/hydrophobicity) of the molecule."""
    return Crippen.MolLogP(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def tpsa(smiles: str):
    """Return the topological polar surface area (Å²) of the molecule."""
    return rdMolDescriptors.CalcTPSA(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def h_bond_donors(smiles: str):
    """Return the number of hydrogen bond donors in the molecule."""
    return Lipinski.NumHDonors(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def h_bond_acceptors(smiles: str):
    """Return the number of hydrogen bond acceptors in the molecule."""
    return Lipinski.NumHAcceptors(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def rotatable_bonds(smiles: str):
    """Return the number of rotatable bonds in the molecule."""
    return Lipinski.NumRotatableBonds(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def ring_count(smiles: str):
    """Return the total number of rings in the molecule."""
    return rdMolDescriptors.CalcNumRings(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def aromatic_ring_count(smiles: str):
    """Return the number of aromatic rings in the molecule."""
    return rdMolDescriptors.CalcNumAromaticRings(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def heavy_atom_count(smiles: str):
    """Return the number of heavy (non-hydrogen) atoms in the molecule."""
    return Lipinski.HeavyAtomCount(Chem.MolFromSmiles(smiles))

@mcp.tool()
@cache
def fraction_sp3(smiles: str):
    """Return the fraction of carbons that are sp3-hybridized (Fsp3)."""
    return rdMolDescriptors.CalcFractionCSP3(Chem.MolFromSmiles(smiles))

@cache
def lipinski_rule_of_five(smiles: str):
    """Return Lipinski Rule of 5 values, violation count, and whether the molecule passes (≤1 violation)."""
    mw, lp = molecular_weight(smiles), logp(smiles)
    hbd, hba = h_bond_donors(smiles), h_bond_acceptors(smiles)
    violations = sum([mw > 500, lp > 5, hbd > 5, hba > 10])
    return {"molecular_weight": mw, "logp": lp, "h_bond_donors": hbd,
            "h_bond_acceptors": hba, "violations": violations, "passes": violations <= 1}

if __name__ == "__main__":
    mcp.run()