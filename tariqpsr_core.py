"""
tariqpsr_core — shared geometry for TariqPSR.

Stereochemistry detection, the pocket model, restrained MMFF94 refinement and
protein clash relief. Imported by tariqpsr.py; also usable on its own.

Fixes two documented AF3 failure modes while moving the prediction as little
as possible:

  1. Ligand chirality errors: stereocenters whose 3D handedness disagrees
     with the input SMILES/CCD definition. Each wrong center is inverted
     locally (the center atom is reflected through the plane of its three
     heavy-atom neighbours, which keeps all three bond lengths exact), then
     the ligand is relaxed with MMFF94 under position restraints inside the
     fixed protein pocket. Quaternary centers fall back to a constrained
     re-embedding anchored on all atoms away from the error.

  2. Steric clashes:
     - ligand–protein: restrained MMFF94 minimisation of the ligand with a
       soft-wall repulsion against protein heavy atoms (fixed protein);
     - protein–protein: targeted relaxation with OpenMM/Amber14 where only
       residues near a clash are mobile and everything else is frozen.

Usage (command line):
  python tariqpsr_core.py ligand  --pred pred_ligand.sdf --smiles "<SMILES>" --protein protein.pdb --out fixed.sdf
  python tariqpsr_core.py protein --pred model.pdb --out model_fixed.pdb
"""
from __future__ import annotations

import argparse
import copy
import math
from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdCIPLabeler, rdMolAlign
from rdkit.Chem import rdForceFieldHelpers as ffh
from scipy.optimize import minimize

RDLogger.DisableLog("rdApp.*")
PT = Chem.GetPeriodicTable()
METALS = {"LI", "NA", "K", "MG", "CA", "MN", "FE", "CO", "NI", "CU", "ZN", "CD", "HG", "SR", "BA", "CS", "RB"}

# ---------------------------------------------------------------------------
# Stereochemistry detection
# ---------------------------------------------------------------------------


def _cip_labels(mol: Chem.Mol) -> dict[int, str]:
    m = Chem.Mol(mol)
    try:
        rdCIPLabeler.AssignCIPLabels(m)
    except Exception:  # very large / odd systems: fall back to legacy CIP
        Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    out = {}
    for a in m.GetAtoms():
        if a.HasProp("_CIPCode"):
            out[a.GetIdx()] = a.GetProp("_CIPCode")
    return out


def reference_stereo(smiles_or_mol) -> tuple[Chem.Mol, dict[int, str]]:
    ref = Chem.MolFromSmiles(smiles_or_mol) if isinstance(smiles_or_mol, str) else Chem.RemoveHs(smiles_or_mol)
    centers = Chem.FindMolChiralCenters(ref, includeUnassigned=False, useLegacyImplementation=False)
    # N-H "stereocentres" (e.g. protonated amines) invert freely in solution: not real stereo errors
    centers = [(i, lab) for i, lab in centers
               if not (ref.GetAtomWithIdx(i).GetAtomicNum() == 7 and ref.GetAtomWithIdx(i).GetTotalNumHs() > 0)]
    labels = _cip_labels(ref)
    return ref, {i: labels.get(i, lab) for i, lab in centers}


def predicted_stereo(pred: Chem.Mol) -> dict[int, str]:
    m = Chem.Mol(pred)
    for a in m.GetAtoms():
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        a.ClearProp("_CIPCode") if a.HasProp("_CIPCode") else None
    Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    return _cip_labels(m)


@dataclass
class StereoReport:
    n_centers: int
    wrong: list[int] = field(default_factory=list)  # indices in pred
    mapping: tuple = ()

    @property
    def ok(self):
        return not self.wrong


def same_molecule(pred: Chem.Mol, ref: Chem.Mol) -> bool:
    """True when `pred` and `ref` are the same heavy-atom graph.

    A substructure match alone is not sufficient: a small reference (e.g. "CCO")
    matches inside a large ligand. Requiring equal heavy-atom counts as well
    makes the test a graph isomorphism.
    """
    if ref.GetNumHeavyAtoms() != pred.GetNumHeavyAtoms():
        return False
    qp = Chem.AdjustQueryParameters.NoAdjustments()
    qp.makeBondsGeneric = True
    return bool(pred.GetSubstructMatches(Chem.AdjustQueryProperties(ref, qp),
                                         useChirality=False, uniquify=False, maxMatches=1))


def require_same_molecule(pred: Chem.Mol, ref: Chem.Mol) -> None:
    """Raise if the reference does not describe the molecule in the pose.

    Without this, a mismatched reference reports zero stereo errors and the
    input is returned unchanged, which is indistinguishable from success.
    """
    if not same_molecule(pred, ref):
        raise ValueError(
            "the reference does not describe the same molecule as the predicted "
            "pose (%d heavy atoms in the reference, %d in the pose). Pass the "
            "SMILES/CCD that was supplied to the prediction."
            % (ref.GetNumHeavyAtoms(), pred.GetNumHeavyAtoms()))


def check_stereo(pred: Chem.Mol, ref: Chem.Mol, ref_centers: dict[int, str]) -> StereoReport:
    """Compare predicted 3D handedness with the reference definition.
    Tries all graph automorphisms and keeps the mapping with fewest mismatches."""
    plabels = predicted_stereo(pred)
    # match on the heavy-atom graph only: bond orders/aromaticity may be perceived
    # differently in the prediction (e.g. after MMFF typing or CIF parsing)
    qp = Chem.AdjustQueryParameters.NoAdjustments()
    qp.makeBondsGeneric = True
    query = Chem.AdjustQueryProperties(ref, qp)
    matches = pred.GetSubstructMatches(query, useChirality=False, uniquify=False, maxMatches=200)
    if not matches:
        raise ValueError("predicted ligand does not match reference topology")
    best = None
    for mt in matches:
        wrong = [mt[i] for i, lab in ref_centers.items() if plabels.get(mt[i]) != lab]
        if best is None or len(wrong) < len(best.wrong):
            best = StereoReport(len(ref_centers), wrong, mt)
        if not wrong:
            break
    return best


# ---------------------------------------------------------------------------
# Local inversion of stereocenters
# ---------------------------------------------------------------------------


def _reflect_center(mol: Chem.Mol, conf: Chem.Conformer, idx: int) -> bool:
    atom = mol.GetAtomWithIdx(idx)
    heavy = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() > 1]
    hyd = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() == 1]
    if len(heavy) != 3:
        return False
    P = np.array([list(conf.GetAtomPosition(i)) for i in heavy])
    c = np.array(list(conf.GetAtomPosition(idx)))
    n = np.cross(P[1] - P[0], P[2] - P[0])
    n /= np.linalg.norm(n)
    c_new = c - 2 * np.dot(c - P[0], n) * n
    conf.SetAtomPosition(idx, c_new.tolist())
    cen = P.mean(0)
    for h in hyd:  # put the H on the new apex
        d = np.linalg.norm(np.array(list(conf.GetAtomPosition(h))) - c)
        v = c_new - cen
        conf.SetAtomPosition(h, (c_new + v / np.linalg.norm(v) * d).tolist())
    return True


def _constrained_reembed(pred: Chem.Mol, ref: Chem.Mol, mapping, bad: list[int], n_try: int = 8):
    """Re-embed with correct stereo, anchoring atoms >=2 bonds from any bad center."""
    refH = Chem.AddHs(ref)
    dm = Chem.GetDistanceMatrix(pred)
    conf = pred.GetConformer()
    best, best_rms = None, 1e9
    # widen the free zone around the errors until an embedding succeeds;
    # radius None = unconstrained embedding, rigidly aligned on all heavy atoms
    for radius in (2, 3, 4, None):
        cmap = {}
        if radius is not None:
            for r_idx, p_idx in enumerate(mapping):
                if min(dm[p_idx][b] for b in bad) >= radius:
                    cmap[r_idx] = conf.GetAtomPosition(p_idx)
            if len(cmap) < 3:
                continue
        align_on = list(cmap) if cmap else list(range(len(mapping)))
        for seed in range(n_try):
            m = Chem.Mol(refH)
            cid = AllChem.EmbedMolecule(m, coordMap=cmap, randomSeed=seed, useRandomCoords=True, maxAttempts=50) \
                if cmap else AllChem.EmbedMolecule(m, randomSeed=seed)
            if cid < 0:
                continue
            rms = rdMolAlign.AlignMol(m, pred, atomMap=[(r, mapping[r]) for r in align_on])
            if rms < best_rms:
                best, best_rms = m, rms
        if best is not None:
            break
    if best is None:
        return None
    # copy heavy coordinates back into pred's atom order
    out = Chem.Mol(pred)
    oc = out.GetConformer()
    bc = best.GetConformer()
    for r_idx, p_idx in enumerate(mapping):
        oc.SetAtomPosition(p_idx, bc.GetAtomPosition(r_idx))
    out = Chem.RemoveHs(out)
    return Chem.AddHs(out, addCoords=True)


# ---------------------------------------------------------------------------
# Pocket model + restrained refinement
# ---------------------------------------------------------------------------


@dataclass
class Pocket:
    xyz: np.ndarray  # (N,3) protein heavy atoms
    rad: np.ndarray  # (N,) vdW radii

    @classmethod
    def from_pdb(cls, path: str, center: np.ndarray | None = None, cutoff: float = 12.0):
        xyz, rad = [], []
        for line in open(path):
            if not line.startswith(("ATOM", "HETATM")):
                continue
            res = line[17:20].strip()
            if res in ("HOH", "WAT"):
                continue
            el = (line[76:78].strip() or line[12:16].strip()[0]).capitalize()
            if el == "H" or el.upper() in METALS:
                continue
            p = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            if center is not None and np.linalg.norm(np.array(p) - center) > cutoff:
                continue
            xyz.append(p)
            try:
                rad.append(PT.GetRvdw(el))
            except Exception:
                rad.append(1.7)
        if not xyz:
            raise ValueError(
                "no protein heavy atoms were found%s in %s. The pocket would be "
                "empty, so the repair would silently fall back to ligand-internal "
                "terms. Check that the file holds ATOM records, that it is the "
                "receptor for this ligand, and that both are in the same "
                "coordinate frame."
                % ("" if center is None else " within %.1f A of the ligand" % cutoff, path))
        return cls(np.array(xyz).reshape(-1, 3), np.array(rad))


def refine(mol: Chem.Mol, pocket: Pocket | None = None, k_rest: float = 2.0, mobile: set[int] = frozenset(),
           k_mobile: float = 0.05, wall_scale: float = 0.85, k_wall: float = 100.0, max_iter: int = 2000) -> Chem.Mol:
    """MMFF94 minimisation with harmonic position restraints on heavy atoms and a
    soft repulsive wall against protein heavy atoms. Atoms in `mobile` get weak restraints."""
    m = Chem.Mol(mol)
    if m.GetNumAtoms() == m.GetNumHeavyAtoms():
        m = Chem.AddHs(m, addCoords=True)
    Chem.SanitizeMol(m)
    props = ffh.MMFFGetMoleculeProperties(m)
    ff = ffh.MMFFGetMoleculeForceField(m, props, ignoreInterfragInteractions=False)
    x0 = m.GetConformer().GetPositions()
    heavy = np.array([a.GetAtomicNum() > 1 for a in m.GetAtoms()])
    kr = np.where(heavy, k_rest, 0.0)
    for i in mobile:
        kr[i] = k_mobile
    lrad = np.array([PT.GetRvdw(a.GetAtomicNum()) for a in m.GetAtoms()])
    lscale = np.where(heavy, wall_scale, 0.75)
    use_wall = pocket is not None and len(pocket.xyz)

    def f(xflat):
        x = xflat.reshape(-1, 3)
        e = ff.CalcEnergy(xflat.tolist())
        g = np.array(ff.CalcGrad(xflat.tolist())).reshape(-1, 3)
        d = x - x0
        e += np.sum(kr * np.sum(d * d, 1))
        g += 2 * kr[:, None] * d
        if use_wall:
            diff = x[:, None, :] - pocket.xyz[None, :, :]
            r = np.linalg.norm(diff, axis=2) + 1e-9
            r0 = lscale[:, None] * (lrad[:, None] + pocket.rad[None, :])
            viol = np.clip(r0 - r, 0, None)
            e += k_wall * np.sum(viol ** 2)
            coef = (-2 * k_wall * viol / r)[:, :, None]
            g += np.sum(coef * diff, axis=1)
        return e, g.ravel()

    res = minimize(f, x0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    x = res.x.reshape(-1, 3)
    conf = m.GetConformer()
    for i, p in enumerate(x):
        conf.SetAtomPosition(i, p.tolist())
    return m


def pocket_violations(mol: Chem.Mol, pocket: Pocket, scale: float = 0.75) -> int:
    hv = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    x = mol.GetConformer().GetPositions()[hv]
    lr = np.array([PT.GetRvdw(mol.GetAtomWithIdx(i).GetAtomicNum()) for i in hv])
    r = np.linalg.norm(x[:, None] - pocket.xyz[None], axis=2)
    return int(np.sum(r < scale * (lr[:, None] + pocket.rad[None])))


# ---------------------------------------------------------------------------
# Public ligand pipeline
# ---------------------------------------------------------------------------


@dataclass
class LigandResult:
    mol: Chem.Mol
    n_wrong_before: int
    n_wrong_after: int
    method: str
    clashes_before: int = 0
    clashes_after: int = 0


def polish_ligand(pred: Chem.Mol, reference, pocket: Pocket | None = None, fix_stereo: bool = True) -> LigandResult:
    ref, centers = reference_stereo(reference)
    work = Chem.AddHs(Chem.Mol(pred), addCoords=True) if pred.GetNumAtoms() == pred.GetNumHeavyAtoms() else Chem.Mol(pred)
    require_same_molecule(work, ref)
    rep = check_stereo(work, ref, centers) if centers else StereoReport(0)
    n_before = len(rep.wrong)
    cb = pocket_violations(work, pocket) if pocket is not None else 0
    method = "none"
    mobile = set()
    if fix_stereo and rep.wrong:
        method = "reflect"
        for b in rep.wrong:
            mobile |= {b} | {n.GetIdx() for n in work.GetAtomWithIdx(b).GetNeighbors()}
        # adjacent wrong centres share atoms, so one reflection can disturb the next:
        # reflect, re-check, and repeat on whatever is still wrong (max 4 passes)
        cur = rep
        left = []
        for _ in range(4):
            conf = work.GetConformer()
            left = [b for b in cur.wrong if not _reflect_center(work, conf, b)]
            cur = check_stereo(work, ref, centers)
            if not cur.wrong or set(cur.wrong) == set(left):
                break
        if cur.wrong:
            alt = _constrained_reembed(work, ref, cur.mapping, cur.wrong)
            if alt is not None:
                work, method = alt, "reflect+reembed"
    if method != "none" or cb > 0:
        work = refine(work, pocket, mobile=mobile)
        if method == "none":
            method = "clash-relief"
    if centers:
        rep2 = check_stereo(work, ref, centers)
        if rep2.wrong and fix_stereo:  # last resort: constrained re-embed + refine
            alt = _constrained_reembed(work, ref, rep2.mapping, rep2.wrong, n_try=16)
            if alt is not None:
                work = refine(alt, pocket)
                method += "+fallback"
                rep2 = check_stereo(work, ref, centers)
        n_after = len(rep2.wrong)
    else:
        n_after = 0
    ca = pocket_violations(work, pocket) if pocket is not None else 0
    return LigandResult(work, n_before, n_after, method, cb, ca)


# ---------------------------------------------------------------------------
# Protein–protein clash relief (OpenMM)
# ---------------------------------------------------------------------------

VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "SE": 1.90}


def protein_heavy(path_or_lines):
    lines = open(path_or_lines).read().splitlines() if isinstance(path_or_lines, str) else path_or_lines
    atoms = []
    for l in lines:
        if l.startswith("ATOM"):
            el = (l[76:78].strip() or l[12:16].strip()[0]).upper()
            if el == "H":
                continue
            atoms.append(dict(name=l[12:16].strip(), res=l[17:20], chain=l[21], resi=int(l[22:26]), icode=l[26],
                              el=el, xyz=np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])))
    return atoms


def find_clashes(atoms, overlap: float = 0.4, severe_scale: float = 0.75):
    """Heavy-atom clashes between atoms of different residues that are not
    peptide-bonded neighbours. Returns (n_clash, n_severe, set(residue keys))."""
    from scipy.spatial import cKDTree

    X = np.array([a["xyz"] for a in atoms])
    R = np.array([VDW.get(a["el"], 1.7) for a in atoms])
    key = [(a["chain"], a["resi"], a["icode"]) for a in atoms]
    # sequence neighbours by order in the file (robust to insertion codes / numbering gaps)
    order = {}
    for k in key:
        if k not in order:
            order[k] = len(order)
    tree = cKDTree(X)
    pairs = tree.query_pairs(3.6, output_type="ndarray")
    n, ns, res = 0, 0, set()
    polar = {"N", "O"}
    for i, j in pairs:
        ki, kj = key[i], key[j]
        if ki == kj:
            continue
        if ki[0] == kj[0] and abs(order[ki] - order[kj]) == 1:
            # skip backbone-backbone across the peptide bond and its neighbours
            bb = {"N", "CA", "C", "O"}
            if atoms[i]["name"] in bb and atoms[j]["name"] in bb:
                continue
            if {atoms[i]["name"], atoms[j]["name"]} & {"C", "N"} and ("CD" in (atoms[i]["name"], atoms[j]["name"])):
                continue  # proline ring vs previous carbonyl
        if atoms[i]["name"] == "SG" and atoms[j]["name"] == "SG":
            continue  # disulfide
        d = np.linalg.norm(X[i] - X[j])
        lim = R[i] + R[j] - overlap
        if atoms[i]["el"] in polar and atoms[j]["el"] in polar:
            lim = 2.5  # allow hydrogen bonds
        if d < lim:
            n += 1
            res |= {ki, kj}
        if d < severe_scale * (R[i] + R[j]):
            ns += 1
    return n, ns, res


def relax_protein(in_pdb: str, out_pdb: str, mode: str = "targeted", k_restraint: float = 10.0,
                  shell: float = 6.0, max_iter: int = 0, tolerance: float = 2.39) -> dict:
    """mode='targeted': residues within `shell` Å of clashing residues are mobile
    (heavy atoms weakly restrained to the input), all others frozen.
    mode='global': AF2-style Amber relax, every heavy atom restrained with k_restraint.
    mode='free': unrestrained minimisation (baseline)."""
    import openmm as mm
    from openmm import app, unit
    from pdbfixer import PDBFixer

    fixer = PDBFixer(filename=in_pdb)
    fixer.removeHeterogens(keepWater=False)
    fixer.findMissingResidues()
    fixer.missingResidues = {}
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()
    fixer.addMissingHydrogens(7.0)
    ff = app.ForceField("amber14-all.xml")
    system = ff.createSystem(fixer.topology, nonbondedMethod=app.CutoffNonPeriodic, nonbondedCutoff=1.0 * unit.nanometer,
                             constraints=None)
    pos = fixer.positions
    top = fixer.topology
    atoms = list(top.atoms())
    X = np.array(pos.value_in_unit(unit.angstrom))
    heavy_idx = [a.index for a in atoms if a.element is not None and a.element.symbol != "H"]

    mobile_res = None
    if mode == "targeted":
        hv_atoms = [dict(name=a.name, res=a.residue.name, chain=a.residue.chain.id, resi=int(a.residue.id),
                         icode=a.residue.insertionCode or " ", el=a.element.symbol.upper(), xyz=X[a.index]) for a in atoms
                    if a.element.symbol != "H"]
        _, _, clash_res = find_clashes(hv_atoms)
        if not clash_res:
            app.PDBFile.writeFile(top, pos, open(out_pdb, "w"))
            return {"mobile_atoms": 0}
        from scipy.spatial import cKDTree

        cl_xyz = np.array([a["xyz"] for a in hv_atoms if (a["chain"], a["resi"], a["icode"]) in clash_res])
        tree = cKDTree(cl_xyz)
        mobile_res = set()
        for r in top.residues():
            rx = X[[a.index for a in r.atoms()]]
            if tree.query(rx, distance_upper_bound=shell)[0].min() < shell:
                mobile_res.add(r.index)
        for a in atoms:
            if a.residue.index not in mobile_res:
                system.setParticleMass(a.index, 0.0)  # frozen
    if mode in ("targeted", "global"):
        k = (k_restraint if mode == "global" else 1.0) * unit.kilocalories_per_mole / unit.angstrom ** 2
        force = mm.CustomExternalForce("0.5*k*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
        force.addGlobalParameter("k", k)
        for p in ("x0", "y0", "z0"):
            force.addPerParticleParameter(p)
        for i in heavy_idx:
            if mobile_res is not None and atoms[i].residue.index not in mobile_res:
                continue
            force.addParticle(i, pos[i].value_in_unit(unit.nanometer))
        system.addForce(force)
    integ = mm.LangevinIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 0.002 * unit.picosecond)
    plat = mm.Platform.getPlatformByName("CPU")
    sim = app.Simulation(top, system, integ, plat)
    sim.context.setPositions(pos)
    sim.minimizeEnergy(tolerance=tolerance * unit.kilocalories_per_mole / unit.angstrom, maxIterations=max_iter)
    state = sim.context.getState(getPositions=True)
    app.PDBFile.writeFile(top, state.getPositions(), open(out_pdb, "w"), keepIds=True)
    return {"mobile_atoms": sum(1 for a in atoms if mobile_res is None or a.residue.index in mobile_res)}


def polish_protein(in_pdb: str, out_pdb: str, mode: str = "targeted", rounds: int = 3) -> dict:
    """Repeat relaxation (up to `rounds`) while clashes remain and keep decreasing."""
    import os, shutil, tempfile

    cur = in_pdb
    prev = find_clashes(protein_heavy(in_pdb))[0]
    info = {"rounds": 0, "mobile_atoms": 0}
    tmpd = tempfile.mkdtemp()
    for r in range(rounds):
        nxt = os.path.join(tmpd, f"r{r}.pdb")
        i = relax_protein(cur, nxt, mode=mode)
        n = find_clashes(protein_heavy(nxt))[0]
        info["rounds"] = r + 1
        info["mobile_atoms"] = max(info["mobile_atoms"], i["mobile_atoms"])
        cur = nxt
        if n == 0 or n >= prev or mode == "free":
            break
        prev = n
    shutil.copy(cur, out_pdb)
    shutil.rmtree(tmpd, ignore_errors=True)
    return info


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ligand")
    a.add_argument("--pred", required=True, help="predicted ligand pose (SDF)")
    a.add_argument("--smiles", required=True, help="reference SMILES with stereo (the AF3 input)")
    a.add_argument("--protein", help="predicted protein (PDB) for clash relief")
    a.add_argument("--out", required=True)
    b = sub.add_parser("protein")
    b.add_argument("--pred", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--mode", default="targeted", choices=["targeted", "global", "free"])
    args = ap.parse_args()
    if args.cmd == "ligand":
        pred = Chem.MolFromMolFile(args.pred, removeHs=False)
        ref = Chem.MolFromSmiles(args.smiles)
        pred = AllChem.AssignBondOrdersFromTemplate(ref, Chem.RemoveHs(pred, sanitize=False)) if pred is None else pred
        pocket = Pocket.from_pdb(args.protein, pred.GetConformer().GetPositions().mean(0)) if args.protein else None
        r = polish_ligand(pred, args.smiles, pocket)
        Chem.MolToMolFile(r.mol, args.out)
        print(f"wrong stereocenters: {r.n_wrong_before} -> {r.n_wrong_after}; clashes: {r.clashes_before} -> {r.clashes_after}; method: {r.method}")
    else:
        before = find_clashes(protein_heavy(args.pred))
        info = polish_protein(args.pred, args.out, mode=args.mode)
        after = find_clashes(protein_heavy(args.out))
        print(f"clashes: {before[0]} -> {after[0]} (severe {before[1]} -> {after[1]}); mobile atoms: {info['mobile_atoms']}")


if __name__ == "__main__":
    main()
