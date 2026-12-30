"""
TariqPSR — Pocket-Guided Stereochemical Repair of predicted protein–ligand complexes.

A wrong stereo element in a predicted ligand can be corrected in several
geometrically different ways. Which one is right depends on how the model
erred, and the protein pocket holds the information to tell them apart.
TariqPSR therefore:

  1. detects every wrong stereo element against the input SMILES/CCD:
     tetrahedral centres on C, N (non N-H), S and P, and E/Z double bonds;
  2. enumerates the local repair modes of each wrong element
       - reflect : move the centre atom through the plane of its 3 heavy neighbours
       - swap    : exchange two substituent branches by a 180° rotation about the
                   bisector of their bonds (any odd permutation inverts the centre;
                   works for quaternary centres and keeps every branch rigid)
       - ezflip  : rotate one side of a double bond 180° about the bond axis
     and combines them across coupled errors;
  3. relaxes every candidate in the fixed pocket (restrained MMFF94 + soft wall);
  4. scores each candidate with a Vinardo-type protein–ligand score, the ligand's
     internal strain and its movement from the prediction, and keeps the best;
  5. reports a repair cost: how much worse the correct stereoisomer fits than the
     wrong pose the model produced (a large cost flags an unreliable prediction).

Works on the output of any model (AlphaFold 3 Server, AF3, Boltz, Chai, Protenix),
CPU only, no access to model weights.

    python tariqpsr.py --pred ligand.sdf --smiles "<SMILES>" --protein protein.pdb --out fixed.sdf
"""
from __future__ import annotations

import argparse
import itertools
import math
import json
import time
from dataclasses import dataclass, field

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdCIPLabeler, rdMolAlign
from rdkit.Chem import rdForceFieldHelpers as ffh

import tariqpsr_core as ap

RDLogger.DisableLog("rdApp.*")
PT = Chem.GetPeriodicTable()

# ---------------------------------------------------------------------------
# 1. Stereo elements: tetrahedral centres + double bonds
# ---------------------------------------------------------------------------


def _labels(mol: Chem.Mol) -> tuple[dict, dict]:
    m = Chem.Mol(mol)
    try:
        rdCIPLabeler.AssignCIPLabels(m)
    except Exception:
        Chem.AssignStereochemistry(m, cleanIt=True, force=True)
    atoms = {a.GetIdx(): a.GetProp("_CIPCode") for a in m.GetAtoms() if a.HasProp("_CIPCode")}
    bonds = {}
    for b in m.GetBonds():
        if b.GetBondType() == Chem.BondType.DOUBLE and b.HasProp("_CIPCode"):
            bonds[frozenset((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))] = b.GetProp("_CIPCode")
    return atoms, bonds


@dataclass
class Reference:
    mol: Chem.Mol
    centers: dict  # ref atom idx -> R/S
    bonds: dict  # frozenset(ref i, j) -> E/Z

    @classmethod
    def from_smiles(cls, smiles_or_mol):
        ref = Chem.MolFromSmiles(smiles_or_mol) if isinstance(smiles_or_mol, str) else Chem.RemoveHs(smiles_or_mol)
        _, centers = ap.reference_stereo(ref)  # tetrahedral C/N/S/P, N-H excluded
        _, bonds = _labels(ref)
        return cls(ref, centers, bonds)

    @property
    def n_elements(self):
        return len(self.centers) + len(self.bonds)


@dataclass
class Check:
    wrong_atoms: list = field(default_factory=list)  # pred indices
    wrong_bonds: list = field(default_factory=list)  # (pred i, pred j)
    mapping: tuple = ()

    @property
    def n_wrong(self):
        return len(self.wrong_atoms) + len(self.wrong_bonds)


def perceive(pred: Chem.Mol) -> tuple[dict, dict]:
    m = Chem.Mol(pred)
    for a in m.GetAtoms():
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for b in m.GetBonds():
        b.SetStereo(Chem.BondStereo.STEREONONE)
    Chem.AssignStereochemistryFrom3D(m, replaceExistingTags=True)
    return _labels(m)


def check(pred: Chem.Mol, ref: Reference) -> Check:
    pa, pb = perceive(pred)
    qp = Chem.AdjustQueryParameters.NoAdjustments()
    qp.makeBondsGeneric = True
    query = Chem.AdjustQueryProperties(ref.mol, qp)
    matches = pred.GetSubstructMatches(query, useChirality=False, uniquify=False, maxMatches=200)
    if not matches:
        raise ValueError("prediction does not match the reference topology")
    best = None
    for mt in matches:
        wa = [mt[i] for i, lab in ref.centers.items() if pa.get(mt[i]) != lab]
        wb = []
        for key, lab in ref.bonds.items():
            i, j = tuple(key)
            if pb.get(frozenset((mt[i], mt[j]))) != lab:
                wb.append((mt[i], mt[j]))
        c = Check(wa, wb, mt)
        if best is None or c.n_wrong < best.n_wrong:
            best = c
        if c.n_wrong == 0:
            break
    return best


# ---------------------------------------------------------------------------
# 2. Repair modes
# ---------------------------------------------------------------------------


def _subtree(mol, root, blocked):
    """Atoms reachable from root without passing `blocked`; None if root and
    blocked share a ring (the branch cannot be moved rigidly on its own)."""
    seen, stack = {root}, [root]
    while stack:
        a = stack.pop()
        for n in mol.GetAtomWithIdx(a).GetNeighbors():
            j = n.GetIdx()
            if j == blocked:
                if a != root:
                    return None
                continue
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return seen


def _rot180(X, idx, origin, axis):
    axis = axis / np.linalg.norm(axis)
    P = X[idx] - origin
    X[idx] = origin + 2 * np.outer(P @ axis, axis) - P  # Rodrigues for 180°
    return X


@dataclass
class Mode:
    name: str
    moved: frozenset
    apply: callable  # X (n,3) -> X


def modes_for_center(mol, c) -> list[Mode]:
    atom = mol.GetAtomWithIdx(c)
    nbrs = [n.GetIdx() for n in atom.GetNeighbors()]
    heavy = [n for n in nbrs if mol.GetAtomWithIdx(n).GetAtomicNum() > 1]
    out = []
    if len(heavy) == 3:
        hyd = [n for n in nbrs if n not in heavy]

        def refl(X, c=c, heavy=heavy, hyd=hyd):
            X = X.copy()
            P = X[heavy]
            nrm = np.cross(P[1] - P[0], P[2] - P[0]); nrm /= np.linalg.norm(nrm)
            old = X[c].copy()
            X[c] = old - 2 * np.dot(old - P[0], nrm) * nrm
            v = X[c] - P.mean(0); v /= np.linalg.norm(v)
            for h in hyd:
                X[h] = X[c] + v * np.linalg.norm(X[h] - old)
            return X

        out.append(Mode("reflect", frozenset([c] + hyd), refl))
    for a, b in itertools.combinations(nbrs, 2):
        sa, sb = _subtree(mol, a, c), _subtree(mol, b, c)
        if sa is None or sb is None or sa & sb:
            continue
        idx = sorted(sa | sb)

        def swap(X, c=c, a=a, b=b, idx=idx):
            X = X.copy()
            ua = X[a] - X[c]; ub = X[b] - X[c]
            ax = ua / np.linalg.norm(ua) + ub / np.linalg.norm(ub)
            return _rot180(X, idx, X[c].copy(), ax)

        out.append(Mode(f"swap({a},{b})", frozenset(idx), swap))
    return out


def modes_for_bond(mol, i, j) -> list[Mode]:
    out = []
    for p, q in ((i, j), (j, i)):
        side = _subtree(mol, q, p)
        if side is None:
            continue
        side = sorted(side - {q})
        if not side:
            continue

        def flip(X, p=p, q=q, side=side):
            X = X.copy()
            return _rot180(X, side, X[q].copy(), X[q] - X[p])

        out.append(Mode(f"ezflip({p}-{q})", frozenset(side), flip))
    return out


# ---------------------------------------------------------------------------
# 3. Pocket model with interaction typing (Vinardo-type score)
# ---------------------------------------------------------------------------

VINARDO_R = {"C": 2.0, "N": 1.75, "O": 1.6, "S": 2.0, "P": 2.1, "F": 1.545, "Cl": 2.045, "Br": 2.165, "I": 2.36}
POLAR_C = {"SER": {"CB"}, "THR": {"CB"}, "TYR": {"CZ"}, "ASP": {"CG"}, "GLU": {"CD"}, "ASN": {"CG"}, "GLN": {"CD"},
           "LYS": {"CE"}, "ARG": {"CD", "CZ"}, "HIS": {"CG", "CD2", "CE1"}, "HID": {"CG", "CD2", "CE1"},
           "HIE": {"CG", "CD2", "CE1"}, "HIP": {"CG", "CD2", "CE1"}, "TRP": {"CD1", "CE2"}, "PRO": {"CD"}}
DONOR = {"ARG": {"NE", "NH1", "NH2"}, "ASN": {"ND2"}, "GLN": {"NE2"}, "HIS": {"ND1", "NE2"}, "HID": {"ND1"},
         "HIE": {"NE2"}, "HIP": {"ND1", "NE2"}, "LYS": {"NZ"}, "TRP": {"NE1"}, "SER": {"OG"}, "THR": {"OG1"},
         "TYR": {"OH"}, "CYS": {"SG"}}
ACC_N = {"HIS": {"ND1", "NE2"}, "HID": {"NE2"}, "HIE": {"ND1"}}


@dataclass
class TypedPocket:
    xyz: np.ndarray
    el: list
    rv: np.ndarray  # vdW radii (RDKit) for the clash wall
    rvin: np.ndarray  # Vinardo radii
    hyd: np.ndarray
    don: np.ndarray
    acc: np.ndarray

    @classmethod
    def from_pdb(cls, path, center, cutoff=12.0):
        rows = []
        for l in open(path):
            if not l.startswith(("ATOM", "HETATM")):
                continue
            res, name = l[17:20].strip(), l[12:16].strip()
            if res in ("HOH", "WAT"):
                continue
            el = (l[76:78].strip() or name[0]).capitalize()
            if el == "H" or el.upper() in ap.METALS:
                continue
            p = np.array([float(l[30:38]), float(l[38:46]), float(l[46:54])])
            if np.linalg.norm(p - center) > cutoff:
                continue
            het = l.startswith("HETATM")
            if el == "C":
                hyd = het or (name not in ("C", "CA") and name not in POLAR_C.get(res, set()))
            else:
                hyd = el in ("F", "Cl", "Br", "I")
            don = (el == "N" and name == "N" and res != "PRO") or name in DONOR.get(res, set()) or (het and el in ("N", "O"))
            acc = el == "O" or name in ACC_N.get(res, set()) or (het and el == "N")
            rows.append((p, el, hyd, don, acc))
        if not rows:
            raise ValueError(
                "no protein heavy atoms were found within %.1f A of the ligand in "
                "%s. The pocket would be empty and the repair would silently fall "
                "back to ligand-internal terms, which is not pocket-guided repair. "
                "Check that the file holds ATOM records, that it is the receptor "
                "for this ligand, and that both are in the same coordinate frame."
                % (cutoff, path))
        xyz = np.array([r[0] for r in rows]).reshape(-1, 3)
        el = [r[1] for r in rows]
        rv = np.array([PT.GetRvdw(e) if e in VINARDO_R else 1.7 for e in el])
        return cls(xyz, el, rv, np.array([VINARDO_R.get(e, 2.0) for e in el]),
                   np.array([r[2] for r in rows], bool), np.array([r[3] for r in rows], bool),
                   np.array([r[4] for r in rows], bool))

    def wall(self) -> ap.Pocket:
        return ap.Pocket(self.xyz, self.rv)


def ligand_types(mol):
    hv = [a for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    idx = [a.GetIdx() for a in hv]
    el = [a.GetSymbol() for a in hv]
    hyd, don, acc = [], [], []
    for a in hv:
        s = a.GetSymbol()
        if s == "C":
            hyd.append(all(n.GetSymbol() not in ("N", "O") for n in a.GetNeighbors()))
        else:
            hyd.append(s in ("F", "Cl", "Br", "I"))
        don.append(s in ("N", "O") and a.GetTotalNumHs() > 0)
        if s == "O":
            acc.append(True)
        elif s == "N":
            amide = any(n.GetSymbol() == "C" and any(b.GetBondType() == Chem.BondType.DOUBLE and
                        b.GetOtherAtom(n).GetSymbol() in ("O", "S") for b in n.GetBonds()) for n in a.GetNeighbors())
            acc.append(a.GetTotalNumHs() == 0 and a.GetFormalCharge() <= 0 and not amide and
                       (a.GetDegree() < 3 or a.GetIsAromatic() and a.GetDegree() == 2))
        else:
            acc.append(False)
    return idx, np.array([VINARDO_R.get(e, 2.0) for e in el]), np.array(hyd), np.array(don), np.array(acc)


def vinardo_eg(X, types, P: TypedPocket, cutoff=8.0):
    """Vinardo-type intermolecular energy of heavy-atom coordinates X (n,3) and its gradient."""
    _, r, hyd, don, acc = types
    diff = X[:, None] - P.xyz[None]
    D = np.linalg.norm(diff, axis=2) + 1e-9
    m = D < cutoff
    d = D - r[:, None] - P.rvin[None]
    g = np.exp(-(d / 0.8) ** 2)
    hmask = hyd[:, None] & P.hyd[None]
    bmask = (don[:, None] & P.acc[None]) | (acc[:, None] & P.don[None])
    e = (-0.045 * g + 0.8 * np.where(d < 0, d * d, 0) - 0.035 * np.clip((2.5 - d) / 2.5, 0, 1) * hmask
         - 0.6 * np.clip(-d / 0.6, 0, 1) * bmask)
    de = (-0.045 * (-2 * d / 0.64) * g + 0.8 * np.where(d < 0, 2 * d, 0)
          - 0.035 * np.where((d > 0) & (d < 2.5), -1 / 2.5, 0) * hmask
          - 0.6 * np.where((d > -0.6) & (d < 0), -1 / 0.6, 0) * bmask)
    e, de = e * m, de * m
    grad = np.sum((de / D)[:, :, None] * diff, axis=1)
    return float(e.sum()), grad


def vinardo(mol, P: TypedPocket, types=None) -> float:
    types = types or ligand_types(mol)
    return vinardo_eg(mol.GetConformer().GetPositions()[types[0]], types, P)[0]


def refine_scored(mol, P: TypedPocket | None, types, mobile=frozenset(), k_rest=2.0, k_mobile=0.05, w_v=1.0,
                  wall_scale=0.85, k_wall=100.0, max_iter=1500):
    """Restrained MMFF94 + soft clash wall + Vinardo pocket term: each candidate is
    relaxed into the pocket on the same energy it is later scored with."""
    from scipy.optimize import minimize

    m = Chem.Mol(mol)
    Chem.SanitizeMol(m)
    ff = ffh.MMFFGetMoleculeForceField(m, ffh.MMFFGetMoleculeProperties(m), ignoreInterfragInteractions=False)
    x0 = m.GetConformer().GetPositions()
    heavy = np.array([a.GetAtomicNum() > 1 for a in m.GetAtoms()])
    kr = np.where(heavy, k_rest, 0.0)
    for i in mobile:
        kr[i] = k_mobile
    hv = types[0]
    lrad = np.array([PT.GetRvdw(a.GetAtomicNum()) for a in m.GetAtoms()])
    lscale = np.where(heavy, wall_scale, 0.75)

    def f(xf):
        x = xf.reshape(-1, 3)
        e = ff.CalcEnergy(xf.tolist())
        g = np.array(ff.CalcGrad(xf.tolist())).reshape(-1, 3)
        dx = x - x0
        e += np.sum(kr * np.sum(dx * dx, 1))
        g += 2 * kr[:, None] * dx
        if P is not None and len(P.xyz):
            diff = x[:, None] - P.xyz[None]
            r = np.linalg.norm(diff, axis=2) + 1e-9
            viol = np.clip(lscale[:, None] * (lrad[:, None] + P.rv[None]) - r, 0, None)
            e += k_wall * np.sum(viol ** 2)
            g += np.sum((-2 * k_wall * viol / r)[:, :, None] * diff, axis=1)
            ev, gv = vinardo_eg(x[hv], types, P)
            e += w_v * ev
            g[hv] += w_v * gv
        return e, g.ravel()

    res = minimize(f, x0.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    return _set_xyz(m, res.x.reshape(-1, 3))


def mmff_energy(mol) -> float:
    m = Chem.Mol(mol)
    Chem.SanitizeMol(m)
    ff = ffh.MMFFGetMoleculeForceField(m, ffh.MMFFGetMoleculeProperties(m))
    return ff.CalcEnergy()


# ---------------------------------------------------------------------------
# 4. Search
# ---------------------------------------------------------------------------


@dataclass
class Candidate:
    modes: tuple
    mol: Chem.Mol
    inter: float = 0.0  # Vinardo-type pocket energy (lower = better fit)
    strain: float = 0.0  # MMFF94 intramolecular energy
    disp: float = 0.0  # heavy-atom RMSD from the prediction
    moved: int = 0  # heavy atoms relocated by the repair modes
    score: float = 0.0


@dataclass
class Weights:
    """Selection weights. Defaults were fixed on development targets only
    (thrombin, hif2a) and never tuned on the test targets."""
    w_strain: float = 0.1
    w_disp: float = 4.0
    w_moved: float = 1.0
    k_rest: float = 2.0


@dataclass
class Result:
    mol: Chem.Mol
    n_wrong_before: int
    n_wrong_after: int
    chosen: tuple
    n_candidates: int
    repair_cost: float  # score(best correct) - score(model's wrong pose, relaxed the same way)
    candidates: list
    base: Candidate | None
    runtime: float


def _heavy_rmsd(a, b):
    return rdMolAlign.CalcRMS(Chem.RemoveHs(a), Chem.RemoveHs(b))


def _set_xyz(mol, X):
    m = Chem.Mol(mol)
    conf = m.GetConformer()
    for i, p in enumerate(X):
        conf.SetAtomPosition(i, p.tolist())
    return m


MODE_NAMES = ("reflect", "swap", "ezflip")


def enumerate_candidates(pred, ref: Reference, pocket, k_rest=2.0, max_candidates=64, mode_filter=None):
    """All stereo-correct repair candidates, each relaxed in the pocket, with their features."""
    work = Chem.AddHs(Chem.Mol(pred), addCoords=True) if pred.GetNumAtoms() == pred.GetNumHeavyAtoms() else Chem.Mol(pred)
    # The reference must describe the same molecule as the pose. This is checked
    # even when the reference carries no stereo elements: otherwise a mismatched
    # reference silently reports zero errors and returns the input unchanged.
    ap.require_same_molecule(work, ref.mol)
    chk = check(work, ref) if ref.n_elements else Check()
    types = ligand_types(work)
    heavy = {a.GetIdx() for a in work.GetAtoms() if a.GetAtomicNum() > 1}

    def evaluate(mol, modes, mobile, moved):
        r = refine_scored(mol, pocket, types, mobile=mobile, k_rest=k_rest)
        c = Candidate(modes, r, moved=moved)
        c.inter = vinardo(r, pocket, types) if pocket is not None else 0.0
        c.strain = mmff_energy(r)
        c.disp = _heavy_rmsd(r, work)
        return c

    if chk.n_wrong == 0:  # nothing to repair: the prediction is returned unchanged (no relaxation)
        return work, chk, None, [], 0
    base = evaluate(work, ("input",), set(), 0)
    per_elem = [modes_for_center(work, c) for c in chk.wrong_atoms] + [modes_for_bond(work, i, j) for i, j in chk.wrong_bonds]
    if mode_filter:
        # A filter that matches no mode name is almost always a typo (e.g.
        # "reflection"). Left unchecked it removes every candidate and the run
        # falls through to the re-embedding fallback, which is not the mode asked for.
        if not any(mode_filter == n or n.startswith(mode_filter) for n in MODE_NAMES):
            raise ValueError("mode_filter=%r matches none of the repair modes %s"
                             % (mode_filter, ", ".join(MODE_NAMES)))
        per_elem = [[m for m in ms if m.name.startswith(mode_filter)] for ms in per_elem]
    if len(per_elem) > 1:
        # coupled elements (e.g. cis/trans ring centres) flip together: inverting ONE
        # of them can fix both labels, so each element may also be left untouched
        keep = Mode("keep", frozenset(), lambda X: X)
        per_elem = [ms + [keep] for ms in per_elem]
    X0 = work.GetConformer().GetPositions()
    # bound the combinatorial search: with many wrong elements the full product explodes
    # (e.g. 8^10 for ten centres). Trim each element's modes, largest displacement first,
    # until at most COMBO_LIMIT combinations remain; reflection and 'keep' are never dropped.
    COMBO_LIMIT = 5000
    per_elem = [sorted(ms, key=lambda m: len(m.moved)) for ms in per_elem]
    while all(per_elem) and math.prod(len(ms) for ms in per_elem) > COMBO_LIMIT:
        i = max(range(len(per_elem)), key=lambda k: len(per_elem[k]))
        ms = per_elem[i]
        drop = next((j for j in range(len(ms) - 1, -1, -1) if ms[j].name not in ("reflect", "keep")), None)
        if drop is None:
            break
        ms.pop(drop)
    combos = list(itertools.product(*per_elem)) if all(per_elem) else []
    combos.sort(key=lambda cb: sum(len(m.moved) for m in cb))
    combos = combos[:max_candidates]
    cands = []
    for cb in combos:
        X = X0
        for m in cb:
            X = m.apply(X)
        moved_all = set().union(*[m.moved for m in cb])
        names = [m.name for m in cb if m.name != "keep"] or ["reflect"]
        # adjacent wrong centres share atoms: one move can disturb a neighbour's
        # handedness. Re-check and reflect whatever is still wrong (<= 3 passes).
        for _ in range(3):
            rest = check(_set_xyz(work, X), ref)
            if rest.n_wrong == 0:
                break
            fixed_any = False
            for c in rest.wrong_atoms:
                rm = [m for m in modes_for_center(work, c) if m.name == "reflect"]
                if rm:
                    X = rm[0].apply(X); moved_all |= rm[0].moved; fixed_any = True
            if not fixed_any:
                break
        mobile = moved_all | {n.GetIdx() for i in moved_all for n in work.GetAtomWithIdx(i).GetNeighbors()}
        c = evaluate(_set_xyz(work, X), tuple(names), mobile, len(moved_all & heavy))
        if check(c.mol, ref).n_wrong == 0:
            cands.append(c)
    # Anchored re-embedding is enumerated as a routine candidate - not only as a last
    # resort - whenever reflection is unavailable at some erroneous centre, i.e. a
    # stereocentre carrying no hydrogen (a quaternary carbon, a sulfoxide sulfur).
    # There the only local alternative is substituent exchange, which rotates whole
    # branches and can relocate a large substituent across the binding site; if the
    # centre is also in a ring, a single exchange may be the only candidate, leaving
    # the selection score nothing to choose against.
    no_reflect = any(
        not any(m.name == "reflect" for m in modes_for_center(work, c))
        for c in chk.wrong_atoms
    )
    if not cands or no_reflect:  # coupled ring errors; H-free stereocentres
        bad = chk.wrong_atoms + [a for ab in chk.wrong_bonds for a in ab]
        alt = ap._constrained_reembed(work, ref.mol, chk.mapping, bad, n_try=16)
        if alt is not None:
            c = evaluate(alt, ("reembed",), set(), 0)
            if check(c.mol, ref).n_wrong == 0:
                cands.append(c)
    return work, chk, base, cands, len(combos)


def select(cands, base, w: Weights):
    pool = cands + [base]
    e_min = min(c.strain for c in pool)
    for c in pool:
        c.score = c.inter + w.w_strain * (c.strain - e_min) + w.w_disp * c.disp + w.w_moved * c.moved
    return min(cands, key=lambda c: c.score) if cands else None


def repair(pred: Chem.Mol, reference, pocket: TypedPocket | None = None, weights: Weights | None = None,
           max_candidates: int = 64, mode_filter: str | None = None) -> Result:
    """mode_filter='reflect' restricts the search to reflection (ablation)."""
    t0 = time.time()
    w = weights or Weights()
    ref = reference if isinstance(reference, Reference) else Reference.from_smiles(reference)
    work, chk, base, cands, ncomb = enumerate_candidates(pred, ref, pocket, w.k_rest, max_candidates, mode_filter)
    if chk.n_wrong == 0:
        return Result(work, 0, 0, ("none",), 0, 0.0, [], base, time.time() - t0)
    best = select(cands, base, w)
    if best is None:
        return Result(work, chk.n_wrong, chk.n_wrong, ("failed",), ncomb, float("nan"), [], base, time.time() - t0)
    return Result(best.mol, chk.n_wrong, check(best.mol, ref).n_wrong, best.modes, ncomb,
                  best.score - base.score, cands, base, time.time() - t0)


def main():
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--pred", required=True, help="predicted ligand (SDF)")
    ap_.add_argument("--smiles", required=True, help="input SMILES given to the model")
    ap_.add_argument("--protein", help="predicted protein (PDB)")
    ap_.add_argument("--out", required=True)
    ap_.add_argument("--report", help="write a JSON report here")
    a = ap_.parse_args()

    # --- input validation -------------------------------------------------
    # These checks only turn unclear failures into clear messages. They do not
    # change the repair itself: a run that got past them before behaves
    # identically now.
    import os, sys

    def die(msg):
        sys.stderr.write("error: %s\n" % msg)
        raise SystemExit(2)

    if not os.path.isfile(a.pred):
        die("--pred file not found: %s" % a.pred)
    if a.protein and not os.path.isfile(a.protein):
        die("--protein file not found: %s" % a.protein)

    ref_mol = Chem.MolFromSmiles(a.smiles)
    if ref_mol is None:
        die("--smiles could not be parsed as a SMILES string: %r" % a.smiles)

    pred = Chem.MolFromMolFile(a.pred, removeHs=False, sanitize=True)
    if pred is None:
        die("--pred could not be read as an SDF/MOL file: %s" % a.pred)
    if pred.GetNumConformers() == 0:
        die("--pred contains no 3D coordinates: %s" % a.pred)

    # The SMILES must describe the same molecule as the predicted pose. Without
    # this check a mismatched --smiles reports "0 errors" and writes the input
    # back unchanged, which looks like success.
    if not ap.same_molecule(pred, ref_mol):
        die("--smiles does not describe the same molecule as --pred "
            "(%d heavy atoms in the SMILES, %d in the pose). Give the SMILES "
            "that was supplied to the prediction."
            % (ref_mol.GetNumHeavyAtoms(), pred.GetNumHeavyAtoms()))
    # ----------------------------------------------------------------------

    try:
        pocket = (TypedPocket.from_pdb(a.protein, pred.GetConformer().GetPositions().mean(0))
                  if a.protein else None)
    except ValueError as e:
        die(str(e))
    try:
        r = repair(pred, a.smiles, pocket)
    except ValueError as e:
        die(str(e))
    Chem.MolToMolFile(r.mol, a.out)
    rep = dict(wrong_before=r.n_wrong_before, wrong_after=r.n_wrong_after, chosen=list(r.chosen),
               n_candidates=r.n_candidates, repair_cost=r.repair_cost, runtime_s=round(r.runtime, 3))
    print(json.dumps(rep))
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=2)
    # A run that could not repair every error must not look like success to a
    # script iterating over many predictions.
    if r.n_wrong_after:
        sys.stderr.write("error: %d stereo element(s) still wrong after repair\n"
                         % r.n_wrong_after)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
