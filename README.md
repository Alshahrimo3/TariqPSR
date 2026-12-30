# TariqPSR

**Pocket-guided repair of ligand stereochemistry and steric clashes in AlphaFold 3 predictions.**

Mohammed M. Alshehri

Co-folding models such as AlphaFold 3 frequently return a ligand whose
configuration differs from the one specified in the input SMILES. TariqPSR
repairs the finished coordinates. It needs no model weights, no retraining and
no second inference pass, so it works on output from a hosted service, a fixed
pipeline, or a run that finished months ago.

It runs on CPU in a few seconds per complex.

## Method

TariqPSR compares the three-dimensional pose against the SMILES string that was
given to the predictor and finds the stereo elements that disagree with it:
tetrahedral centres on carbon, nitrogen, sulfur and phosphorus, and the
configuration of E/Z double bonds. Nitrogen centres carrying a hydrogen are
skipped, because they invert freely in solution and their apparent handedness in
a predicted structure is not an error.

A wrong stereo element can be corrected in more than one way, and the geometries
that result are not equivalent. TariqPSR enumerates the local operations
available at each wrong element:

- `reflect` moves the centre atom through the plane of its three heavy
  neighbours. This inverts the configuration and leaves all three bond lengths
  exact.
- `swap` exchanges two substituent branches by rotating them 180° about the
  bisector of their bonds. Any odd permutation inverts the centre and every
  branch stays rigid, so this reaches quaternary centres, which reflection
  cannot: that operation needs exactly three heavy neighbours to define a plane.
- `ezflip` rotates one side of a double bond 180° about the bond axis.
- `reembed` re-embeds the correct isomer with the atoms away from the error held
  in place. It is used when coupled errors in a ring admit no local move, and
  also whenever reflection is unavailable at an erroneous centre, which is the
  case at any stereocentre carrying no hydrogen. There the only local
  alternative is `swap`, which rotates whole branches and can carry a large
  substituent across the pocket, so re-embedding is enumerated beside it and
  the selection score decides between them.

Where several elements are wrong, the operations are combined across them. The
product grows quickly, so it is capped at 5000 combinations: the modes that
displace most atoms are dropped first, and reflection is never dropped.

Each candidate is then relaxed inside the receptor, which is held fixed: a
restrained MMFF94 minimisation with a soft repulsive wall against protein heavy
atoms. The candidates are scored on a Vinardo-type pocket term, the ligand's
internal strain, how far the pose has moved from the prediction, and how many
atoms the repair displaced. The best-scoring candidate is written out.

TariqPSR also reports a repair cost: the score of the repaired pose minus the
score of the model's own pose, relaxed the same way. It measures how much worse
the correct stereoisomer fits the pocket than the incorrect one the model
produced. A large cost means the pocket does not accommodate the molecule that
was actually requested, which is a reason to treat the prediction as unreliable
rather than simply repaired.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/Alshahrimo3/TariqPSR.git
cd TariqPSR
pip install -r requirements.txt
```

That installs RDKit, NumPy and SciPy. Nothing else is needed for ligand repair.

The optional protein-protein clash relief in `tariqpsr_core.py` additionally needs
OpenMM and PDBFixer, which are most easily installed with conda:

```bash
conda install -c conda-forge openmm pdbfixer
```

## Use

```bash
python tariqpsr.py \
  --pred    predicted_ligand.sdf \
  --smiles  "<the SMILES you gave the model>" \
  --protein predicted_protein.pdb \
  --out     repaired.sdf \
  --report  report.json
```

It writes the repaired ligand to `--out` and prints a one-line JSON report:

```json
{"wrong_before": 1, "wrong_after": 0, "chosen": ["swap(19,22)"],
 "n_candidates": 4, "repair_cost": 59.54, "runtime_s": 3.05}
```

| field | meaning |
|---|---|
| `wrong_before` / `wrong_after` | stereo elements disagreeing with the SMILES, before and after |
| `chosen` | the repair mode(s) selected |
| `n_candidates` | mode combinations enumerated |
| `repair_cost` | score of the repaired pose minus the model's own pose; large = unreliable prediction |

### Try it

A real AlphaFold 3 prediction of PDB 8chp is included. Its sulfoxide sulfur is
predicted with the wrong configuration. That sulfur carries three heavy
substituents and a lone pair, so reflection does not apply to it and the
repair has to exchange two of the three real substituents.

```bash
python tariqpsr.py \
  --pred    examples/8chp_af3_ligand.sdf \
  --smiles  "$(cat examples/8chp_smiles.txt)" \
  --protein examples/8chp_af3_protein.pdb \
  --out     8chp_repaired.sdf
```

Expected output. One error is found and repaired by exchanging two substituents:

```json
{"wrong_before": 1, "wrong_after": 0, "chosen": ["swap(19,22)"], ...}
```

`examples/8chp_experimental_ligand.sdf` is the crystallographic pose for comparison.

## Notes for users

**Pass `--protein`.** The pocket is what distinguishes one geometrically valid
repair from another. Without it the search still runs and still returns a
stereochemically correct ligand, but the choice between candidate modes is made
on ligand-internal terms alone and may differ. In the 8chp example above,
omitting `--protein` selects `swap(21,22)` instead of `swap(19,22)`.

**The SMILES must carry the stereochemistry you want.** TariqPSR compares the
pose against the SMILES. A SMILES with no `@`/`@@` or `/`...`\` specifies nothing
to check, so the run reports `wrong_before: 0` and changes nothing. This is
correct behaviour, not a failure. Give the same stereo-annotated SMILES you
gave the prediction.

**Give the same molecule.** If the SMILES describes a different molecule from the
pose, the run stops with a `ValueError` rather than reporting a false success.
This is enforced inside `repair()` and `polish_ligand()`, not only in the
command-line interface, so it holds for library callers as well. The test is a
graph isomorphism on the heavy-atom skeleton: a subgraph match alone would let a
small SMILES such as `CCO` pass inside a large ligand.

**A `--protein` that yields no pocket is rejected.** If no protein heavy atom
lies within 12 Å of the ligand centre, the run stops. Otherwise the pocket term
would be silently zero and the result would be ligand-internal repair wearing the
name of pocket-guided repair. The usual causes are the wrong receptor file, a
single chain extracted without the one that forms the site, or a model in a
different coordinate frame from the ligand. Note that a *wrong but overlapping*
receptor cannot be detected this way and you need to check that the pair belongs together.

**`mode_filter` can still return `reembed`.** If the requested mode cannot repair
an element, the anchored re-embedding fallback is used. The `chosen` field always
names what was actually applied, so check it rather than assuming the filter was
honoured. A filter matching no mode name at all is rejected as a typo.

**The command line exits non-zero if errors remain** (`wrong_after > 0`), so a
loop over many predictions will not treat a failed repair as a success.

**N-H centres are excluded by design.** Protonated amines invert freely in
solution, so their apparent handedness is not a prediction error.

**Reflection is the safe default mode.** Across the 874-prediction benchmark,
reflection (n = 246) moved poses by a median of 0.05 Å and never by more than
2 Å. Substituent exchange (`swap`) accounted for every pose that moved more than
2 Å. If pose preservation matters more to you than repairing every error, the
library supports restricting the search:

```python
from tariqpsr import repair
result = repair(pred_mol, smiles, pocket, mode_filter="reflect")
```

## Library use

```python
from rdkit import Chem
import tariqpsr

pred   = Chem.MolFromMolFile("predicted_ligand.sdf", removeHs=False)
pocket = tariqpsr.TypedPocket.from_pdb("protein.pdb",
                                       pred.GetConformer().GetPositions().mean(0))
r = tariqpsr.repair(pred, "<SMILES>", pocket)

print(r.n_wrong_before, "->", r.n_wrong_after, r.chosen, r.repair_cost)
Chem.MolToMolFile(r.mol, "repaired.sdf")
```

`tariqpsr.Weights` exposes the selection weights. The defaults were fixed on the
development targets (thrombin, HIF-2α) and never tuned on the test targets.

## Files

| file | purpose |
|---|---|
| `tariqpsr.py` | the method and its command-line interface |
| `tariqpsr_core.py` | shared geometry, pocket model and restrained refinement; also a standalone protein clash-relief tool |
| `examples/` | a real AlphaFold 3 prediction with a stereochemical error |
| `tests/test_tariqpsr.py` | checks the example reproduces the published repair |

## Tests

```bash
python tests/test_tariqpsr.py
```

## Citing

If you use TariqPSR, please cite the paper (see `CITATION.cff`).

## Licence

MIT. See `LICENSE`.
