"""Self-contained checks for TariqPSR.

    python tests/test_tariqpsr.py

Exits non-zero if any check fails.
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EX = os.path.join(ROOT, 'examples')
TARIQPSR = os.path.join(ROOT, 'tariqpsr.py')
SMILES = open(os.path.join(EX, '8chp_smiles.txt')).read().strip()
LIG = os.path.join(EX, '8chp_af3_ligand.sdf')
PRO = os.path.join(EX, '8chp_af3_protein.pdb')
OUT = os.path.join(HERE, '_out.sdf')

failures = []


def run(*args):
    return subprocess.run([sys.executable, TARIQPSR] + list(args),
                          capture_output=True, text=True, timeout=900)


def check(name, cond, detail=''):
    print('%-4s %s%s' % ('ok' if cond else 'FAIL', name, '  ' + detail if detail and not cond else ''))
    if not cond:
        failures.append(name)


def main():
    print('TariqPSR tests\n')

    # 1. the documented example reproduces the published repair
    p = run('--pred', LIG, '--smiles', SMILES, '--protein', PRO, '--out', OUT)
    check('example runs', p.returncode == 0, p.stderr.strip()[-300:])
    if p.returncode == 0:
        r = json.loads(p.stdout.strip().splitlines()[-1])
        check('one error detected', r['wrong_before'] == 1, str(r))
        check('error repaired', r['wrong_after'] == 0, str(r))
        check('mode is swap(19,22)', r['chosen'] == ['swap(19,22)'], str(r['chosen']))
        check('output written', os.path.isfile(OUT) and os.path.getsize(OUT) > 0)

    # 2. a repaired ligand is reported as already correct (idempotent)
    if os.path.isfile(OUT):
        p = run('--pred', OUT, '--smiles', SMILES, '--protein', PRO, '--out', OUT + '.2')
        ok = p.returncode == 0 and json.loads(p.stdout.strip().splitlines()[-1])['wrong_before'] == 0
        check('repaired pose needs no repair', ok, p.stdout.strip()[-200:])

    # 3. it runs without a protein
    p = run('--pred', LIG, '--smiles', SMILES, '--out', OUT + '.3')
    ok = p.returncode == 0 and json.loads(p.stdout.strip().splitlines()[-1])['wrong_after'] == 0
    check('runs without --protein', ok, p.stderr.strip()[-200:])

    # 4. input validation gives clear errors, not tracebacks
    for name, args, want in (
        ('rejects a mismatched SMILES', ('--pred', LIG, '--smiles', 'CCO', '--out', OUT + '.x'),
         'does not describe the same molecule'),
        ('rejects an unparseable SMILES', ('--pred', LIG, '--smiles', 'C[C@H](', '--out', OUT + '.x'),
         'could not be parsed'),
        ('rejects a missing --pred', ('--pred', 'no_such.sdf', '--smiles', SMILES, '--out', OUT + '.x'),
         'not found'),
    ):
        p = run(*args)
        check(name, p.returncode == 2 and want in p.stderr and 'Traceback' not in p.stderr,
              p.stderr.strip()[-200:])

    # 5. the library refuses a mismatched reference too, not just the CLI.
    #    A CLI-only guard leaves anyone calling repair() directly unprotected.
    sys.path.insert(0, ROOT)
    from rdkit import Chem
    import tariqpsr
    import tariqpsr_core

    pred = Chem.MolFromMolFile(LIG, removeHs=False)

    for label, fn in (('tariqpsr.repair', lambda: tariqpsr.repair(pred, 'CCO')),
                      ('tariqpsr_core.polish_ligand', lambda: tariqpsr_core.polish_ligand(pred, 'CCO'))):
        try:
            fn()
            check('%s rejects a mismatched reference' % label, False,
                  'returned a result instead of raising')
        except ValueError:
            check('%s rejects a mismatched reference' % label, True)

    check('same_molecule accepts the real pair',
          tariqpsr_core.same_molecule(pred, Chem.MolFromSmiles(SMILES)))
    check('same_molecule rejects a fragment',
          not tariqpsr_core.same_molecule(pred, Chem.MolFromSmiles('CCO')))

    # the library still repairs correctly
    r = tariqpsr.repair(pred, SMILES, tariqpsr.TypedPocket.from_pdb(
        PRO, pred.GetConformer().GetPositions().mean(0)))
    check('library reproduces swap(19,22)',
          r.n_wrong_before == 1 and r.n_wrong_after == 0 and r.chosen == ('swap(19,22)',),
          str((r.n_wrong_before, r.n_wrong_after, r.chosen)))

    # 6. an empty pocket must not pass silently: it would turn pocket-guided
    #    repair into ligand-internal repair with no indication.
    empty = os.path.join(HERE, '_empty.pdb')
    open(empty, 'w').write('REMARK no coordinates\nEND\n')
    try:
        tariqpsr.TypedPocket.from_pdb(empty, pred.GetConformer().GetPositions().mean(0))
        check('empty pocket rejected', False, 'built a pocket from a file with no atoms')
    except ValueError:
        check('empty pocket rejected', True)
    p6 = run('--pred', LIG, '--smiles', SMILES, '--protein', empty, '--out', OUT + '.x')
    check('CLI reports an empty pocket clearly',
          p6.returncode == 2 and 'no protein heavy atoms' in p6.stderr
          and 'Traceback' not in p6.stderr, p6.stderr.strip()[-150:])
    os.remove(empty)

    # 7. a mode_filter matching no mode name is a typo, not an empty search
    for mf in ('reflection', 'nonsense'):
        try:
            tariqpsr.repair(pred, SMILES, None, mode_filter=mf)
            check('mode_filter=%r rejected' % mf, False, 'silently matched nothing')
        except ValueError:
            check('mode_filter=%r rejected' % mf, True)
    try:
        tariqpsr.repair(pred, SMILES, None, mode_filter='reflect')
        check("mode_filter='reflect' accepted", True)
    except ValueError as e:
        check("mode_filter='reflect' accepted", False, str(e)[:120])

    for f in (OUT, OUT + '.2', OUT + '.3'):
        if os.path.isfile(f):
            os.remove(f)

    print()
    if failures:
        print('%d check(s) failed: %s' % (len(failures), ', '.join(failures)))
        return 1
    print('all checks passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
