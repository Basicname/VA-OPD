"""Audit paper-reported Table 1 records using only the Python standard library."""
import csv
import math
import re
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ('vstar', 'hr4k', 'hr8k', 'zoom', 'mmstar', 'cvbench', 'mmvp', 'pope')

def verify():
    with (ROOT / 'evidence/results/core_benchmarks.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 14 or len({(r['scale'], r['method']) for r in rows}) != 14:
        raise ValueError('Expected 14 distinct scale/method rows.')
    source_rows = []
    scale = None
    for line in (ROOT / 'evidence/results/table1.tex').read_text(encoding='utf8').splitlines():
        if '4B models' in line:
            scale = '4B'
        if '9B models' in line:
            scale = '9B'
        if scale and line.count('&') == 9 and not line.startswith(r'\textbf{Method}'):
            cells = [re.sub(r'\\textbf\{([^}]+)\}', r'\1', x).strip() for x in line.split('&')]
            cells[-1] = cells[-1].rstrip('\\ ').strip()
            try:
                values = [float(v) for v in cells[1:]]
            except ValueError:
                continue
            source_rows.append((scale, cells[0], values))
    if len(source_rows) != len(rows):
        raise ValueError('Source table row count differs from CSV.')
    for row, (scale, method, source) in zip(rows, source_rows):
        values = [float(row[k]) for k in (*BENCHMARKS, 'average')]
        if (row['scale'], row['method']) != (scale, method) or values != source:
            raise ValueError(f'Transcription differs for {scale}/{method}.')
        if any(not 0 <= v <= 100 for v in values):
            raise ValueError(f'Out-of-range percentage in {scale}/{method}.')
        if abs(fmean(values[:8]) - values[8]) > 0.011:
            raise ValueError(f'Average differs beyond rounding tolerance for {scale}/{method}.')
    for scale in ('4B', '9B'):
        subset = {r['method']: r for r in rows if r['scale'] == scale}
        baseline = float(subset['Vision-OPD']['average'])
        trained = float(subset['VA-OPD']['average'])
        print(f'{scale}: Vision-OPD {baseline:.2f}; VA-OPD {trained:.2f}; displayed gain {trained-baseline:+.2f}')
    print('PASS: 14 paper-reported rows, exact transcription and eight-benchmark averages.')
    return len(rows)

def verify_training():
    root = ROOT / 'evidence/training'
    with (root / 'observations.csv').open(encoding='utf8', newline='') as f:
        observations = list(csv.DictReader(f))
    with (root / 'per_step.csv').open(encoding='utf8', newline='') as f:
        selected = list(csv.DictReader(f))
    if len(observations) != 132 or len(selected) != 130:
        raise ValueError('Expected 132 original observations and 130 selected scale/step rows.')
    last = {}
    for row in observations:
        if not all(math.isfinite(float(row[k])) and float(row[k]) >= 0 for k in ('vopd_loss', 'grad_norm')):
            raise ValueError('Invalid scalar training metric.')
        last[(row['scale'], int(row['step']))] = row
    if len(last) != 130:
        raise ValueError('Unexpected number of distinct training steps.')
    for row in selected:
        if last[(row['scale'], int(row['step']))] != row:
            raise ValueError('Selected record is not the last logged occurrence.')
    for scale in ('4B', '9B'):
        if sorted(int(row['step']) for row in selected if row['scale'] == scale) != list(range(1, 66)):
            raise ValueError('Expected steps 1 through 65 at each model scale.')
    print('PASS: 4B/9B original training metrics, steps 1-65; repeated observations retained.')

if __name__ == '__main__':
    verify()
    verify_training()
