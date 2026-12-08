"""Export scalar metrics from original VA-OPD console logs without private log text."""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

NUMBER = r'([0-9.eE+-]+)'

def read_metrics(path, scale):
    occurrences = Counter()
    rows = []
    for line_number, line in enumerate(path.read_text(encoding='utf8', errors='replace').splitlines(), 1):
        step = re.search(r'training/global_step:(\d+)', line)
        loss = re.search(r'actor/vopd_loss:' + NUMBER, line)
        grad = re.search(r'actor/grad_norm:' + NUMBER, line)
        if step and loss and grad:
            step = int(step[1])
            occurrences[step] += 1
            rows.append(dict(scale=scale, step=step, occurrence=occurrences[step],
                             vopd_loss=loss[1], grad_norm=grad[1], source_line=line_number))
    return rows, {str(k): v for k, v in occurrences.items() if v > 1}

def export(log4b, log9b, output):
    output.mkdir(parents=True, exist_ok=True)
    observations = []
    sources = {}
    for scale, path in [('4B', log4b), ('9B', log9b)]:
        rows, duplicates = read_metrics(path, scale)
        observations.extend(rows)
        sources[scale] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              bytes=path.stat().st_size, metric_records=len(rows),
                              duplicate_steps=duplicates)
    selected = {}
    for row in observations:
        selected[(row['scale'], row['step'])] = row
    fields = ['scale', 'step', 'occurrence', 'vopd_loss', 'grad_norm', 'source_line']
    for name, rows in [('observations.csv', observations),
                       ('per_step.csv', sorted(selected.values(), key=lambda r: (r['scale'], r['step'])))]:
        with (output / name).open('w', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    record = dict(sources=sources,
                  selection='Last occurrence for each scale/step; all observations retained separately.',
                  metric_assignment='Step, loss and gradient norm are read from the same console-metric line.')
    (output / 'provenance.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf8')
    return len(observations), len(selected)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log-4b', type=Path, required=True)
    parser.add_argument('--log-9b', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('evidence/training'))
    args = parser.parse_args()
    print('Exported observations and selected steps:', export(args.log_4b, args.log_9b, args.output))
