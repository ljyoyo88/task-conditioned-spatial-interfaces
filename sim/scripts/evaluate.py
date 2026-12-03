"""Evaluation entry point for the main results table (T1).

  table    aggregate episode outcomes into T1 (default: the saved thesis episodes)
             python scripts/evaluate.py table
  rollout  run a BC checkpoint on the 12 seen cells and write episode rows in the same format
             python scripts/evaluate.py rollout --arm SG --seed 17 --checkpoint runs/bc/SG_seed17/final.pt \\
                 --out runs/eval/bc_SG_seed17.csv
             python scripts/evaluate.py table --episodes runs/eval/*.csv

T1 lists clean-success counts per model, arm and training seed on the seen
configurations (nominal) and, for BC, on held-out physical perturbations.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ARM_NAMES = {'S': 'Base', 'SG': 'Aug', 'SGshuffle': 'Aug-mismatched'}  # code name -> thesis name
ARM_ORDER = ['Base', 'Aug', 'Aug-mismatched', 'Raw']
FIELDS = ['model', 'arm', 'seed', 'suite', 'state_id', 'condition', 'target', 'clean_success', 'steps']


def read_episodes(paths):
    rows = []
    for path in paths:
        with open(path, newline='') as f:
            rows.extend(csv.DictReader(f))
    return rows


def t1_table(rows):
    """{(model, suite, arm): {seed: [successes, trials]}} plus the pooled 'all' entry."""
    table = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in rows:
        for seed in (r['seed'], 'all'):
            cell = table[(r['model'], r['suite'], r['arm'])][seed]
            cell[0] += int(r['clean_success'])
            cell[1] += 1
    return table


def format_table(table):
    seeds = sorted({s for v in table.values() for s in v if s != 'all'})
    lines = ['| Model | Suite | Input arm | ' + ' | '.join(f'Seed {s}' for s in seeds) + ' | Pooled | Clean success |',
             '|' + '---|' * (len(seeds) + 5)]
    key = lambda k: (k[0] != 'SmolVLA', k[1] != 'nominal', ARM_ORDER.index(k[2]) if k[2] in ARM_ORDER else 9)
    for (model, suite, arm) in sorted(table, key=key):
        cells = table[(model, suite, arm)]
        k, n = cells['all']
        note = ' (code not included)' if arm == 'Raw' else ''
        per_seed = ' | '.join(f'{cells[s][0]}/{cells[s][1]}' if s in cells else '-' for s in seeds)
        lines.append(f'| {model} | {suite} | {arm}{note} | {per_seed} | {k}/{n} | {100*k/n:.1f}% |')
    return '\n'.join(lines)


def rollout(args):
    from rank1_controlled.bc.rollout import BCPolicy, run_episode
    from rank1_controlled.bc.train import TrainingSet, configure
    from rank1_controlled.common import read_json
    from rank1_controlled.interfaces.arms import Conditioner
    sys.path.insert(0, str(ROOT/'scripts'))
    from train import load_config
    config = load_config(args.config)
    configure(1)
    manifest = read_json(config['data']/'manifest.json')
    native = read_json(config['native_normalization'])
    bank = TrainingSet(config['data'], native).donor_bank() if args.arm == 'SGshuffle' else None
    conditioner = Conditioner(args.arm, manifest['slot_normalization'], native, bank)
    policy = BCPolicy(args.checkpoint, conditioner, native)
    configs = {k: read_json(config[k]) for k in ('scene', 'geometry', 'scoring')}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for case in manifest['seen_cases']:
            conditioner.set_donor(case['sgshuffle_donor'], case['target'])
            result = run_episode(manifest['seen_states'][case['state_id']], case['target'], policy, configs,
                                 config['evaluation']['max_steps'])
            condition = case['state_id'].split('_', 3)[3]
            writer.writerow({'model': 'BC', 'arm': ARM_NAMES[args.arm], 'seed': args.seed, 'suite': 'nominal',
                             'state_id': case['state_id'], 'condition': condition, 'target': case['target'],
                             'clean_success': int(result['clean_success']), 'steps': result['steps']})
            print(f"{case['state_id']} {case['target']}: {'clean' if result['clean_success'] else 'fail'} "
                  f"in {result['steps']} steps", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('table')
    a.add_argument('--episodes', nargs='+', default=[ROOT/'results/t1_episodes.csv'])
    a = sub.add_parser('rollout')
    a.add_argument('--config', default=ROOT/'configs/t1_bc.json')
    a.add_argument('--arm', choices=tuple(ARM_NAMES), required=True)
    a.add_argument('--seed', type=int, required=True, help='training seed of the checkpoint (for the table)')
    a.add_argument('--checkpoint', required=True)
    a.add_argument('--out', required=True)
    args = p.parse_args()
    if args.command == 'table':
        print(format_table(t1_table(read_episodes(args.episodes))))
    else:
        rollout(args)


if __name__ == '__main__':
    main()
