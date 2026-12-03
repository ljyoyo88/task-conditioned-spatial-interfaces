"""Scene and dataset generation.

  pool     propose and settle candidate layouts, select train/validation/test families
  collect  run the scripted teacher on the selected training (and donor) cells
  arrays   convert collected clean demonstrations into policy training arrays

Example (small run):
  python scripts/generate_data.py pool --out runs/pool
  python scripts/generate_data.py collect --pool runs/pool --out runs/demos --limit-families 2
  python scripts/generate_data.py arrays --demos runs/demos --out runs/train_arrays
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rank1_controlled.common import read_json  # noqa: E402
from rank1_controlled.dataset.collect import collect  # noqa: E402
from rank1_controlled.dataset.materialize import build_pool  # noqa: E402
from rank1_controlled.dataset.training_arrays import build  # noqa: E402


def arrays(demos, out, native):
    """All clean training demonstrations of a collection run, keyed e000, e001, ..."""
    demos = Path(demos)
    summary = read_json(demos/'summary.json')
    episodes = []
    for i, result in enumerate(sorted(summary['positive_demonstrations'])):
        row = read_json(demos/result)
        folder = (demos/result).parent
        episodes.append({'key': f'e{i:03d}', 'trajectory': folder/'trajectory.h5',
                         'snapshot': folder/'initial_snapshot.json', 'target': row['target_scorer_only'],
                         'family': row['family_id'], 'state_id': row['state_id'],
                         'condition': row['condition_evaluator_only'], 'prompt': row['prompt']})
    rows, _ = build(episodes, read_json(native), out)
    print(f'{len(rows)} demonstrations, {sum(r["anchors"] for r in rows)} anchors -> {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('pool')
    a.add_argument('--config', default=ROOT/'configs/collection.json')
    a.add_argument('--development', default=ROOT/'configs/development_families.json')
    a.add_argument('--out', required=True)
    a.add_argument('--workers', type=int, default=4)
    a = sub.add_parser('collect')
    a.add_argument('--pool', required=True)
    a.add_argument('--config', default=ROOT/'configs/collection.json')
    a.add_argument('--out', required=True)
    a.add_argument('--workers', type=int, default=4)
    a.add_argument('--limit-families', type=int)
    a = sub.add_parser('arrays')
    a.add_argument('--demos', required=True)
    a.add_argument('--native', default=ROOT/'configs/native_normalization.json')
    a.add_argument('--out', required=True)
    args = p.parse_args()
    if args.command == 'pool':
        selection = build_pool(args.config, args.development, args.out, args.workers)
        print(f"{len(selection['families'])} families selected -> {args.out}/selection.json")
    elif args.command == 'collect':
        s = collect(args.pool, args.out, args.config, args.workers, args.limit_families)
        print(f"{s['positive_cells']}/{s['required_cells']} training cells with a clean demonstration")
    else:
        arrays(args.demos, args.out, args.native)


if __name__ == '__main__':
    main()
