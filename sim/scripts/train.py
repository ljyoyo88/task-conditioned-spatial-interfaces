"""Train BC policies for the S / SG / SGshuffle arms.

  python scripts/train.py --config configs/t1_bc.json                  # all arms x seeds (~2 min per model on CPU)
  python scripts/train.py --config configs/t1_bc.json --arm SG --seed 17

Checkpoints are written to <out>/<arm>_seed<seed>/final.pt. SmolVLA training uses the
as-executed packages under rank1_controlled/smolvla (GPU; see README).
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rank1_controlled.bc.train import configure, train  # noqa: E402
from rank1_controlled.common import read_json  # noqa: E402


def load_config(path):
    """Read a run config; its file paths are relative to the repository root."""
    config = read_json(path)
    for key in ('data', 'native_normalization', 'scene', 'geometry', 'scoring'):
        config[key] = ROOT/config[key]
    return config


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=ROOT/'configs/t1_bc.json')
    p.add_argument('--arm', choices=('S', 'SG', 'SGshuffle'), help='default: every arm in the config')
    p.add_argument('--seed', type=int, help='default: every seed in the config')
    p.add_argument('--out', default=ROOT/'runs/bc')
    args = p.parse_args()
    config = load_config(args.config)
    configure(config['training']['threads'])
    for arm in [args.arm] if args.arm else config['arms']:
        for seed in [args.seed] if args.seed is not None else config['seeds']:
            train(config, arm, seed, Path(args.out)/f'{arm}_seed{seed}')


if __name__ == '__main__':
    main()
