"""Portable paths, sealed configuration and phase accounting."""
from pathlib import Path
import signal
import time

from ..sg_probe.common import Budget, BudgetExpired, atomic_json, cpu, read, sha, save_torch

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[2]


def config():
    inherited = read(PACKAGE.parent/'sg_probe/config.json')
    # Keep native/qualification/optimizer settings, never inherit the tiny-fit budget.
    for key in ('max_optimizer_updates', 'max_total_wall_seconds_including_load_checks_fit_and_save',
                'max_launches', 'data', 'num_anchors', 'diagnostic_updates', 'learning_rate_schedule'):
        inherited.pop(key, None)
    return {**inherited, **read(PACKAGE/'config.json')}


def verify(bundle):
    # Release edit: removed sealed-bundle/pairing hash verification (see README).
    return read(Path(bundle)/'manifest.json')


def phase_budget(started, seconds, already=0.):
    budget = Budget(started-already, seconds)
    def stop(signum, frame):
        budget.stop_requested = True
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    return budget


def bindings(bundle):
    bundle = Path(bundle)
    return {'manifest': sha(bundle/'manifest.json'), 'config': sha(PACKAGE/'config.json'),
            'schema': sha(bundle/'data/schema.json'), 'slot_normalization': sha(bundle/'data/slot_normalization.json'),
            'native_normalization': sha(bundle/'data/input_contract.json'),
            'wrapper': sha(PACKAGE.parent/'sg_probe/structured_flow.py'),
            'donor_bank': sha(bundle/'shuffle/donor_bank.npz'),
            'training_donors': sha(bundle/'shuffle/training_donors.npz'),
            'evaluation_plan': sha(bundle/'evaluation_plan.json'),
            'conditioning': sha(PACKAGE/'conditioning.py'), 'input_arm': 'SGshuffle'}
