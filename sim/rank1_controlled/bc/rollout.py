"""Closed-loop BC evaluation in the simulator, scored with the clean-success criterion.

The policy predicts 10 actions from the current SG inputs, executes all ten, then
replans (20 Hz control, 700-step cap). An episode ends at the first stable released
placement of the requested object; ``clean_success`` additionally requires no task
violation (wrong-object lift, height/workspace violation, ...), see ``scoring.events``.
"""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import torch

from ..interfaces.slots import GeometryAdapter
from ..scene.layouts import scene_bddl
from ..scene.runtime import BarrierRuntime, SubstepMonitor
from ..scoring.base import advance
from ..scoring.events import PlacementScorer
from ..scoring.measurements import Measurements
from .model import SlotTransformer


class BCPolicy:
    def __init__(self, checkpoint, conditioner, native):
        state = torch.load(checkpoint, weights_only=True, map_location='cpu')
        self.model = SlotTransformer()
        self.model.load_state_dict(state['model'], strict=True)
        self.model.eval()
        self.conditioner = conditioner
        self.mean = np.asarray(native['action_mean'], np.float32)
        self.std = np.asarray(native['action_std'], np.float32)

    @torch.inference_mode()
    def predict(self, inputs):
        packed = self.conditioner.pack(inputs)
        y = self.model(torch.from_numpy(packed['slots'])[None], torch.from_numpy(packed['state32'])[None])[0].numpy()
        return np.clip(y*self.std+self.mean, -1., 1.).astype(np.float64)


def run_episode(initial, target, policy, configs, max_steps=700):
    """Roll out ``policy`` from one saved initial state.

    ``initial``: dict with ``sim_state`` (array), ``boxes`` (barrier pieces) and ``reset_seed``.
    ``configs``: dict with the ``scene``, ``geometry`` and ``scoring`` configurations.
    """
    env = monitor = None
    with tempfile.TemporaryDirectory() as temp:
        bddl = Path(temp)/'scene.bddl'
        bddl.write_text(scene_bddl())
        try:
            env = BarrierRuntime(bddl, configs['scene']['runtime'], initial['boxes'], render=False)
            env.restore(np.asarray(initial['sim_state'], np.float64), initial['reset_seed'])
            snapshot = {**env.snapshot(), 'fixtures': env.boxes()}
            measure = Measurements(env, snapshot, configs['scoring'])
            scorer = PlacementScorer(target, measure.frame(), configs['scoring'])
            monitor = SubstepMonitor(env, target, configs['geometry'])
            adapter = GeometryAdapter(snapshot, target)
            status, steps, queue = 'TIMEOUT', 0, np.empty((0, 7))
            for t in range(max_steps):
                if len(queue) == 0:
                    queue = policy.predict(adapter.from_runtime(env))
                action, queue = queue[0].copy(), queue[1:]
                monitor.control_step = t+1
                advance(env, action)
                steps = t+1
                monitor.sample()
                event = scorer.update(steps, measure.frame())
                if event['released_success']:
                    status = 'RELEASED'
                    break
            score = scorer.result(monitor.result())
            return {'target': target, 'status': status, 'steps': steps, 'clean_success': bool(score['clean_success']),
                    'failure_reasons': score.get('clean_failure_reasons', [])}
        finally:
            if monitor is not None:
                monitor.close()
            if env is not None:
                env.close()
