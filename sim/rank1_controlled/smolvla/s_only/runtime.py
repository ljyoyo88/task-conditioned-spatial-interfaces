"""The exact probe-qualified StructuredFlow, with explicit numeric inference."""
from pathlib import Path
import hashlib
import numpy as np
import torch

from .core import read, sha, config
from ..sg_probe.runtime import Runtime, configure
from ..sg_probe.structured_flow import Condition
from .conditioning import prepare, ablate_slots


class Receiver(Runtime):
    def __init__(self, bundle, out, c, budget):
        # The 24 probe anchors are used ONLY for qualification. TrainingData is separate.
        super().__init__(bundle, out, c, budget)
        self.stats = read(Path(bundle)/'data/slot_normalization.json')
        self.calls = 0
        self.arrays['slots'] = ablate_slots(self.arrays['slots'])
        self.condition = Condition(self.arrays['slots'], self.arrays['state32'])

    def reset(self):
        self.calls = 0
        self.policy.reset()
        for processor in (self.pre, self.post):
            if hasattr(processor, 'reset'):
                processor.reset()

    def predict(self, inputs):
        packed = prepare(inputs, self.stats, self.contract)
        condition = Condition(torch.from_numpy(packed['slots'][None]).to(self.device),
                              torch.from_numpy(packed['state32'][None]).to(self.device))
        noise_seed = int(hashlib.sha256(f"{self.config['base_seed']}:{self.calls}".encode()).hexdigest()[:8], 16)
        self.calls += 1
        self.model.eval()
        devices = [self.device.index or 0] if self.device.type == 'cuda' else []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.random.default_generator.manual_seed(noise_seed)
            if devices:
                torch.cuda.default_generators[devices[0]].manual_seed(noise_seed)
            with self.amp():
                normalized = self.model.sample(condition)
            raw = self.raw_actions(normalized).detach().cpu().numpy()[0]
        if raw.shape != (10, 7) or not np.isfinite(raw).all():
            raise RuntimeError('Invalid S-only action chunk')
        command = np.clip(raw, -1., 1.)
        return command, {'noise_seed': noise_seed, 'raw_chunk': raw.tolist(),
                         'normalized_chunk': normalized.detach().cpu().float().numpy()[0].tolist(),
                         'slots': packed['slots'].tolist(), 'state32': packed['state32'].tolist(),
                         'clipped_channels': int((raw != command).sum())}

    def load_final(self, training):
        from safetensors.torch import load_file
        training = Path(training)
        result = read(training/'result.json')
        from .core import bindings
        if result.get('binding') != bindings(self.bundle):
            raise RuntimeError('Final weights must belong to this sealed S-only experiment')
        if result['status'] != 'COMPLETE' or result['updates'] != self.config['max_updates']:
            raise RuntimeError('Only the final complete-budget checkpoint may be evaluated')
        path = training/'final.safetensors'
        if sha(path) != result['checkpoint_sha256']:
            raise RuntimeError('Final checkpoint changed')
        self.model.load_state_dict(load_file(str(path)), strict=True)
        self.model.eval()
        self.reset()
