"""Real pinned receiver and processors. Imported only by explicit GPU execution."""
from contextlib import nullcontext
import importlib.metadata
import inspect
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch

from .common import PACKAGE, atomic_json, cpu, parameter_hash, read, sha
from .structured_flow import Condition, StructuredFlow


def configure():
    lock = read(PACKAGE/'runtime-lock.json')
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError('Use the pinned Python 3.12 runtime')
    for name, expected in lock['packages'].items():
        if importlib.metadata.version(name).split('+')[0] != expected:
            raise RuntimeError(f'Use {name}=={expected}; no implicit runtime migration')
    direct = read_direct_url()
    if direct.get('vcs_info', {}).get('commit_id') != lock['lerobot_commit']:
        raise RuntimeError('Installed LeRobot commit does not match the fixed source')
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('A CUDA GPU with BF16 support is required for this runner')
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python')
    if os.environ.get('HF_HUB_OFFLINE') != '1' or os.environ.get('TRANSFORMERS_OFFLINE') != '1':
        raise RuntimeError('Cache assets during setup, then execute fully offline')
    torch.cuda.set_device(0)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    return lock


def read_direct_url():
    import json
    return json.loads(importlib.metadata.distribution('lerobot').read_text('direct_url.json') or '{}')


class Runtime:
    device = torch.device('cuda:0')

    def __init__(self, bundle, out, config, budget):
        from huggingface_hub import snapshot_download
        from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.smolvla import modeling_smolvla, smolvlm_with_expert
        from lerobot.policies.common import flow_matching
        from lerobot.processor import normalize_processor
        from lerobot.policies.factory import make_pre_post_processors

        self.bundle, self.out, self.config, self.budget = Path(bundle), Path(out), config, budget
        lock = read(PACKAGE/'runtime-lock.json')
        self.make_mask = modeling_smolvla.make_att_2d_masks
        self.euler = flow_matching.euler_integrate
        modules = {'modeling_smolvla.py': modeling_smolvla, 'smolvlm_with_expert.py': smolvlm_with_expert,
                   'flow_matching.py': flow_matching, 'normalize_processor.py': normalize_processor}
        self.source_hashes = {}
        source_dir = self.out/'native_sources'
        source_dir.mkdir()
        for name, module in modules.items():
            path = Path(inspect.getfile(module))
            self.source_hashes[name] = sha(path)
            (source_dir/name).write_bytes(path.read_bytes())
        budget.check()
        base = Path(snapshot_download(config['checkpoint'], revision=config['checkpoint_revision'], local_files_only=True))
        backbone = lock['backbone']
        cached = Path(snapshot_download(backbone['repo'], revision=backbone['revision'], local_files_only=True))
        default = Path(snapshot_download(backbone['repo'], local_files_only=True))
        if cached.resolve() != default.resolve():
            raise RuntimeError('The native backbone/tokenizer main ref differs from the locked 002 revision')
        cfg = SmolVLAConfig.from_pretrained(str(base))
        cfg.chunk_size = cfg.n_action_steps = cfg.num_steps = 10
        cfg.freeze_vision_encoder = cfg.train_expert_only = cfg.train_state_proj = True
        cfg.device, cfg.use_amp, cfg.push_to_hub = 'cuda', False, False
        cfg.compile_model, cfg.use_cache = False, True
        cfg.rtc_config = None
        if cfg.adapt_to_pi_aloha or cfg.n_obs_steps != 1 or cfg.max_action_dim != 32 or cfg.max_state_dim != 32:
            raise RuntimeError('Unexpected checkpoint interface')
        if cfg.vlm_model_name != backbone['repo']:
            raise RuntimeError('Unexpected backbone')
        # This is always the original checkpoint. There is no fine-tuned/resume option.
        self.policy = SmolVLAPolicy.from_pretrained(str(base), config=cfg).to(self.device).float()
        self.policy.eval()
        self.flow = self.policy.model
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=str(base),
            preprocessor_overrides={'device_processor': {'device': 'cuda'}})
        self.policy.reset()
        for processor in (self.pre, self.post):
            if hasattr(processor, 'reset'):
                processor.reset()
        self.model = None  # Noise banks must be saved before initializing the new encoder.
        self.contract = read(self.bundle/'data/input_contract.json')
        with np.load(self.bundle/'data/tiny_batch.npz', allow_pickle=False) as data:
            self.arrays = {k: torch.from_numpy(data[k].copy()).to(self.device) for k in data.files}
        self.condition = Condition(self.arrays['slots'], self.arrays['state32'])
        self.actions, self.pads = self.arrays['action32'], self.arrays['action_is_pad']
        self.metadata = read(self.bundle/'data/cells.json')
        self.cells = self.metadata['cells']
        self.donors = torch.tensor(self.metadata['donor_indices'], device=self.device)
        self.native_inputs = self.process_native()
        if len(self.actions) != 24 or tuple(self.actions.shape) != (24, 10, 32):
            raise RuntimeError('The fixed 24-anchor batch changed')
        atomic_json(self.out/'environment.json', {'packages': lock['packages'], 'lerobot': read_direct_url(),
            'device': torch.cuda.get_device_name(0), 'device_memory_bytes': torch.cuda.get_device_properties(0).total_memory,
            'torch_cuda': torch.version.cuda, 'native_sources': self.source_hashes,
            'checkpoint': config['checkpoint'], 'checkpoint_revision': base.name,
            'checkpoint_files': {p.name: sha(p) for p in base.iterdir() if p.is_file()},
            'backbone': backbone, 'effective_model_config': {name: getattr(cfg, name) for name in (
                'chunk_size', 'n_action_steps', 'num_steps', 'freeze_vision_encoder', 'train_expert_only',
                'train_state_proj', 'device', 'use_amp', 'compile_model', 'use_cache', 'max_action_dim', 'max_state_dim')}})
        budget.check()

    def initialize_encoder(self):
        cpu_rng, cuda_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state(self.device).clone()
        self.model = StructuredFlow(self.flow, make_att_2d_masks=self.make_mask,
                                   euler_integrate=self.euler, encoder_seed=self.config['encoder_seed'])
        if not torch.equal(cpu_rng, torch.get_rng_state()) or not torch.equal(cuda_rng, torch.cuda.get_rng_state(self.device)):
            raise RuntimeError('Encoder initialization changed a native policy RNG stream')
        self.model.eval()
        named = dict(self.model.named_parameters())
        # Pretrained models may legitimately tie embedding weights. Check the new
        # registration boundary rather than rejecting aliases already in the VLM.
        registrations = [n for n, module in self.model.named_modules(remove_duplicate=False)
                         if module is self.flow.state_proj]
        if registrations != ['flow.state_proj']:
            raise RuntimeError('Duplicate state projection registration')
        if any(p.requires_grad for p in self.flow.vlm_with_expert.vlm.parameters()):
            raise RuntimeError('VLM parameters must be frozen while retaining prefix input gradients')
        expected = ('slot_encoder.', 'roles.', 'flow.state_proj.', 'flow.action_in_proj.',
                    'flow.action_out_proj.', 'flow.action_time_mlp_in.', 'flow.action_time_mlp_out.',
                    'flow.vlm_with_expert.lm_expert.')
        for name, p in named.items():
            if p.requires_grad != name.startswith(expected):
                raise RuntimeError(f'Unexpected trainability: {name}')
        atomic_json(self.out/'trainability.json', {n: {'shape': list(p.shape), 'requires_grad': p.requires_grad}
                                                  for n, p in named.items()})

    def process_native(self):
        with np.load(self.bundle/'data/native_batch.npz', allow_pickle=False) as saved:
            raw = {k: saved[k].copy() for k in saved.files}
        batch = {'observation.state': torch.from_numpy(raw['state']), 'task': self.metadata['prompts'],
                 'action': torch.from_numpy(raw['action']), 'action_is_pad': torch.from_numpy(raw['action_is_pad'])}
        for key, name in zip(('observation.images.image', 'observation.images.image2'),
                             ('agentview_image', 'robot0_eye_in_hand_image')):
            batch[key] = torch.from_numpy(np.ascontiguousarray(raw[name][:, ::-1, ::-1, :])).permute(0, 3, 1, 2).float()/255.
        batch = self.pre(batch)
        if batch['observation.state'].shape[-1] != 8:
            raise RuntimeError('Native processor must normalize all eight real proprio channels')
        self.processed_state = self.policy.prepare_state(batch)
        self.processed_actions = self.policy.prepare_action(batch)
        self.processed_pads = batch['action_is_pad']
        images, masks = self.policy.prepare_images(batch)
        return (images, masks, batch['observation.language.tokens'],
                batch['observation.language.attention_mask'], self.processed_state)

    def amp(self, precision='bf16'):
        return torch.autocast('cuda', dtype=torch.bfloat16) if precision == 'bf16' else nullcontext()

    def native_prefix(self, indices):
        images, masks, tokens, language_mask, state = self.native_inputs
        return self.flow.embed_prefix([v[indices] for v in images], [v[indices] for v in masks],
                                      tokens[indices], language_mask[indices], state=state[indices])

    def raw_actions(self, normalized):
        return self.post(normalized[..., :7].float()).to(self.device)

    def frozen_named(self):
        return [(n, p) for n, p in self.model.named_parameters() if not p.requires_grad]

    def frozen_hash(self):
        return parameter_hash(self.frozen_named())

    def synchronize(self):
        torch.cuda.synchronize(self.device)
