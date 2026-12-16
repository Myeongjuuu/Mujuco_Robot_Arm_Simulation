"""Dataset-free inference for the provided TorchScript action-chunking MLP."""
import json
from collections import deque
from pathlib import Path

import torch


class DrawerPolicy:
    def __init__(self, checkpoint: Path, device: str = 'auto'):
        self.device = torch.device(
            ('cuda' if torch.cuda.is_available() else 'cpu') if device == 'auto' else device
        )
        config = json.loads((checkpoint / 'config.json').read_text(encoding='utf-8'))
        self.chunk_size = config['chunk_size']
        self.action_steps = config['n_action_steps']
        self.action_dim = config['output_features']['action']['shape'][0]
        self.model = torch.jit.load(str(checkpoint / 'model_jit.pt'), map_location=self.device).eval()
        raw = json.loads((checkpoint / 'normalization.json').read_text(encoding='utf-8'))
        self.stats = {
            group: {key: {name: (value if name == 'mode' else torch.tensor(value, dtype=torch.float32, device=self.device))
                          for name, value in entry.items()} for key, entry in entries.items()}
            for group, entries in raw.items()
        }
        self.reset()

    def reset(self):
        self.actions = deque()

    @staticmethod
    def normalize(value, stats, inverse=False):
        mode = stats['mode']
        if mode == 'IDENTITY':
            return value
        if mode == 'MEAN_STD':
            return value * stats['std'] + stats['mean'] if inverse else (value - stats['mean']) / (stats['std'] + 1e-8)
        if mode == 'MIN_MAX':
            return ((value + 1) / 2 * (stats['max'] - stats['min']) + stats['min']) if inverse else ((value - stats['min']) / (stats['max'] - stats['min'] + 1e-8) * 2 - 1)
        raise ValueError(f'Unsupported normalization: {mode}')

    @torch.inference_mode()
    def select_action(self, batch):
        if not self.actions:
            features = [self.normalize(batch[key].to(self.device), self.stats['inputs'][key])
                        for key in ('observation.state', 'observation.environment_state')]
            predictions = self.model(torch.cat(features, dim=-1)).reshape(-1, self.chunk_size, self.action_dim)
            actions = self.normalize(predictions[0, :self.action_steps], self.stats['outputs']['action'], inverse=True)
            self.actions.extend(actions)
        return self.actions.popleft()
