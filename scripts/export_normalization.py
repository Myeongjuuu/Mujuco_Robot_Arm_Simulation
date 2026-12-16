"""Export effective LeRobot normalization after training a replacement checkpoint."""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'ckpt/baseline_model')
    parser.add_argument('--dataset', type=Path, default=ROOT / 'dataset/transformed_data_notebook')
    args = parser.parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    from src.policies.baseline.configuration import BaselineConfig
    from src.policies.baseline.modeling import BaselinePolicy
    from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

    metadata = LeRobotDatasetMetadata('transformed_data', root=args.dataset)
    config = BaselineConfig.from_pretrained(str(args.checkpoint))
    # Normalizers are constructed from the saved feature/mode configuration.
    # No model forward pass or GPU allocation is needed for this export.
    config.device = 'cpu'
    policy = BaselinePolicy(config, dataset_stats=metadata.stats)
    exported = {'inputs': {}, 'outputs': {}}
    for group, normalizer in [('inputs', policy.normalize_inputs), ('outputs', policy.unnormalize_outputs)]:
        for key, feature in normalizer.features.items():
            mode = normalizer.norm_map.get(feature.type)
            mode = 'IDENTITY' if mode is None else mode.value
            entry = {'mode': mode}
            if mode != 'IDENTITY':
                buffer = getattr(normalizer, 'buffer_' + key.replace('.', '_'))
                entry.update({name: value.detach().cpu().tolist() for name, value in buffer.items()})
            exported[group][key] = entry
    destination = args.checkpoint / 'normalization.json'
    destination.write_text(json.dumps(exported, indent=2) + '\n', encoding='utf-8')
    print('Exported normalization.json')


if __name__ == '__main__':
    main()
