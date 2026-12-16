"""Download demonstrations for the optional preprocessing/training notebooks."""
from pathlib import Path

def main():
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    root = Path(__file__).resolve().parent / 'dataset' / 'demo_data'
    LeRobotDataset('Jeongeun/deep_learning_2025', root=root)
    print('Demonstrations downloaded to dataset/demo_data')

if __name__ == '__main__':
    main()
