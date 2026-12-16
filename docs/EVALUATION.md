# Evaluation / 평가 방법

[English README](../README.md) · [한국어 README](../README.ko.md)

## Protocol

- Recorded on December 16, 2026 in Ubuntu 22.04 / WSL, Python 3.11, PyTorch 2.6.0+cu124, MuJoCo 3.2.1, CUDA inference.
- Task configuration: `configs/train2.json`; robot joint actions and joint-position observations.
- `--seed` selects the initial object placement. Successive episodes increment it; the policy action queue is reset between episodes.
- Control interval: 0.05 s (20 Hz). Each command is followed by 25 physics steps at a 0.002 s timestep.
- Up to 600 control steps (30 simulated seconds). Continue policy execution until full closure and target placement have held for one second.
- A complete success requires (1) drawer opening observed, (2) target site entering the top drawer region after opening, (3) the original final condition, and (4) the top drawer joint at or beyond −0.001 m for one continuous second while the final condition remains true. The original checker alone accepts a 5 cm remaining opening; it is insufficient for the new recording completion criterion.
- Placement is the existing environment's site-in-region test, not an independent contact/grasp-quality metric. Stability beyond the one-second completion hold is not measured.

## Reproduce the published clip

From the repository root:

```bash
python scripts/evaluate.py --episodes 1 --seed 0 --device cpu --record results/demo.mp4 --gif results/demo.gif
```

The included checkpoint uses `configs/train2.json`. `demo-result.json` records the execution used to generate the published GIF/MP4; `cpu-smoke-test.json` records a CPU execution check. Output reports include the selected seed, stage flags, simulated duration, step count, and runtime versions. The clip is one successful example; other initial states may behave differently. The recorded seed-0 rollout ends at 10.55 simulated seconds with zero remaining opening and a one-second closed hold. These stricter checks are configurable with `--close-tolerance` (metres, default `0.001`) and `--hold-seconds` (default `1.0`).

## Inference packaging

The executable TorchScript model and trained weights are retained. Optional TorchScript debug-source records were removed because they contained machine-specific paths. `normalization.json` exports the original policy's effective input/output normalization, allowing inference without a local training dataset or a LeRobot installation.

The robot state uses mean/std normalization; environment features use the original checkpoint's effective identity mapping. This intentionally preserves the checkpoint behavior rather than changing the normalization mapping. Model outputs are reshaped to five 7-value actions, unnormalized, and consumed two actions at a time.

## 한국어

`--seed`로 초기 상태를 선택하며, 실행당 최대 30초의 시뮬레이션 시간을 사용합니다. 모델의 행동 대기열은 실행마다 초기화하고, 20 Hz로 명령을 갱신하며 500 Hz로 물리 연산을 진행합니다. 서랍 열기 → 물체의 목표 영역 진입 → 물체가 내부에 있고 남은 서랍 열림이 1mm 이하인 상태를 1초간 유지해야 성공입니다. 기존 과제의 5cm 닫힘 허용 범위보다 엄격하게 판정합니다. 물체 위치는 기존 환경의 site 영역 판정이며, 마지막 1초 유지 이후의 장시간 안정성은 평가하지 않습니다.

배포용 코드로 녹화한 실행은 `demo-result.json`, CPU 실행 확인은 `cpu-smoke-test.json`에 기록됩니다. 위 명령으로 같은 시드와 모델을 사용해 영상을 재현할 수 있습니다. 기존 모델의 정규화 방식을 그대로 내보내 데이터셋 없이 실행할 수 있도록 구성했으며, 학습된 가중치를 수정하거나 재학습하지 않았습니다.
