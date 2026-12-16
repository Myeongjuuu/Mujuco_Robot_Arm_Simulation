# Evaluation / 평가 방법

[English README](../README.md) · [한국어 README](../README.ko.md)

## Protocol

- Recorded on December 16, 2026 in Ubuntu 22.04 / WSL, Python 3.11, PyTorch 2.6.0+cu124, MuJoCo 3.2.1, CUDA inference.
- Task configuration: `configs/train2.json`; robot joint actions and joint-position observations.
- `--seed` selects the initial object placement. Successive episodes increment it; the policy action queue is reset between episodes.
- Control interval: 0.05 s (20 Hz). Each command is followed by 25 physics steps at a 0.002 s timestep.
- Up to 600 control steps (30 simulated seconds). Stop at the first full-task success.
- A complete success requires (1) drawer opening observed, (2) target site entering the top drawer region after opening, and (3) the original final success condition (closed drawer plus target site inside).
- Placement is the existing environment's site-in-region test, not an independent contact/grasp-quality metric. Long-term stability after first success is not measured.

## Reproduce the published clip

From the repository root:

```bash
python scripts/evaluate.py --episodes 1 --seed 0 --device cpu --record results/demo.mp4 --gif results/demo.gif
```

The included checkpoint uses `configs/train2.json`. `demo-result.json` records the execution used to generate the published GIF/MP4; `cpu-smoke-test.json` records a CPU execution check. Output reports include the selected seed, stage flags, simulated duration, step count, and runtime versions. The clip is one successful example; other initial states may behave differently.

## Inference packaging

The executable TorchScript model and trained weights are retained. Optional TorchScript debug-source records were removed because they contained machine-specific paths. `normalization.json` exports the original policy's effective input/output normalization, allowing inference without a local training dataset or a LeRobot installation.

The robot state uses mean/std normalization; environment features use the original checkpoint's effective identity mapping. This intentionally preserves the checkpoint behavior rather than changing the normalization mapping. Model outputs are reshaped to five 7-value actions, unnormalized, and consumed two actions at a time.

## 한국어

`--seed`로 초기 상태를 선택하며, 실행당 최대 30초의 시뮬레이션 시간을 사용합니다. 모델의 행동 대기열은 실행마다 초기화하고, 20 Hz로 명령을 갱신하며 500 Hz로 물리 연산을 진행합니다. 서랍 열기 → 물체의 목표 영역 진입 → 물체가 내부에 있고 서랍이 닫힌 최종 조건을 만족해야 성공입니다. 물체 위치는 기존 환경의 site 영역 판정이며, 성공 이후 장시간 유지 여부는 평가하지 않습니다.

배포용 코드로 녹화한 실행은 `demo-result.json`, CPU 실행 확인은 `cpu-smoke-test.json`에 기록됩니다. 위 명령으로 같은 시드와 모델을 사용해 영상을 재현할 수 있습니다. 기존 모델의 정규화 방식을 그대로 내보내 데이터셋 없이 실행할 수 있도록 구성했으며, 학습된 가중치를 수정하거나 재학습하지 않았습니다.
