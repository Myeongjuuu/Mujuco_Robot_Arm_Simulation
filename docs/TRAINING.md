# Optional training workflow / 선택 사항: 학습 과정

[English README](../README.md) · [한국어 README](../README.ko.md)

## English

Pretrained evaluation only needs `requirements.txt`. The original notebooks additionally use LeRobot and a local demonstration dataset. Create a separate Python 3.11 Conda environment for this optional workflow. The training requirements already include the base runtime requirements:

```bash
conda create -n mujoco-robot-arm-training python=3.11 -y
conda activate mujoco-robot-arm-training
python -m pip install -r requirements-training.txt
python download_data.py
python -m jupyterlab
```

Run notebooks from the repository root, in this order:

| Notebook | Purpose |
|---|---|
| `1.visualize.ipynb` | Inspect the downloaded demonstrations |
| `2.transform.ipynb` | Convert demonstrations to joint actions and object-state observations |
| `3.train.ipynb` | Train the residual MLP and save weights to `ckpt/baseline_model/` |

`0.teleop.ipynb` is an optional interactive collection tool. It is not required to use the supplied demonstrations. Viewer-based notebooks require a desktop/display; hardware controller modes need their corresponding device libraries.

The provided notebook configuration uses `action_type='joint'`, `proprio_type='joint_pos'`, and `observation_type='object_pose'`. The preprocessing output is `dataset/transformed_data_notebook/`, which the training notebook reads. Raw/transformed datasets are not committed. The demonstration source is [Jeongeun/deep_learning_2025](https://huggingface.co/datasets/Jeongeun/deep_learning_2025).

The notebooks are preserved as a research workflow, with outputs and personal kernel metadata cleared. They were inspected but not rerun end to end during packaging. The original dependency file pins a historical LeRobot commit; changes to that library can require notebook adjustments. The pretrained command-line evaluation was verified separately.

If you train a replacement checkpoint, regenerate `normalization.json` from that training dataset's **effective policy normalization buffers** before using the lightweight inference wrapper:

```bash
python scripts/export_normalization.py
```

Use `--checkpoint` and `--dataset` for alternate directories. These statistics are specific to the checkpoint and training dataset; replacing only model weights is insufficient. The original LeRobot `BaselinePolicy` loading route remains available for notebook use.

## 한국어

학습된 모델의 평가는 `requirements.txt`만으로 실행할 수 있습니다. 기존 학습 노트북에는 LeRobot과 로컬 시연 데이터가 추가로 필요합니다. 별도 Python 3.11 Conda 환경에서 다음 명령을 실행하세요. 학습용 requirements에는 기본 실행 패키지도 포함됩니다.

```bash
conda create -n mujoco-robot-arm-training python=3.11 -y
conda activate mujoco-robot-arm-training
python -m pip install -r requirements-training.txt
python download_data.py
python -m jupyterlab
```

저장소 루트에서 `1.visualize.ipynb` → `2.transform.ipynb` → `3.train.ipynb` 순서로 실행합니다. 각각 데이터 확인, 전처리, 모델 학습을 수행합니다. `0.teleop.ipynb`는 직접 시연을 수집할 때만 사용하는 선택 단계입니다. 화면을 사용하는 노트북에는 그래픽 환경이 필요하고, 실제 컨트롤러를 연결하는 모드에는 해당 장치 라이브러리가 필요합니다.

현재 설정은 관절 행동(`joint`), 관절 위치 관측(`joint_pos`), 물체 상태 관측(`object_pose`)입니다. 전처리 결과는 `dataset/transformed_data_notebook/`에 저장되며 학습 노트북이 이 경로를 사용합니다. 데이터셋은 Git에 포함하지 않습니다.

이번 정리 과정에서는 학습을 처음부터 다시 수행하지 않았습니다. 노트북의 저장된 출력과 개인 커널 메타데이터는 제거했습니다. 기존 LeRobot 버전을 사용하는 연구용 과정이므로 최신 버전으로 바꾸면 수정이 필요할 수 있습니다.

새 모델을 학습했다면 `python scripts/export_normalization.py`로 새 데이터와 정책의 실제 정규화 버퍼에 맞는 `normalization.json`도 생성해야 합니다. 경로가 다르면 `--checkpoint`와 `--dataset`을 지정합니다. 현재 파일은 포함된 모델에 대응하므로 가중치만 교체해서는 안 됩니다. 노트북에서는 기존 LeRobot `BaselinePolicy` 로딩 방식을 그대로 사용할 수 있습니다.
