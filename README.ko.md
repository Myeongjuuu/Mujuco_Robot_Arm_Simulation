# MuJoCo Robot Arm Simulation

**시연 데이터를 학습해 서랍을 열고, 물체를 넣고, 다시 닫는 로봇팔 시뮬레이션 프로젝트입니다.**

[English](README.md) · **한국어**

XAI506 Deep Learning 수업 프로젝트로, MuJoCo에서 ROBOTIS OpenMANIPULATOR-Y 로봇팔을 제어하는 모방학습 수업 프로젝트입니다. 학습된 Residual MLP가 로봇 관절 상태와 물체 위치를 입력받아 짧은 구간의 관절 명령을 예측합니다. 학습된 모델, 시뮬레이션 자산, 명령줄 평가 스크립트를 함께 제공합니다.

## 시뮬레이션 데모

https://github.com/user-attachments/assets/284b0d78-12c6-4300-ab39-5430435d63c4

[MP4 영상 보기 / 다운로드](media/successful-rollout.mp4) · [해당 실행의 평가 기록](docs/demo-result.json)

포함된 모델로 실제 실행한 결과이며, 시연 데이터를 그대로 재생한 영상이 아닙니다. 시드 `0`에서 약 **10.55초의 시뮬레이션 시간**에 전체 과제를 완료합니다. 목표 물체가 안에 있고 서랍이 완전히 닫힌 상태(남은 열림 1mm 이하)를 1초간 유지한 뒤 녹화를 마칩니다. 영상 컨트롤로 재생·일시정지·구간 이동·다시 재생을 할 수 있습니다. MP4 파일은 별도로 다운로드할 수도 있습니다.

## 수행하는 과제와 모델

1. 캐비닛의 맨 위 서랍을 엽니다.
2. 목표 블록을 집어 서랍 안에 넣습니다.
3. 블록이 안에 있는 상태로 서랍을 닫습니다.

| 항목 | 구성 |
|---|---|
| 학습 방식 | 사람의 시연 데이터를 사용하는 모방학습 |
| 정책 모델 | 너비 256, Residual Block 4개의 MLP |
| 로봇 상태 입력 | 관절 위치 6개 + 그리퍼 상태, 총 7차원 |
| 환경 상태 입력 | 정렬된 물체 위치·자세와 캐비닛 관절 상태, 총 27차원 |
| 행동 출력 | 관절 목표값 + 연속 그리퍼 명령, 총 7차원 |
| 행동 예측 구간 | 5스텝 예측 후 2스텝 실행, 다시 예측 |
| 제어 / 물리 연산 주기 | 20 Hz / 500 Hz |

제공된 모델은 시뮬레이터의 상태값을 사용합니다. 카메라 영상은 시각화 용도이며 이 모델의 입력은 아닙니다. 검증 범위는 시뮬레이션이며 실제 로봇 구동은 포함하지 않습니다.

## 빠르게 실행하기

Miniconda 또는 Anaconda를 설치한 뒤 **Python 3.11 Conda 환경**을 만듭니다. 아래 명령은 Conda를 사용할 수 있는 터미널에서 실행하며, Windows에서는 Anaconda Prompt를 사용할 수 있습니다. GPU가 없어도 `--device cpu`로 실행할 수 있습니다.

```bash
git clone https://github.com/Myeongjuuu/Mujuco_Robot_Arm_Simulation.git
cd Mujuco_Robot_Arm_Simulation
conda create -n mujoco-robot-arm python=3.11 -y
conda activate mujoco-robot-arm
```

필요한 패키지를 설치하고 한 번 실행합니다.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/evaluate.py --episodes 1 --seed 0
```

### requirements 파일은 무엇을 설치하면 되나요?

| 사용 목적 | 설치 명령 |
|---|---|
| 포함된 모델 실행, 시뮬레이션 확인, 영상 저장 | `python -m pip install -r requirements.txt` |
| 시연 데이터 전처리 또는 노트북으로 재학습 | `python -m pip install -r requirements-training.txt` |

학습용 파일은 기본 requirements를 포함하고 LeRobot·Jupyter·데이터 처리 패키지를 추가합니다. 목적에 맞는 **설치 명령 하나만** 실행하면 됩니다. 실행만 하는 사용자에게 불필요한 학습 패키지를 설치하지 않도록 분리했습니다. 학습할 때는 별도 Conda 환경을 사용하는 순서를 [학습 안내](docs/TRAINING.md)에서 확인하세요.

**학습된 모델을 평가할 때는 데이터셋 다운로드나 LeRobot 설치가 필요하지 않습니다.** 정규화에 필요한 통계값도 모델과 함께 포함되어 있습니다. 명령은 저장소 폴더에서 실행합니다.

### 화면 보기 / 영상 저장 / 반복 평가

```bash
# 시뮬레이션 창 열기: 화면을 표시할 수 있는 환경 필요
python scripts/evaluate.py --episodes 1 --viewer

# 첫 번째 실행을 MP4와 GIF로 저장
python scripts/evaluate.py --episodes 1 --seed 0 --record results/demo.mp4 --gif results/demo.gif

# 초기 상태 시드 0~19로 총 20회 평가
python scripts/evaluate.py --episodes 20 --seed 0 --seconds 30 --output results/evaluation.json

# CPU로 실행
python scripts/evaluate.py --episodes 1 --device cpu
```

`--seconds`는 실제 대기 시간이 아닌 **시뮬레이션 시간** 제한입니다. 평가 결과에는 실행별 서랍 열기·물체 넣기·닫기 여부와 전체 성공 횟수가 기록됩니다. 기본 결과 폴더인 `results/`는 Git 추적에서 제외됩니다.

## README 영상 재현하기

포함된 모델과 시드 `0`, 기본 과제 설정인 `configs/train2.json`을 사용합니다.

```bash
python scripts/evaluate.py --episodes 1 --seed 0 --device cpu --record results/reproduced-demo.mp4
```

모델이 물리 시뮬레이터에서 직접 로봇팔을 제어하며, MP4와 `results/evaluation.json`이 생성됩니다. README 영상도 같은 시드와 모델로 생성했습니다. 확인한 환경은 Ubuntu 22.04 / WSL, Python 3.11, PyTorch 2.6.0, MuJoCo 3.2.1이며, CPU와 CUDA 추론을 확인했습니다. 초기 상태가 달라지면 동작 결과도 달라질 수 있습니다.

입력 구성, 제어 주기, 완료 판정은 [시뮬레이션·평가 방법](docs/EVALUATION.md)에 정리했습니다.

## 폴더 구성

```text
scripts/evaluate.py             모델 평가, 화면 표시, MP4/GIF 저장
src/policies/baseline/          학습 모델 및 데이터셋 없이 실행하는 추론 코드
src/env/                       MuJoCo 환경과 성공 판정
src/mujoco_helper/              물리 시뮬레이션 및 좌표 연산 도구
asset/                         로봇·캐비닛·물체 모델, 메시, 텍스처
configs/                       과제와 환경 설정
ckpt/baseline_model/            학습된 가중치, 설정, 정규화 통계
media/                         성공한 실행 GIF와 MP4
docs/                          재현 설명과 영상 실행 기록
0.teleop.ipynb                  선택 사항: 키보드로 시연 수집
1.visualize.ipynb               시연 데이터 확인
2.transform.ipynb               데이터 전처리
3.train.ipynb                   모델 학습
```

## 데이터 확인 / 재학습

기존 학습 노트북은 저장된 출력을 지운 상태로 포함했습니다. 선택 의존성 설치, 데이터 준비, 노트북 실행 순서는 [학습 안내](docs/TRAINING.md)에 정리했습니다. 이번 배포 준비 과정에서 재학습은 수행하지 않았습니다.

## 실행 문제가 생길 때

- **Windows에서 MuJoCo DLL 또는 응용 프로그램 제어 정책 오류가 발생할 때:** 원래 Windows PC에서 발생했던 문제입니다. 평가와 영상 저장은 WSL의 Ubuntu 22.04에서 확인했습니다. 해당 Windows 정책이 로딩을 차단하면 WSL 환경을 사용하세요.
- **화면 없이 녹화할 때 EGL 초기화 오류가 발생할 때:** Linux/WSL에서 EGL/OpenGL 드라이버가 필요합니다. `libEGL.so.1`은 일반적으로 `libegl1` 패키지가 제공합니다. 그래픽 환경이 있는 데스크톱에서 `--viewer`를 사용하거나, `--record`와 `--gif` 없이 수치 평가를 실행할 수 있습니다.
- **서버에서 창이 표시되지 않을 때:** `--viewer`를 생략합니다. Linux의 화면 없는 녹화는 기본적으로 EGL을 사용하며, 필요하면 실행 전에 `MUJOCO_GL`을 설정할 수 있습니다.
- **CUDA를 사용할 수 없을 때:** `--device cpu`를 지정합니다.
- **모델 파일을 찾을 수 없을 때:** `ckpt/baseline_model/`의 파일을 유지합니다. 추론에는 `model_jit.pt`, `config.json`, `normalization.json`이 필요합니다.

## 기반 자료

XAI506 Deep Learning 수업의 시연 기반 학습 과제와 제공된 시뮬레이션 코드를 바탕으로 구성했습니다. [MuJoCo](https://github.com/google-deepmind/mujoco), 기존 학습 과정의 [LeRobot](https://github.com/huggingface/lerobot), [제공된 시연 데이터셋](https://huggingface.co/datasets/Jeongeun/deep_learning_2025)을 사용합니다. 외부 코드·데이터셋·로봇 자산의 출처와 적용되는 이용 조건은 원본을 따릅니다.
