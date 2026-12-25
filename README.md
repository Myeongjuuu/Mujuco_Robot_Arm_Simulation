# MuJoCo Robot Arm Simulation

**Learning to open a drawer, place an object inside, and close it from demonstrations.**

**English** · [한국어](README.ko.md)

An imitation learning project for the XAI506 Deep Learning course, using a simulated ROBOTIS OpenMANIPULATOR-Y robotic arm in MuJoCo. A pretrained residual MLP predicts short chunks of joint commands from the robot state and object poses. The repository includes the model, simulation assets, and a command-line evaluator.

## Simulation Demo

https://github.com/user-attachments/assets/284b0d78-12c6-4300-ab39-5430435d63c4

[Watch / download the MP4](media/successful-rollout.mp4) · [Demo evaluation record](docs/demo-result.json)

This is an actual rollout of the included model, not a prerecorded demonstration replay. Seed `0` completes the task in approximately **10.55 simulated seconds**. Recording continues until the drawer is fully closed (remaining opening ≤ 1 mm) with the object inside for one second. Use the video controls to play, pause, seek, or replay the simulation. The MP4 is also available for download.

## What the model does

1. Open the cabinet's top drawer.
2. Pick up the target block and place it inside.
3. Close the drawer with the block still inside.

| Component | Configuration |
|---|---|
| Learning approach | Imitation learning from human demonstrations |
| Policy | Residual MLP, width 256, 4 residual blocks |
| Robot observation | 7 values: 6 joint positions + gripper state |
| Environment observation | 27 values: sorted object poses + cabinet joint states |
| Action | 7 values: joint targets + continuous gripper command |
| Action chunk | Predict 5 steps; execute 2 before predicting again |
| Control / physics rate | 20 Hz / 500 Hz |

The provided policy uses simulator state observations. Camera images are used for visualization, not as inputs to this checkpoint. This is a simulation project; real-robot execution is outside the evaluated scope.

## Quick start

Install Miniconda or Anaconda, then create a **Python 3.11 Conda environment**. The commands below work in a Conda-enabled terminal (Anaconda Prompt on Windows). A GPU is optional; `--device cpu` runs the same checkpoint on the CPU.

```bash
git clone https://github.com/Myeongjuuu/Mujuco_Robot_Arm_Simulation.git
cd Mujuco_Robot_Arm_Simulation
conda create -n mujoco-robot-arm python=3.11 -y
conda activate mujoco-robot-arm
```

Install and run one episode:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/evaluate.py --episodes 1 --seed 0
```

### Which requirements file should I use?

| Your goal | Install |
|---|---|
| Run the included model, view the simulation, or record a video | `python -m pip install -r requirements.txt` |
| Preprocess demonstrations or retrain using the notebooks | `python -m pip install -r requirements-training.txt` |

The training file includes the base requirements and adds LeRobot, Jupyter, and data-processing packages. You only need **one install command** for your goal. Keeping them separate makes the pretrained demo lighter to set up. Use a separate Conda environment for training; see [training instructions](docs/TRAINING.md).

**No dataset download or LeRobot installation is required for pretrained evaluation.** The checkpoint includes exported normalization statistics. Run these commands from the repository directory.

### See or record the simulation

```bash
# Interactive window; requires a desktop/display
python scripts/evaluate.py --episodes 1 --viewer

# Offscreen MP4 and GIF recording of the first episode
python scripts/evaluate.py --episodes 1 --seed 0 --record results/demo.mp4 --gif results/demo.gif

# Repeat evaluation across seeds 0–19
python scripts/evaluate.py --episodes 20 --seed 0 --seconds 30 --output results/evaluation.json

# Explicit CPU inference
python scripts/evaluate.py --episodes 1 --device cpu
```

`--seconds` limits **simulation time**, not elapsed wall time. Reports list each episode's open/place/close outcomes and the complete-task success rate. Generated reports and videos go into the ignored `results/` directory by default.

## Reproduce the recorded demo

Use the included checkpoint with seed `0` and the default `configs/train2.json` task configuration:

```bash
python scripts/evaluate.py --episodes 1 --seed 0 --device cpu --record results/reproduced-demo.mp4
```

This executes the policy in the physics simulator and writes an MP4 plus `results/evaluation.json`. The published clip uses the same seed and checkpoint. The tested setup is Ubuntu 22.04 / WSL, Python 3.11, PyTorch 2.6.0, and MuJoCo 3.2.1; CPU and CUDA inference were checked. Different initial states can produce different behavior.

See [simulation and evaluation details](docs/EVALUATION.md) for the observation layout, control timing, and completion checks.

## Repository map

```text
scripts/evaluate.py             Pretrained evaluation, viewer, MP4/GIF recording
src/policies/baseline/          Training model + dataset-free inference wrapper
src/env/                       MuJoCo environment and success checks
src/mujoco_helper/              Simulation and geometry utilities
asset/                         Robot, cabinet, objects, meshes, textures
configs/                       Task and environment configurations
ckpt/baseline_model/            Model weights, config, normalization statistics
media/                         Successful rollout GIF and MP4
docs/                          Reproduction notes and demo records
0.teleop.ipynb                  Optional keyboard demonstration collection
1.visualize.ipynb               Demonstration inspection
2.transform.ipynb               Dataset preprocessing
3.train.ipynb                   Policy training
```

## Optional: inspect data or retrain

The original training notebooks are included with saved outputs removed. See [training instructions](docs/TRAINING.md) for optional dependencies, dataset preparation, and notebook order. Training was not rerun as part of the packaged evaluation.

## Troubleshooting

- **Windows reports a MuJoCo DLL / application-control error:** this was encountered on the original Windows host. Evaluation and recording were verified under Ubuntu 22.04 in WSL. Use that environment if the local Windows policy prevents loading MuJoCo.
- **Offscreen rendering cannot initialize EGL:** Linux/WSL needs working EGL/OpenGL drivers (`libEGL.so.1`, commonly provided by `libegl1`). Use `--viewer` on a desktop with graphics support, or run without `--record` / `--gif` for numerical evaluation.
- **No interactive window on a server:** omit `--viewer`. Linux headless recording selects EGL automatically; `MUJOCO_GL` can override it before launch.
- **CUDA is unavailable:** pass `--device cpu`.
- **The checkpoint is missing:** retain all files in `ckpt/baseline_model/`. The runtime needs `model_jit.pt`, `config.json`, and `normalization.json`.

## Acknowledgments

Built from the XAI506 Deep Learning course's demonstration-learning assignment and supplied simulation scaffold. Uses [MuJoCo](https://github.com/google-deepmind/mujoco), [LeRobot](https://github.com/huggingface/lerobot) for the original training workflow, and the [provided demonstration dataset](https://huggingface.co/datasets/Jeongeun/deep_learning_2025). Third-party code, datasets, and robot assets retain their original attribution and applicable terms.
