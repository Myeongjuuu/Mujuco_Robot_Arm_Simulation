"""Evaluate the pretrained drawer policy, optionally showing or recording MuJoCo."""
import argparse
import contextlib
import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--seed', type=int, default=0, help='First seed; successive episodes increment it.')
    parser.add_argument('--seconds', type=float, default=30, help='Maximum simulated seconds per episode.')
    parser.add_argument('--close-tolerance', type=float, default=0.001, help='Maximum remaining drawer opening in metres.')
    parser.add_argument('--hold-seconds', type=float, default=1.0, help='Require full closure and target placement for this long.')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--viewer', action='store_true', help='Open an interactive MuJoCo viewer.')
    parser.add_argument('--record', type=Path, help='Record the first episode as MP4.')
    parser.add_argument('--gif', type=Path, help='Record the first episode as animated GIF.')
    parser.add_argument('--output', type=Path, default=Path('results/evaluation.json'))
    args = parser.parse_args()
    if args.episodes < 1 or args.seconds < 0.05:
        parser.error('--episodes must be positive and --seconds must be at least 0.05')
    if args.close_tolerance < 0 or args.hold_seconds < 0:
        parser.error('--close-tolerance and --hold-seconds must be nonnegative')
    # EGL allows recording on Linux/WSL without a visible desktop.
    if sys.platform.startswith('linux') and not args.viewer:
        os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('MPLBACKEND', 'Agg')
    os.chdir(ROOT)

    # Load PyTorch before MuJoCo: reverse order can crash the native JIT loader
    # with this validated PyTorch/MuJoCo combination.
    import torch
    import numpy as np
    import mujoco
    from src.env.env import RILAB_OMY_ENV
    from src.policies.baseline.inference import DrawerPolicy

    torch.set_num_threads(2)
    policy = DrawerPolicy(ROOT / 'ckpt/baseline_model', args.device)
    config = json.loads((ROOT / 'configs/train2.json').read_text(encoding='utf-8'))
    # Keep task physics unchanged; the optional viewer is managed separately.
    RILAB_OMY_ENV.init_viewer = lambda self: self.env.reset()
    generated_xml = ROOT / 'asset/temp.xml'
    original_xml = generated_xml.read_bytes() if generated_xml.exists() else None
    episodes = []
    renderer = viewer = None
    try:
        # The original parser prints a large model summary on construction.
        with contextlib.redirect_stdout(sys.stderr):
            env = RILAB_OMY_ENV(config, seed=args.seed, action_type='joint', obs_type='joint_pos')
        if args.viewer:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(env.env.model, env.env.data)
        for index in range(args.episodes):
            seed = args.seed + index
            env.reset(seed=seed)
            policy.reset()
            opened = placed = success = False
            closed_steps = 0
            frames = []
            start = time.monotonic()
            if index == 0 and (args.record or args.gif):
                renderer = mujoco.Renderer(env.env.model, height=480, width=640)
                camera = mujoco.MjvCamera()
                camera.distance, camera.elevation, camera.azimuth = 2.0, -40, 180
                camera.lookat[:] = [0.4, 0.0, 0.6]
            for step in range(round(args.seconds * 20)):
                tick_start = time.monotonic()
                state = env.get_observation().astype(np.float32)
                objects, joints = env.get_object_pose(pad=10)
                poses, joint_poses = np.zeros(24, np.float32), np.zeros(3, np.float32)
                for i, idx in enumerate([j for j in np.argsort(objects['names']) if 'pad' not in objects['names'][j]][:4]):
                    poses[i * 6:(i + 1) * 6] = objects['poses'][idx]
                for i, idx in enumerate([j for j in np.argsort(joints['names']) if 'pad' not in joints['names'][j]][:3]):
                    joint_poses[i] = joints['poses'][idx]
                batch = {
                    'observation.state': torch.tensor(state[None], device=policy.device),
                    'observation.environment_state': torch.tensor(np.concatenate([poses, joint_poses])[None], device=policy.device),
                }
                action = policy.select_action(batch).cpu().numpy().reshape(-1)
                if action.shape != (7,) or not np.isfinite(action).all():
                    raise RuntimeError('Policy returned an invalid action.')
                env.step(action, gripper_mode='continuous')
                for _ in range(round(0.05 / env.env.model.opt.timestep)):
                    env.step_env()
                if not np.isfinite(env.env.data.qpos).all():
                    raise RuntimeError('Simulation state became non-finite.')
                cabinet = env.success_checker.obj_attr['wooden_cabinet']
                opened |= bool(cabinet.check_range(region='top', condition='open'))
                placed |= opened and bool(env.success_checker.is_on('top_site_box_1', 'top_region_wooden_cabinet'))
                closed = bool(cabinet.check_range(region='top', condition='close'))
                final_condition = bool(env.check_success())
                drawer_position = float(env.env.get_qpos_joint('wooden_cabinet_top_level')[0])
                fully_closed = drawer_position >= -args.close_tolerance
                complete = opened and placed and final_condition and fully_closed
                closed_steps = closed_steps + 1 if complete else 0
                success = complete and closed_steps >= max(1, round(args.hold_seconds * 20))
                if renderer is not None and (step % 2 == 0 or success):
                    renderer.update_scene(env.env.data, camera=camera)
                    frames.append(renderer.render().copy())
                if viewer is not None:
                    if not viewer.is_running():
                        raise KeyboardInterrupt('Viewer closed; evaluation interrupted.')
                    viewer.sync()
                    time.sleep(max(0, 0.05 - (time.monotonic() - tick_start)))
                if success:
                    break
            result = dict(seed=seed, success=bool(success), drawer_opened=bool(opened),
                          object_placed_after_open=bool(placed), drawer_closed_at_end=closed,
                          original_final_condition=final_condition, drawer_fully_closed=fully_closed,
                          drawer_joint_position_m=drawer_position, remaining_opening_m=max(0.0, -drawer_position),
                          closed_hold_seconds=closed_steps / 20, steps=step + 1,
                          simulation_seconds=float(env.env.data.time), wall_seconds=round(time.monotonic() - start, 2))
            episodes.append(result)
            print('EPISODE ' + json.dumps(result), flush=True)
            if renderer is not None:
                renderer.close()
                renderer = None
                if args.record:
                    import imageio.v2 as imageio
                    args.record.parent.mkdir(parents=True, exist_ok=True)
                    imageio.mimwrite(str(args.record), frames, fps=10, codec='libx264', quality=8)
                if args.gif:
                    from PIL import Image
                    args.gif.parent.mkdir(parents=True, exist_ok=True)
                    images = [Image.fromarray(frame).quantize(colors=128, dither=Image.Dither.NONE) for frame in frames]
                    images[0].save(args.gif, save_all=True, append_images=images[1:], duration=100, loop=0, optimize=True, disposal=2)
        report = {
            'settings': {'episodes': args.episodes, 'first_seed': args.seed, 'seconds': args.seconds, 'control_hz': 20, 'close_tolerance_m': args.close_tolerance, 'hold_seconds': args.hold_seconds},
            'runtime': {'python': platform.python_version(), 'torch': torch.__version__, 'mujoco': mujoco.__version__, 'device': str(policy.device)},
            'summary': {'successes': sum(e['success'] for e in episodes), 'episodes': len(episodes)},
            'episodes': episodes,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
        print(f"FULL_TASK_SUCCESS_RATE {report['summary']['successes']} / {len(episodes)}")
    finally:
        if renderer is not None:
            renderer.close()
        if viewer is not None:
            viewer.close()
        if original_xml is None:
            generated_xml.unlink(missing_ok=True)
        else:
            generated_xml.write_bytes(original_xml)


if __name__ == '__main__':
    main()
