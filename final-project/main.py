"""Team command entry. Training and replay export delegate to attributed upstream code."""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from team.environment import BACKEND, ROOT, ClassicEnv, load_upstream, project_path, provenance, run_random, setup_backend, sha256, write_json


def check() -> dict:
    import numpy as np
    import torch
    import gymnasium
    env = ClassicEnv()
    obs, info = env.reset()
    if obs.shape != (68,) or env.action_space_n != 16:
        raise RuntimeError('The classic observation/action contract changed.')
    for action in range(16):
        env.reset()
        obs, reward, _, _, _ = env.step(action)
        if not np.isfinite(obs).all() or not np.isfinite(reward):
            raise RuntimeError('Non-finite environment data.')
    result = {'python': sys.version.split()[0], 'torch': torch.__version__, 'numpy': np.__version__,
              'gymnasium': gymnasium.__version__, 'cuda_available': torch.cuda.is_available(),
              'observation_size': 68, 'action_count': 16, 'all_actions_checked': True,
              'initial_info': info, 'source_commit': provenance()['commit']}
    write_json(ROOT / 'output/environment.json', result)
    return result


def train(args) -> dict:
    import torch
    config_path = project_path(args.config)
    config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    run_name = args.run_name or config.pop('run_name', config_path.stem)
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', run_name):
        raise ValueError('run-name must contain only letters, numbers, underscore, dot or hyphen.')
    checkpoint = ROOT / 'output/checkpoints' / (run_name + '.pt')
    log_dir = ROOT / 'output/runs' / run_name
    manifest = ROOT / 'output/manifests' / (run_name + '.json')
    if checkpoint.exists() or log_dir.exists() or manifest.exists():
        raise ValueError('This run-name already exists; choose a new name to keep runs separate.')
    if args.seed is not None:
        config['seed'] = args.seed
    if args.updates is not None:
        config['updates'] = args.updates
    if args.resume:
        resume = project_path(args.resume)
        if not resume.is_file():
            raise FileNotFoundError(resume)
        config['resume_from'] = str(resume)
    elif config.get('resume_from'):
        config['resume_from'] = str(project_path(config['resume_from']))
    config.update(run_name=run_name, checkpoint=str(checkpoint), run_dir=str(ROOT / 'output/runs'))
    # Validate against the original dataclass before starting a subprocess.
    from dataclasses import fields
    upstream = load_upstream('train_ppo')
    unknown = set(config) - {field.name for field in fields(upstream.PPOConfig)}
    if unknown:
        raise ValueError('Unknown training config fields: ' + ', '.join(sorted(unknown)))
    if config.get('game_mode') != 'classic_100m' or config.get('reward_profile') != 'classic_100m':
        raise ValueError('Starter training currently supports the original classic_100m profile only.')
    effective = ROOT / 'output/configs' / (run_name + '.json')
    write_json(effective, config)
    metadata = {'schema_version': 1, 'kind': 'upstream_baseline_run', 'source_commit': provenance()['commit'],
                'requested_config': str(config_path.relative_to(ROOT)), 'effective_config': str(effective.relative_to(ROOT)),
                'checkpoint': str(checkpoint.relative_to(ROOT)), 'torch': torch.__version__,
                'device': 'cuda' if torch.cuda.is_available() else 'cpu',
                'config_sha256': sha256(effective), 'python': sys.version.split()[0],
                'started_at_utc': datetime.now(timezone.utc).isoformat(), 'status': 'running'}
    write_json(manifest, metadata)
    start = time.monotonic()
    process_log = ROOT / 'output/process_logs' / (run_name + '.txt')
    process_log.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, '-u', str(BACKEND / 'scripts/train_ppo.py'), '--config', str(effective)]
    process = None
    try:
        with process_log.open('w', encoding='utf-8') as stream:
            process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding='utf-8', errors='replace', cwd=ROOT,
                                       env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
            for line in process.stdout:
                print(line, end='', flush=True)
                stream.write(line)
                stream.flush()
            code = process.wait()
        if code:
            raise RuntimeError(f'Upstream training failed ({code}); see {process_log.relative_to(ROOT)}.')
        data = torch.load(checkpoint, map_location='cpu')
        metadata.update(status='complete', global_step=int(data['global_step']), update=int(data['update']))
    except KeyboardInterrupt:
        metadata['status'] = 'interrupted'
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        raise
    except Exception:
        metadata['status'] = 'failed'
        raise
    finally:
        metadata['elapsed_seconds'] = round(time.monotonic() - start, 3)
        metadata['finished_at_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(manifest, metadata)
    return metadata


def replay(args) -> dict:
    checkpoint, output = project_path(args.checkpoint), project_path(args.output)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if output.exists():
        raise ValueError('Replay output already exists; choose another output path.')
    command = [sys.executable, str(BACKEND / 'scripts/export_policy_replay.py'), '--checkpoint', str(checkpoint),
               '--output', str(output), '--device', args.device, '--seed', str(args.seed), '--episodes', '1']
    if args.stochastic:
        command.append('--stochastic')
    subprocess.run(command, check=True, cwd=ROOT)
    ruleset, actions = load_upstream('replay_io').read_replay(output)
    result = {'ruleset': int(ruleset), 'actions': len(actions), 'sha256': sha256(output),
              'output': str(output.relative_to(ROOT)), 'crc_checked': True}
    if args.verify:
        env = ClassicEnv()
        obs, info = env.reset()
        terminated = truncated = False
        for index, action in enumerate(actions):
            obs, _, terminated, truncated, info = env.step(action)
            if (terminated or truncated) and index != len(actions) - 1:
                raise ValueError('Replay contains actions after the native environment ended.')
        result.update(distance=float(info['distance']), sim_time=float(info['time']), success=bool(info['success']),
                      terminated=bool(terminated), truncated=bool(truncated), failed=bool(info['failed']))
    write_json(output.with_suffix('.json'), result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description='QWOP team starter: setup/check/random/train/replay')
    commands = parser.add_subparsers(dest='command', required=True)
    setup = commands.add_parser('setup', help='Verify/extract attributed source and prepare its extension')
    setup.add_argument('--build', action='store_true', help='Compile from source using MSVC and Windows SDK')
    commands.add_parser('check', help='Check the classic environment and dependencies')
    random = commands.add_parser('random', help='Produce sample episode records with a random action policy')
    random.add_argument('--episodes', type=int, default=3)
    random.add_argument('--seed', type=int, default=1)
    random.add_argument('--max-steps', type=int, default=3600)
    random.add_argument('--output-dir', default='output/random')
    training = commands.add_parser('train', help='Run the original PPO baseline through the team entry')
    training.add_argument('--config', default='configs/smoke.json')
    training.add_argument('--run-name')
    training.add_argument('--seed', type=int)
    training.add_argument('--updates', type=int)
    training.add_argument('--resume')
    export = commands.add_parser('replay', help='Export a trusted checkpoint using upstream code')
    export.add_argument('--checkpoint', required=True)
    export.add_argument('--output', default='output/replays/policy.bin')
    export.add_argument('--seed', type=int, default=1)
    export.add_argument('--stochastic', action='store_true')
    export.add_argument('--device', choices=['cpu', 'auto', 'cuda'], default='cpu')
    export.add_argument('--verify', action='store_true', help='Also execute exported actions locally')
    args = parser.parse_args()
    try:
        if args.command == 'setup':
            result = setup_backend(build=args.build)
            result['check'] = check()
        elif args.command == 'check':
            result = check()
        elif args.command == 'random':
            result = run_random(args.episodes, args.seed, args.max_steps, project_path(args.output_dir))
        elif args.command == 'train':
            result = train(args)
        else:
            result = replay(args)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except KeyboardInterrupt:
        print('Interrupted. Existing checkpoints and the run manifest have been kept.', file=sys.stderr)
        return 130
    except (RuntimeError, ValueError, OSError, ImportError, subprocess.CalledProcessError) as error:
        print('ERROR: ' + str(error), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
