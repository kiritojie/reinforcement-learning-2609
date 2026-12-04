"""Team adapter. The physics, observation encoding and base reward are upstream."""
from __future__ import annotations

import csv
import hashlib
import importlib
import json
import platform
import shutil
import struct
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / '.runtime'
BACKEND = RUNTIME / 'upstream'
EXTENSION = '_running_env.cp310-win_amd64.pyd'


def provenance() -> dict:
    return json.loads((ROOT / 'upstream.json').read_text(encoding='utf-8-sig'))


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _hash_stream(stream)


def _hash_stream(stream) -> str:
    result = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        result.update(block)
    return result.hexdigest()


def project_path(value: str | Path) -> Path:
    path = Path(value)
    path = (ROOT / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError('Use a path inside final-project, preferably relative to its root.')
    return path


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def require_platform() -> None:
    if platform.system() != 'Windows' or struct.calcsize('P') != 8 or sys.version_info[:2] != (3, 10):
        raise RuntimeError('The supplied backend requires Windows x64 and Python 3.10. Use Start.cmd setup.')


def setup_backend(*, build: bool = False) -> dict:
    require_platform()
    source = provenance()
    archive = ROOT.parent / source['archive']
    if not archive.is_file():
        raise FileNotFoundError('Missing references/qwop/upstream-snapshot.zip. Keep both top-level folders together.')
    if sha256(archive) != source['archive_sha256']:
        raise ValueError('The upstream archive checksum differs from upstream.json.')
    marker = RUNTIME / 'source.json'
    if BACKEND.exists():
        if not marker.is_file() or json.loads(marker.read_text())['archive_sha256'] != source['archive_sha256']:
            raise RuntimeError('Existing runtime has different or unknown provenance; use a fresh project directory.')
    else:
        RUNTIME.mkdir(exist_ok=True)
        stage = RUNTIME / ('stage-' + uuid.uuid4().hex)
        stage.mkdir()
        with zipfile.ZipFile(archive) as bundle:
            for entry in bundle.infolist():
                target = (stage / entry.filename).resolve()
                if not entry.filename.startswith('upstream/') or '\\' in entry.filename or not target.is_relative_to(stage.resolve()):
                    raise ValueError('Unexpected path in the source archive.')
            bundle.extractall(stage)
        (stage / 'upstream').rename(BACKEND)
        stage.rmdir()
        write_json(marker, source)
    extension = BACKEND / 'bin' / EXTENSION
    if build:
        subprocess.run([sys.executable, str(BACKEND / 'scripts/build.py')], check=True, cwd=BACKEND)
        write_json(RUNTIME / 'build.json', {'method': 'local_build', 'extension_sha256': sha256(extension), 'source_commit': source['commit']})
    elif not extension.exists():
        prebuilt = ROOT.parent / source['prebuilt']
        if not prebuilt.is_file() or sha256(prebuilt) != source['prebuilt_sha256']:
            raise RuntimeError('Prebuilt extension missing or changed. Install MSVC/Windows SDK and run setup --build.')
        shutil.copy2(prebuilt, extension)
        write_json(RUNTIME / 'build.json', {'method': 'verified_prebuilt', 'extension_sha256': sha256(extension), 'source_commit': source['commit']})
    return {'source_commit': source['commit'], 'archive_sha256': source['archive_sha256'], 'runtime_ready': extension.is_file()}


def load_upstream(name: str):
    require_platform()
    if not (BACKEND / 'bin' / EXTENSION).is_file():
        raise RuntimeError('Backend is not prepared. Run Start.cmd setup first.')
    location = str(BACKEND / 'scripts')
    if location not in sys.path:
        sys.path.insert(0, location)
    return importlib.import_module(name)


class ClassicEnv:
    """Single environment; no automatic reset. reset() does not randomize physics."""
    def __init__(self):
        self.raw = load_upstream('running_env').RunningGameEnv(reward_profile='classic_100m')
        self.observation_size = self.raw.observation_size
        self.action_space_n = self.raw.action_space_n

    @staticmethod
    def _info(obs, info):
        return {**info, 'failed': bool(obs[64]), 'jumped': bool(obs[65]),
                'left_foot_grounded': bool(obs[66]), 'right_foot_grounded': bool(obs[67])}

    def reset(self):
        obs, info = self.raw.reset()
        return obs, self._info(obs, info)

    def step(self, action: int):
        import numbers
        if not isinstance(action, numbers.Integral) or not 0 <= action < 16:
            raise ValueError('Action must be an integer from 0 through 15.')
        obs, reward, terminated, truncated, info = self.raw.step(int(action))
        return obs, reward, terminated, truncated, self._info(obs, info)


def end_reason(terminated: bool, truncated: bool, info: dict) -> str:
    if info['success']:
        return 'success'
    if info['failed']:
        return 'failed'
    if truncated:
        return 'timeout'
    return 'terminated' if terminated else 'step_limit'


EPISODE_FIELDS = ['episode', 'action_seed', 'steps', 'distance', 'sim_time', 'episode_return',
                  'success', 'failed', 'terminated', 'truncated', 'completed', 'end_reason']


def run_random(episodes: int, seed: int, max_steps: int, output: Path) -> dict:
    import numpy as np
    if min(episodes, max_steps) <= 0:
        raise ValueError('episodes and max_steps must be positive.')
    env = ClassicEnv()
    records = []
    for episode in range(episodes):
        action_seed = seed + episode
        rng = np.random.default_rng(action_seed)
        obs, info = env.reset()
        total = 0.0
        terminated = truncated = False
        for step in range(1, max_steps + 1):
            obs, reward, terminated, truncated, info = env.step(int(rng.integers(16)))
            if not np.isfinite(obs).all() or not np.isfinite(reward):
                raise RuntimeError('Environment produced non-finite data.')
            total += float(reward)
            if terminated or truncated:
                break
        records.append(dict(zip(EPISODE_FIELDS, [episode + 1, action_seed, step, float(info['distance']),
            float(info['time']), total, bool(info['success']), bool(info['failed']), bool(terminated),
            bool(truncated), bool(terminated or truncated), end_reason(terminated, truncated, info)])))
    result = {'schema_version': 1, 'policy': 'random', 'source_commit': provenance()['commit'],
              'physics_reset_randomized': False, 'episodes': records}
    write_json(output / 'episodes.json', result)
    with (output / 'episodes.csv').open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=EPISODE_FIELDS)
        writer.writeheader()
        writer.writerows(records)
    return result
