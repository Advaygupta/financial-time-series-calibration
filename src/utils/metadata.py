"""Execution provenance, separate from statistical outputs."""
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from .configuration import project_root
from .hashing import configuration_sha256, file_sha256


def execution_metadata(config: dict, seed: int, dataset_id: str,
                       dataset_sha256: str) -> dict:
    """Record supplied seed without running or seeding any statistical procedure."""
    if type(seed) is not int or seed < 0:
        raise ValueError('Seed must be a nonnegative integer')
    if not dataset_id or len(dataset_sha256) != 64 or any(c not in '0123456789abcdef' for c in dataset_sha256):
        raise ValueError('Dataset identity and SHA-256 required')
    git = {}
    for key, args in [('commit', ['rev-parse', 'HEAD']), ('status', ['status', '--porcelain'])]:
        try:
            result = subprocess.run(['git', '-C', str(project_root()), *args], capture_output=True, text=True, timeout=10, check=True)
            git[key] = result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            git[key] = None
    return {'experiment_id': str(uuid4()), 'executed_at': datetime.now(timezone.utc).isoformat(),
            'python': platform.python_version(), 'seed': seed, 'dataset_id': dataset_id,
            'dataset_sha256': dataset_sha256, 'configuration': config,
            'configuration_sha256': configuration_sha256(config), 'git': git,
            'packages': dict(sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions()))}


def write_metadata(path: str | Path, metadata: dict) -> None:
    """Persist an execution record without replacing previous records."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)


def artifact_metadata(path: str | Path, execution: dict, kind: str) -> dict:
    """Hash an existing output and link it to its execution provenance.

    Grants no data-access or publication rights. Future callers must enforce
    permissions before producing artifacts. Record only the portable filename.
    """
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError('Artifact kind required')
    keys = ('experiment_id', 'dataset_id', 'dataset_sha256', 'configuration_sha256', 'git')
    if any(key not in execution for key in keys):
        raise ValueError('Complete execution provenance required')
    path = Path(path)
    return {'filename': path.name, 'kind': kind, 'bytes': path.stat().st_size,
            'sha256': file_sha256(path), 'created_at': datetime.now(timezone.utc).isoformat(),
            **{key: execution[key] for key in keys}}
