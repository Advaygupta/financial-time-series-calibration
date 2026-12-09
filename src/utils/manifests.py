"""Dataset provenance records. These helpers do not read dataset contents."""
import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

REQUIRED = {'dataset_id', 'dataset_type', 'provider', 'instrument', 'acquired_at',
            'coverage_start', 'coverage_end', 'observations', 'adjustment_methodology',
            'permissions', 'sha256', 'generation'}


def validate_manifest(manifest: dict[str, Any]) -> None:
    if not isinstance(manifest, dict) or set(manifest) != REQUIRED:
        raise ValueError('Manifest must contain exactly the documented schema fields')
    for key in ('dataset_id', 'provider', 'instrument', 'adjustment_methodology'):
        if not isinstance(manifest[key], str) or not manifest[key].strip():
            raise ValueError(f'Nonempty string required: {key}')
    if manifest['dataset_type'] not in ('synthetic', 'empirical'):
        raise ValueError('Invalid dataset type')
    stamp = datetime.fromisoformat(manifest['acquired_at'])
    if stamp.tzinfo is None:
        raise ValueError('Acquisition timestamp must include timezone')
    start, end = (date.fromisoformat(manifest[k]) for k in ('coverage_start', 'coverage_end'))
    if start > end:
        raise ValueError('Reversed date coverage')
    if type(manifest['observations']) is not int or manifest['observations'] <= 0:
        raise ValueError('Positive observation count required')
    if not isinstance(manifest['sha256'], str) or not re.fullmatch('[0-9a-f]{64}', manifest['sha256']):
        raise ValueError('Lowercase SHA-256 required')
    permissions = manifest['permissions']
    if not isinstance(permissions, dict) or set(permissions) != {'research_use', 'storage', 'redistribution', 'evidence'}:
        raise ValueError('Explicit permissions and evidence required')
    for key in ('research_use', 'storage', 'redistribution'):
        if permissions[key] not in ('allowed', 'denied', 'pending'):
            raise ValueError('Permission must be allowed, denied or pending')
    if not isinstance(permissions['evidence'], str) or not permissions['evidence'].strip():
        raise ValueError('Permission evidence/reference required')
    generation = manifest['generation']
    if manifest['dataset_type'] == 'synthetic':
        if not isinstance(generation, dict) or set(generation) != {'algorithm', 'parameters', 'seed'}:
            raise ValueError('Synthetic algorithm, parameters and seed required')
        if not isinstance(generation['algorithm'], str) or not generation['algorithm'].strip():
            raise ValueError('Generation algorithm required')
        if not isinstance(generation['parameters'], dict) or type(generation['seed']) is not int or generation['seed'] < 0:
            raise ValueError('Generation parameters and nonnegative integer seed required')
    elif generation is not None:
        raise ValueError('Empirical generation must be null')
    json.dumps(manifest, allow_nan=False)


def write_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    """Validate and create a new record; never overwrite an existing snapshot."""
    validate_manifest(manifest)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
    return path


def read_manifest(path: str | Path) -> dict[str, Any]:
    manifest = json.loads(Path(path).read_text(encoding='utf-8'))
    validate_manifest(manifest)
    return manifest
