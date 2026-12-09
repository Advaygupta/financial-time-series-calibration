"""Load configurations without merging engineering settings into methodology."""
import json
from pathlib import Path
from typing import Any
import yaml
from .hashing import configuration_sha256


def project_root() -> Path:
    """Resolve the editable checkout independently of notebook working directory."""
    return Path(__file__).resolve().parents[2]


class _UniqueLoader(yaml.SafeLoader):
    pass


def _mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str):
            raise ValueError('Configuration keys must be strings (quote reserved YAML words)')
        if key in result:
            raise ValueError(f'Duplicate configuration key: {key}')
        result[key] = loader.construct_object(value_node)
    return result


_UniqueLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read a UTF-8 mapping using a safe loader; reject empty/non-mapping YAML."""
    with Path(path).open(encoding='utf-8') as stream:
        value = yaml.load(stream, Loader=_UniqueLoader)
    if not isinstance(value, dict) or not value:
        raise ValueError('Configuration must be a nonempty mapping')
    configuration_sha256(value)
    return value


def validate_protocol(config: dict[str, Any]) -> None:
    """Require exact reviewed baseline, including types and absence of extra keys.

    The independently stored baseline is versioned. Approved amendments require
    review and updates to both files and the decision log; it is not a security seal.
    """
    baseline = json.loads((project_root() / 'configs/protocol_baseline.json').read_text(encoding='utf-8'))
    if configuration_sha256(config) != configuration_sha256(baseline):
        raise ValueError('Protocol differs from frozen reviewed baseline; amendment review required')


def load_protocol(path: str | Path | None = None) -> dict[str, Any]:
    config = load_yaml(path if path is not None else project_root() / 'configs/protocol.yaml')
    validate_protocol(config)
    return config
