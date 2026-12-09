import copy
import hashlib
import json
from datetime import datetime
from uuid import UUID
import pytest
import yaml
from src.utils.configuration import load_protocol, load_yaml, project_root, validate_protocol
from src.utils.hashing import file_sha256, configuration_sha256
from src.utils.logging import configure_logging
from src.utils.manifests import validate_manifest, write_manifest, read_manifest
from src.utils.metadata import execution_metadata, write_metadata, artifact_metadata
from src.utils.safeguards import check_access


def test_known_hash_and_canonical_config(tmp_path):
    path = tmp_path / 'sample.bin'
    path.write_bytes(b'abc')
    assert file_sha256(path) == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
    assert configuration_sha256({'a': 1, 'b': 2}) == configuration_sha256({'b': 2, 'a': 1})
    with pytest.raises(ValueError):
        configuration_sha256({'invalid': float('nan')})


@pytest.mark.parametrize('content', ['', '{}', '[]', '- a', 'x: 1\nx: 2', 'x: !!python/object:bad {}', 'x: .nan', 'null: value'])
def test_bad_yaml(tmp_path, content):
    path = tmp_path / 'bad.yaml'
    path.write_text(content, encoding='utf-8')
    with pytest.raises((ValueError, yaml.YAMLError)):
        load_yaml(path)


def test_valid_yaml(tmp_path):
    path = tmp_path / 'settings.yaml'
    path.write_text('seed: 42\noutput: artifacts/results\n', encoding='utf-8')
    assert load_yaml(path) == {'seed': 42, 'output': 'artifacts/results'}


def test_protocol_known_requirements():
    p = load_protocol()
    assert p['instrument'] == 'SPY'
    assert p['partitions']['basis'] == 'target_date'
    assert p['partitions']['final_testing'] == ['2016-01-01', '2025-12-31']
    assert p['logistic']['C'] == 1
    assert p['ewma']['decay'] == 0.94
    assert p['bootstrap']['replicates'] == 20000
    assert p['probability_clipping']['epsilon'] == 1e-12
    assert p['inference']['secondary_confidence'] == 0.9875
    assert p['calibration_bins']['count'] == 5
    assert p['recalibration']['regularization'] == 'none'


def leaves(value, path=()):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from leaves(child, path + (key,))
    else:
        yield path


PROTOCOL = load_protocol()


@pytest.mark.parametrize('path', list(leaves(PROTOCOL)), ids=lambda path: '.'.join(path))
def test_every_protocol_leaf_is_frozen(path):
    p = copy.deepcopy(PROTOCOL)
    parent = p
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = '__unauthorized_change__'
    with pytest.raises(ValueError, match='frozen'):
        validate_protocol(p)


@pytest.mark.parametrize('mutation', ['missing', 'extra', 'type'])
def test_protocol_schema_preservation(mutation):
    p = load_protocol()
    if mutation == 'missing':
        p.pop('access')
    elif mutation == 'extra':
        p['development_override'] = True
    else:
        p['logistic']['C'] = True
    with pytest.raises(ValueError):
        validate_protocol(p)


def manifest():
    # Temporary schema fixture, not a generated research dataset or permission grant.
    return dict(dataset_id='test-fixture', dataset_type='synthetic', provider='unit-test',
                instrument='TEST', acquired_at='2026-12-05T00:00:00+00:00',
                coverage_start='2020-01-01', coverage_end='2020-01-02', observations=2,
                adjustment_methodology='fixture only', sha256=hashlib.sha256(b'fixture').hexdigest(),
                permissions=dict(research_use='allowed', storage='allowed', redistribution='denied', evidence='temporary unit test'),
                generation=dict(algorithm='fixture-not-a-DGP', parameters={}, seed=0))


def test_manifest_roundtrip_and_no_overwrite(tmp_path):
    path = tmp_path / 'manifest.json'
    value = manifest()
    assert write_manifest(path, value) == path
    assert read_manifest(path) == value
    with pytest.raises(FileExistsError):
        write_manifest(path, value)


@pytest.mark.parametrize('key,value', [
    ('dataset_type', 'unknown'), ('observations', True), ('observations', 0),
    ('sha256', 'wrong'), ('coverage_end', '1900-01-01'), ('acquired_at', '2026-12-05T00:00:00'),
    ('generation', None), ('permissions', {}), ('instrument', ''), ('provider', None),
])
def test_invalid_manifests(key, value):
    record = manifest()
    record[key] = value
    with pytest.raises(ValueError):
        validate_manifest(record)


def test_manifest_empirical_metadata_is_not_authorization():
    record = manifest()
    record['dataset_type'] = 'empirical'
    record['generation'] = None
    validate_manifest(record)
    with pytest.raises(PermissionError):
        check_access(record['dataset_type'], record['coverage_start'], record['coverage_end'])


def test_manifest_missing_extra_fields():
    for key in manifest():
        record = manifest()
        record.pop(key)
        with pytest.raises(ValueError):
            validate_manifest(record)
    record = manifest()
    record['faculty_authorized'] = True
    with pytest.raises(ValueError):
        validate_manifest(record)


def test_logging(tmp_path):
    path = tmp_path / 'nested' / 'run.log'
    logger = configure_logging(path, 'fts.test')
    logger.info('one')
    configure_logging(path, 'fts.test').info('two')
    assert path.read_text(encoding='utf-8').count('one') == 1
    assert path.read_text(encoding='utf-8').count('two') == 1
    assert not logger.propagate
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


@pytest.mark.parametrize('start,end', [('1993-01-01', '2008-12-31'), ('2015-12-31', '2016-01-01'), ('2016-01-01', '2025-12-31')])
def test_empirical_requests_fail_closed(start, end, monkeypatch):
    monkeypatch.setenv('FACULTY_AUTHORIZED', 'true')
    with pytest.raises(PermissionError):
        check_access('empirical', start, end)


def test_synthetic_full_date_coverage_and_invalid_requests():
    check_access('synthetic', '1993-01-01', '2025-12-31')
    for args in [('unknown', '2020-01-01', '2020-01-02'), ('synthetic', 'bad', '2020-01-01'), ('synthetic', '2021-01-01', '2020-01-01')]:
        with pytest.raises(ValueError):
            check_access(*args)


def test_execution_provenance(tmp_path):
    config = load_protocol()
    m = execution_metadata(config, 42, 'test-fixture', 'a' * 64)
    UUID(m['experiment_id'])
    assert datetime.fromisoformat(m['executed_at']).tzinfo is not None
    assert m['seed'] == 42 and m['configuration_sha256'] == configuration_sha256(config)
    assert m['packages']['PyYAML']
    assert set(m['git']) == {'commit', 'status'}
    path = tmp_path / 'run.json'
    write_metadata(path, m)
    assert json.loads(path.read_text()) == m
    with pytest.raises(FileExistsError):
        write_metadata(path, m)
    with pytest.raises(ValueError):
        execution_metadata(config, True, 'test-fixture', 'a' * 64)


def test_protocol_baseline_matches_frozen_configuration():
    baseline=json.loads((project_root()/"configs/protocol_baseline.json").read_text(encoding="utf8"))
    assert configuration_sha256(load_protocol())==configuration_sha256(baseline)


def test_artifact_integrity_and_provenance(tmp_path):
    path = tmp_path / 'fixture.txt'
    path.write_bytes(b'abc')
    run = execution_metadata(load_protocol(), 0, 'test-fixture', 'a' * 64)
    record = artifact_metadata(path, run, 'infrastructure-test')
    assert record['filename'] == 'fixture.txt' and record['bytes'] == 3
    assert record['sha256'] == 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'
    assert record['experiment_id'] == run['experiment_id']
    assert record['configuration_sha256'] == run['configuration_sha256']
    with pytest.raises(ValueError):
        artifact_metadata(path, {}, 'test')
    with pytest.raises(ValueError):
        artifact_metadata(path, run, '')
