import copy
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.data import load_prices, save_synthetic, csv_bytes
from src.synthetic import generate_dataset, synthetic_settings
from src.utils.configuration import project_root
from src.utils.hashing import file_sha256, configuration_sha256


def bundle(tmp_path, dataset_id='S3.1'):
    data=generate_dataset(dataset_id)
    directory=tmp_path/'snapshot'; manifest=tmp_path/'manifest.json'
    record=save_synthetic(data,directory,manifest)
    return data,directory,manifest,record


@pytest.mark.parametrize('dataset_id', list(synthetic_settings()['datasets']))
def test_save_load_manifest_and_truth_separation(tmp_path,dataset_id):
    data,directory,manifest,record=bundle(tmp_path,dataset_id)
    frame=load_prices(directory/'prices.csv',manifest_path=manifest,dataset_type='synthetic',
                      requested_start=record['coverage_start'],requested_end=record['coverage_end'])
    pd.testing.assert_frame_equal(frame,data.prices)
    assert list(frame)==['trading_date','adjusted_close']
    receipt=json.loads((directory/'generation.json').read_text(encoding='utf8'))
    assert receipt['execution']['configuration_sha256']==configuration_sha256(data.specification)
    assert receipt['execution']['packages']['numpy']
    assert receipt['return_observations']==len(frame)-1
    assert receipt['execution']['seed']==data.specification['seed']
    for item in receipt['artifacts']:
        path=manifest if item['kind']=='dataset_manifest' else directory/item['filename']
        assert item['sha256']==file_sha256(path)
    truth=pd.read_csv(directory/'truth.csv',float_precision='round_trip')
    np.testing.assert_array_equal(truth.generated_return,data.truth.generated_return)
    with pytest.raises(FileExistsError): save_synthetic(data,directory,manifest)


def test_file_hashes_reproduce_across_bundles(tmp_path):
    data=generate_dataset('S2')
    for name in ['first','second']:
        save_synthetic(data,tmp_path/name,tmp_path/(name+'.json'))
    for name in ['prices.csv','truth.csv']:
        assert file_sha256(tmp_path/'first'/name)==file_sha256(tmp_path/'second'/name)
    # Timestamps and execution UUIDs are intentionally distinct metadata.
    assert (tmp_path/'first/generation.json').read_bytes()!=(tmp_path/'second/generation.json').read_bytes()


@pytest.mark.parametrize('mutation', ['empirical','permissions','checksum','count','coverage',
                                    'seed','algorithm','version','provider','specification'])
def test_manifest_mismatch_before_snapshot_read(tmp_path,monkeypatch,mutation):
    _,directory,manifest,record=bundle(tmp_path)
    if mutation=='empirical': record['dataset_type']='empirical'; record['generation']=None
    elif mutation=='permissions': record['permissions']['research_use']='pending'
    elif mutation=='checksum': record['sha256']='a'*64
    elif mutation=='count': record['observations']+=1
    elif mutation=='coverage': record['coverage_end']='2000-03-28'
    elif mutation=='seed': record['generation']['seed']=9
    elif mutation=='algorithm': record['generation']['algorithm']='external'
    elif mutation=='version': record['generation']['parameters']['generator_version']='bad'
    elif mutation=='provider': record['provider']='unapproved'
    elif mutation=='specification': record['generation']['parameters']['specification']['initial_price']=101.
    manifest.write_text(json.dumps(record),encoding='utf8')
    def forbidden(*a,**kw): raise AssertionError('Snapshot opened before manifest checks')
    monkeypatch.setattr(Path,'read_bytes',forbidden)
    with pytest.raises((ValueError,PermissionError)):
        load_prices(directory/'prices.csv',dataset_type='synthetic',manifest_path=manifest,
                    requested_start='2000-01-03',requested_end='2000-03-27')


def test_corrupt_snapshot_and_subrange(tmp_path):
    data,directory,manifest,record=bundle(tmp_path)
    frame=load_prices(directory/'prices.csv',dataset_type='synthetic',manifest_path=manifest,
                      requested_start='2000-01-10',requested_end='2000-01-14')
    assert len(frame)==5
    with (directory/'prices.csv').open('ab') as stream: stream.write(b'corruption')
    with pytest.raises(ValueError,match='bytes'):
        load_prices(directory/'prices.csv',dataset_type='synthetic',manifest_path=manifest,
                    requested_start='2000-01-10',requested_end='2000-01-14')


def test_empirical_and_missing_manifest_never_open_files(monkeypatch):
    def forbidden(*a,**kw): raise AssertionError('Unexpected file read')
    monkeypatch.setattr(Path,'open',forbidden)
    for start,end in [('1993-01-01','2000-01-01'),('2016-01-01','2025-12-31')]:
        with pytest.raises(PermissionError):
            load_prices('not-read.csv',dataset_type='empirical',requested_start=start,requested_end=end,
                        manifest_path='not-read.json')
    with pytest.raises(ValueError,match='manifest'):
        load_prices('not-read.csv',dataset_type='synthetic',requested_start='2000-01-01',requested_end='2001-01-01')
    with pytest.raises(PermissionError,match='Restricted'):
        load_prices(project_root()/'data/restricted/not-read.csv',dataset_type='synthetic',
                    requested_start='2000-01-01',requested_end='2001-01-01',manifest_path='not-read.json')
