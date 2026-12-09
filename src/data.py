"""Provider-neutral validation and manifest-bound synthetic ingestion (Block 1)."""
import hashlib
import io
from pathlib import Path
import numpy as np
import pandas as pd
from .utils.safeguards import check_access
from .utils.hashing import file_sha256, configuration_sha256
from .utils.manifests import read_manifest, write_manifest
from .utils.metadata import execution_metadata, write_metadata, artifact_metadata

PRICE_COLUMNS = ['trading_date', 'adjusted_close']


def validate_prices(prices, *, expected_dates=None, min_observations=2):
    """Reject, never sort/fill/filter. Calendar checks need explicit expected dates."""
    if type(min_observations) is not int or min_observations < 2:
        raise ValueError('Minimum size must be an integer >=2')
    if not isinstance(prices, pd.DataFrame) or list(prices.columns) != PRICE_COLUMNS:
        raise ValueError(f'Price schema must be exactly {PRICE_COLUMNS}')
    if len(prices) < min_observations:
        raise ValueError('Insufficient price observations')
    frame = prices.copy()
    raw = frame.trading_date
    if raw.isna().any() or pd.api.types.is_numeric_dtype(raw):
        raise ValueError('Missing or numeric session dates')
    if not pd.api.types.is_datetime64_any_dtype(raw):
        if not raw.map(lambda x: isinstance(x, str) and len(x) == 10).all():
            raise ValueError('ISO YYYY-MM-DD session dates required')
    try:
        dates = pd.to_datetime(raw, format='%Y-%m-%d', errors='raise')
    except (ValueError, TypeError) as exc:
        raise ValueError('Unparseable session date') from exc
    if dates.dt.tz is not None or not dates.eq(dates.dt.normalize()).all():
        raise ValueError('Timezone-free date-only sessions required')
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError('Dates must be nonmissing, unique and ascending')
    values = frame.adjusted_close
    if (not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values)
            or pd.api.types.is_complex_dtype(values)):
        raise ValueError('Numeric real prices required')
    if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all() or (values <= 0).any():
        raise ValueError('Prices must be finite and strictly positive')
    if expected_dates is not None and not pd.DatetimeIndex(dates).equals(pd.DatetimeIndex(expected_dates)):
        raise ValueError('Missing or unexpected synthetic calendar dates')
    frame['trading_date'] = dates
    frame['adjusted_close'] = values.astype(float)
    return frame


def csv_bytes(frame):
    """Deterministic UTF-8/LF, 17 significant digits; preserve float64 roundtrips."""
    return frame.to_csv(index=False, date_format='%Y-%m-%d', float_format='%.17g',
                        lineterminator='\n').encode('utf-8')


def save_synthetic(dataset, directory, manifest_path):
    """Exclusively create prices, separate truth, manifest and completion receipt.

    Only reproducible allowlisted synthetic generators are accepted. Failed writes
    may leave a partial bundle for inspection; generation.json marks completion.
    """
    from .synthetic import generate_dataset, VERSION
    if dataset.classification not in ('valid', 'edge'):
        raise ValueError('Invalid fixtures cannot enter ordinary storage')
    reference = generate_dataset(dataset.dataset_id, dataset.specification)
    validate_prices(dataset.prices, expected_dates=reference.prices.trading_date)
    if csv_bytes(dataset.prices) != csv_bytes(reference.prices) or csv_bytes(dataset.truth) != csv_bytes(reference.truth):
        raise ValueError('Dataset differs from declared deterministic generation')
    directory, manifest_path = Path(directory), Path(manifest_path)
    if directory.exists() or manifest_path.exists():
        raise FileExistsError('Refusing to replace existing snapshot or manifest')
    directory.mkdir(parents=True)
    price_path, truth_path = directory / 'prices.csv', directory / 'truth.csv'
    for path, frame in [(price_path, dataset.prices), (truth_path, dataset.truth)]:
        with path.open('xb') as stream:
            stream.write(csv_bytes(frame))
    spec = dataset.specification
    run = execution_metadata(spec, spec['seed'], dataset.dataset_id, file_sha256(price_path))
    manifest = dict(dataset_id=dataset.dataset_id, dataset_type='synthetic',
                    provider='local-synthetic', instrument='SYNTHETIC', acquired_at=run['executed_at'],
                    coverage_start=dataset.prices.trading_date.iloc[0].strftime('%Y-%m-%d'),
                    coverage_end=dataset.prices.trading_date.iloc[-1].strftime('%Y-%m-%d'),
                    observations=len(dataset.prices),
                    adjustment_methodology='Synthetic log-return reconstruction; no corporate actions',
                    permissions=dict(research_use='allowed', storage='allowed', redistribution='pending',
                                     evidence='Research-generated synthetic data; redistribution permission review pending'),
                    sha256=run['dataset_sha256'],
                    generation=dict(algorithm=spec['generator'], seed=spec['seed'],
                                    parameters={'specification': spec, 'generator_version': VERSION}))
    write_manifest(manifest_path, manifest)
    receipt = {'execution': run, 'generator_version': VERSION,
               'bit_generator': 'PCG64' if spec['generator'] != 'handcrafted' else 'none (seed 0 unused)',
               'schema': PRICE_COLUMNS, 'calendar': 'synthetic weekdays; not US exchange sessions',
               'price_observations': len(dataset.prices), 'return_observations': len(dataset.truth),
               'classification': dataset.classification,
               'truth_relationship': 'realization_date equals price dates[1:]; verification only, never features',
               'artifacts': [artifact_metadata(path, run, kind) for path, kind in
                             [(price_path, 'forecasting_input'), (truth_path, 'verification_only'),
                              (manifest_path, 'dataset_manifest')]]}
    from .utils.configuration import project_root, load_yaml
    root = project_root()
    receipt['synthetic_configuration_sha256'] = configuration_sha256(load_yaml(root/'configs/synthetic_data.yaml'))
    receipt['dependency_lock_sha256'] = file_sha256(root/'uv.lock')
    receipt['implementation_sha256'] = {name: file_sha256(root/name) for name in
                                        ['src/synthetic.py', 'src/data.py']}
    receipt['initial_conditions'] = {'initial_price': spec['initial_price']}
    if spec['generator']=='ar_garch':
        p=spec['parameters']
        receipt['initial_conditions'].update(previous_return=p['mu'], previous_shock=0.,
            previous_variance=p['omega']/(1-p['alpha']-p['beta']), burn_in=0)
    write_metadata(directory / 'generation.json', receipt)
    return manifest


def load_prices(path: str | Path, *, dataset_type: str,
                requested_start: str, requested_end: str,
                manifest_path: str | Path | None = None) -> pd.DataFrame:
    """Gate access first, bind a manifest to regenerated synthetic observations.

    Caller labels alone never permit ingestion. Whole-snapshot checks precede
    subsetting. This workflow control cannot authenticate human provenance.
    """
    check_access(dataset_type, requested_start, requested_end)
    if manifest_path is None:
        raise ValueError('Synthetic ingestion requires a generation-bound manifest')
    path = Path(path)
    from .utils.configuration import project_root
    if path.resolve().is_relative_to((project_root() / 'data/restricted').resolve()):
        raise PermissionError('Restricted snapshots cannot be labeled synthetic')
    manifest = read_manifest(manifest_path)
    check_access(manifest['dataset_type'], manifest['coverage_start'], manifest['coverage_end'])
    if manifest['dataset_type'] != dataset_type or manifest['provider'] != 'local-synthetic':
        raise ValueError('Synthetic identity mismatch')
    if any(manifest['permissions'][key] != 'allowed' for key in ('research_use', 'storage')):
        raise PermissionError('Research and storage permissions required')
    from .synthetic import generate_dataset, VERSION
    generation = manifest['generation']
    params = generation['parameters']
    if params.get('generator_version') != VERSION:
        raise ValueError('Unsupported generator version')
    spec = params['specification']
    if generation['algorithm'] != spec['generator'] or generation['seed'] != spec['seed']:
        raise ValueError('Manifest generator identity mismatch')
    reference = generate_dataset(manifest['dataset_id'], spec)
    expected_bytes = csv_bytes(reference.prices)
    if hashlib.sha256(expected_bytes).hexdigest() != manifest['sha256']:
        raise ValueError('Manifest is not bound to reproducible synthetic observations')
    start = reference.prices.trading_date.iloc[0].strftime('%Y-%m-%d')
    end = reference.prices.trading_date.iloc[-1].strftime('%Y-%m-%d')
    if (manifest['coverage_start'], manifest['coverage_end'], manifest['observations']) != (start, end, len(reference.prices)):
        raise ValueError('Manifest coverage/count disagrees with generation')
    if requested_start < start or requested_end > end:
        raise ValueError('Requested range outside snapshot coverage')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest['sha256'] or payload != expected_bytes:
        raise ValueError('Snapshot bytes disagree with synthetic manifest')
    frame = pd.read_csv(io.BytesIO(payload), float_precision='round_trip')
    frame = validate_prices(frame, expected_dates=reference.prices.trading_date)
    selected = frame.loc[frame.trading_date.between(requested_start, requested_end)].reset_index(drop=True)
    return validate_prices(selected)
