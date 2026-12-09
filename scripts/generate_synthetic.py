"""Generate only Block 1 synthetic bundles and descriptive verification inventory.

Run from any cwd: python scripts/generate_synthetic.py. Existing files are refused.
No statistical modules from Blocks 2+ are imported or implemented.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, norm
from src.synthetic import generate_dataset, synthetic_settings
from src.data import save_synthetic, load_prices
from src.utils.configuration import project_root
from src.utils.hashing import file_sha256
from src.utils.metadata import write_metadata


def descriptive(x):
    x=np.asarray(x,dtype=float)
    return {'observations':len(x), 'mean':float(x.mean()),
            'standard_deviation_ddof_1':float(x.std(ddof=1)),
            'positive_proportion':float(np.mean(x>0)),
            'lag1_autocorrelation':float(pd.Series(x).autocorr()),
            'lag1_squared_autocorrelation':float(pd.Series(x*x).autocorr()),
            'skewness_bias_corrected':float(skew(x,bias=False)),
            'excess_kurtosis_bias_corrected':float(kurtosis(x,fisher=True,bias=False))}


def main():
    root=project_root()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=root/'data/synthetic/block1-v1')
    parser.add_argument('--manifest-root',type=Path,default=root/'data/manifests')
    parser.add_argument('--inventory',type=Path,default=root/'artifacts/results/block1/verification.json')
    args=parser.parse_args()
    identifiers=list(synthetic_settings()['datasets'])
    # Preflight every target before writing any dataset.
    targets=[args.inventory]+[args.data_root/i for i in identifiers]+[args.manifest_root/f'block1-{i}.json' for i in identifiers]
    if any(p.exists() for p in targets):
        raise FileExistsError('Existing Block 1 outputs found; choose fresh output paths')
    inventory={'scope':'Block 1 synthetic only; descriptive diagnostics, not empirical performance',
               'datasets':{}, 'statistical_diagnostics':{}}
    for identifier in identifiers:
        data=generate_dataset(identifier)
        directory=args.data_root/identifier
        manifest_path=args.manifest_root/f'block1-{identifier}.json'
        manifest=save_synthetic(data,directory,manifest_path)
        loaded=load_prices(directory/'prices.csv',dataset_type='synthetic',manifest_path=manifest_path,
                           requested_start=manifest['coverage_start'],requested_end=manifest['coverage_end'])
        pd.testing.assert_frame_equal(loaded,data.prices)
        inventory['datasets'][identifier]={'directory':str(directory),'manifest':str(manifest_path),
            'price_observations':len(data.prices),'return_observations':len(data.truth),
            'prices_sha256':manifest['sha256'],'truth_sha256':file_sha256(directory/'truth.csv'),
            'classification':data.classification}
        if identifier in ('S1','S2'):
            inventory['statistical_diagnostics'][identifier]=descriptive(data.truth.generated_return)
            if identifier=='S2':
                truth=data.truth
                inventory['statistical_diagnostics']['S2_innovations']=descriptive(truth.standardized_innovation)
                inventory['statistical_diagnostics']['S2_conditional_volatility']={
                    'min':float(truth.conditional_std_dev.min()),'max':float(truth.conditional_std_dev.max()),
                    'mean':float(truth.conditional_std_dev.mean()),
                    'std_ddof_1':float(truth.conditional_std_dev.std(ddof=1))}
    inventory['theoretical_references']={'S1_probability':float(norm.cdf(.05)),
        'S2_stationary_shock_variance':.000002/(1-.08-.90),
        'S2_stationary_return_variance':.000002/((1-.08-.90)*(1-.10**2)),
        'S2_initial_previous_variance':.0001,'S2_first_generated_variance':.000092,
        'S3.3_future_EWMA_next_variance_after_return_26':.000006,
        'S3.3_future_EWMA_next_volatility':math.sqrt(.000006)}
    write_metadata(args.inventory,inventory)
    print(json.dumps(inventory,indent=2))


if __name__=='__main__':
    main()
