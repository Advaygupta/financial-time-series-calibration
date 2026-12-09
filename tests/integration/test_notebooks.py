"""Execute all demonstrations in fresh project kernels and verify plotted values."""
import asyncio,sys
import numpy as np
import pytest
from pathlib import Path
from src.utils.configuration import project_root

@pytest.mark.parametrize("name",["00_synthetic_data","01_returns_and_features","02_forecasting_models"])
def test_fresh_kernel_demonstration(name,tmp_path,target_snapshot_root):
    import nbformat
    from nbclient import NotebookClient
    notebook=nbformat.read(project_root()/"notebooks"/(name+".ipynb"),as_version=4)
    assert all(c.execution_count is None and not c.outputs for c in notebook.cells if c.cell_type=="code")
    if target_snapshot_root!=project_root():
        for c in notebook.cells:
            if c.cell_type=="code":c.source=c.source.replace("root = project_root()",f"root = __import__('pathlib').Path({str(target_snapshot_root)!r})")
    assertion="assert __import__('sys').executable == "+repr(sys.executable)
    if name=="02_forecasting_models":
        assertion+="\nfrom src.gaussian import gaussian_components\nfrom scipy.stats import norm\nfor axis,key in zip(axes,['S1','S2']):\n    d=demonstrations[key]\n    for line,column in zip(axis.lines,['p_H','p_L','p_G']):\n        np.testing.assert_array_equal(line.get_ydata(),d['probabilities'][column])\n        np.testing.assert_array_equal(pd.to_datetime(line.get_xdata()),d['dates'])\n    c=gaussian_components(d['prediction_features'],d['gaussian_scaler'],d['gaussian_model'])\n    pd.testing.assert_frame_equal(c,d['components'],check_exact=True)\n    np.testing.assert_allclose(c.p_G,norm.cdf(c.conditional_mean/c.ewma_volatility),rtol=0,atol=0)\nfor axis,column in zip(component_axes,['conditional_mean','ewma_volatility']):\n    np.testing.assert_array_equal(axis.lines[0].get_ydata(),demonstrations['S2']['components'][column])\nnp.testing.assert_array_equal(density_axis.lines[0].get_ydata(),norm.pdf(density_x,loc=point.conditional_mean,scale=point.ewma_volatility))\nassert abs(norm.sf(0,loc=point.conditional_mean,scale=point.ewma_volatility)-point.p_G)<2e-16\n"
    notebook.cells.append(nbformat.v4.new_code_cell(assertion))
    policy=asyncio.get_event_loop_policy()
    try:
        if sys.platform=="win32":asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        executed=NotebookClient(notebook,timeout=180,kernel_name="python3",resources={"metadata":{"path":str(tmp_path)}}).execute()
    finally:asyncio.set_event_loop_policy(policy)
    for c in executed.cells:
        for o in c.get("outputs",[]):
            assert o.output_type!="error"
            assert not(o.output_type=="stream" and o.name=="stderr" and o.text.strip())
