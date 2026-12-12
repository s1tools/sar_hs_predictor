"""AUX_ML2 support test of the total Hs (TotalHS) model, IPF >= 4.20 (proposal).

Copied by ``s1tools.sarhspredictor.aux_ml2_product`` in
``MMM_AUX_ML2_*.SAFE/support/test/ths-models/``, next to the test OCN files.
Same structure as ``test_ipf639.py`` of the current AUX_ML2: the files and the
expected values are read in the ``TotalHS`` block of ``data/mmm-aux-ml2.json``.
The difference is the input normalization file given with the model.

Run from anywhere: ``pytest MMM_AUX_ML2_*.SAFE/support/test/ths-models/test_ipf_ths_models.py``.
"""

import json
import os
from glob import glob

import numpy as np
import pytest

from s1tools.sarhspredictor.aux_ml2 import ipf_get_hs_inference_from_aux_ml2


@pytest.mark.parametrize("mode", ["wv1", "wv2"])
def test_hs_predictions_from_ocn_file(mode):
    """Hs and Hs stdev of the test file of the beam are the expected values of TotalHS."""
    ml2_root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    aux_json = glob(os.path.join(ml2_root_path, "data", "*-aux-ml2.json"))[0]
    with open(aux_json, "r") as fd:
        data = json.load(fd)["Models"]["TotalHS"]

    model_dir = os.path.join(ml2_root_path, "data", data["Dir"])
    expected_values = data["test"][mode]["expected_value"]
    input_test_dataset = os.path.join(os.path.dirname(__file__), data["test"][mode]["reference"])

    actual_ds_hs_predictions = ipf_get_hs_inference_from_aux_ml2(
        input_test_dataset,
        path_model=os.path.join(model_dir, data[mode]["h5"]),
        path_normalization=os.path.join(model_dir, data[mode]["normalization"]),
    )

    # test Hs
    assert np.allclose(
        actual_ds_hs_predictions["oswTotalHs"].values, expected_values["hs"], atol=1e-02
    )
    # test Hs STD
    assert np.allclose(
        actual_ds_hs_predictions["oswTotalHsStdev"].values, expected_values["hs_std"], atol=1e-02
    )
