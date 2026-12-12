"""Tests of the AUX_ML2 wrapper (models per Sentinel-1 unit + input normalisation file)."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from s1tools.sarhspredictor import aux_ml2

REPOSITORY = Path(__file__).resolve().parents[1]
REFERENCE_DATA = Path(__file__).resolve().parent / "referencedata"
OCN_TEST_FILE = (
    REFERENCE_DATA
    / "S1A_WV_OCN__2SSV_20231003T122250_20231003T124111_050600_061886_3197.SAFE"
    / "measurement"
    / "s1a-wv2-ocn-vv-20231003t122403-20231003t122406-050600-061886-006.nc"
)
#: features and predictions of the training team (see test/referencedata/README.md)
REFERENCE_PREDICTIONS = REFERENCE_DATA / "aux_ml2_reference_predictions_20261130.npz"
#: Hs of OCN_TEST_FILE with the S1A/S1B model (tensorflow 2.15, cwaves 2026.12.4)
EXPECTED_END_TO_END = {"hs": 12.3795, "hs_stdev": 1.8239}


# ------------------------------------------------------------ models_per_unit.yaml
def _write_table(tmp_path, entries):
    table = tmp_path / "models_per_unit.yaml"
    table.write_text(yaml.safe_dump(entries))
    return table


def test_default_models_per_unit_has_all_units():
    models = aux_ml2.load_models_per_unit()
    assert set(models) == set(aux_ml2.SUPPORTED_UNITS)
    for unit_model in models.values():
        assert unit_model.h5.is_file() and unit_model.h5.suffix == ".h5"
        assert unit_model.h5.parent == REPOSITORY / "models"
        assert unit_model.normalization == aux_ml2.DEFAULT_NORMALISATION_PATH


def test_default_models_per_unit_shares_models_between_units():
    """S1A/S1B share one model and S1C/S1D another one (December 2026 decision)."""
    models = aux_ml2.load_models_per_unit()
    assert models["S1A"] == models["S1B"]
    assert models["S1C"] == models["S1D"]
    assert models["S1A"].h5 != models["S1C"].h5


def test_models_per_unit_relative_paths_resolved_from_yaml_dir(tmp_path):
    model = tmp_path / "sub" / "model.h5"
    model.parent.mkdir()
    model.write_bytes(b"")
    norm = tmp_path / "norm.json"
    norm.write_text("{}")
    table = _write_table(
        tmp_path,
        {u: {"h5": "sub/model.h5", "normalization": "norm.json"} for u in aux_ml2.SUPPORTED_UNITS},
    )
    models = aux_ml2.load_models_per_unit(table)
    assert models["S1D"] == aux_ml2.UnitModel(h5=model.resolve(), normalization=norm.resolve())


def test_models_per_unit_plain_string_uses_default_normalization(tmp_path):
    model = tmp_path / "model.h5"
    model.write_bytes(b"")
    table = _write_table(tmp_path, {u: "model.h5" for u in aux_ml2.SUPPORTED_UNITS})
    models = aux_ml2.load_models_per_unit(table)
    assert models["S1A"].normalization == aux_ml2.DEFAULT_NORMALISATION_PATH


def test_models_per_unit_env_variable(tmp_path, monkeypatch):
    model = tmp_path / "model.h5"
    model.write_bytes(b"")
    table = _write_table(tmp_path, {u: {"h5": str(model)} for u in aux_ml2.SUPPORTED_UNITS})
    monkeypatch.setenv(aux_ml2.MODELS_PER_UNIT_ENV_VARIABLE, str(table))
    assert aux_ml2.select_unit_model("s1b").h5 == model.resolve()


def test_models_per_unit_missing_unit(tmp_path):
    model = tmp_path / "model.h5"
    model.write_bytes(b"")
    table = _write_table(tmp_path, {"S1A": {"h5": str(model)}})
    with pytest.raises(ValueError, match="missing"):
        aux_ml2.load_models_per_unit(table)


def test_models_per_unit_missing_files(tmp_path):
    table = _write_table(tmp_path, {u: {"h5": "nope.h5"} for u in aux_ml2.SUPPORTED_UNITS})
    with pytest.raises(FileNotFoundError, match="model of"):
        aux_ml2.load_models_per_unit(table)
    model = tmp_path / "model.h5"
    model.write_bytes(b"")
    table = _write_table(
        tmp_path,
        {u: {"h5": "model.h5", "normalization": "nope.json"} for u in aux_ml2.SUPPORTED_UNITS},
    )
    with pytest.raises(FileNotFoundError, match="normalization of"):
        aux_ml2.load_models_per_unit(table)


@pytest.mark.parametrize(
    "name, unit",
    [
        ("s1a-wv2-ocn-vv-20231003t122403-20231003t122406-050600-061886-006.nc", "S1A"),
        ("/some/dir/s1c-wv1-ocn-vv-20250801t005044-20250801t005047-003456-006e8f-001.nc", "S1C"),
        ("s1d-wv2-ocn-vv-20260601t000000-20260601t000003-001234-001234-002.nc", "S1D"),
    ],
)
def test_unit_from_measurement_path(name, unit):
    assert aux_ml2.unit_from_measurement_path(name) == unit


def test_unit_from_measurement_path_invalid():
    with pytest.raises(ValueError):
        aux_ml2.unit_from_measurement_path("rs2-wv2-ocn.nc")


# ------------------------------------------------------------- normalization files
NORMALISATION_FILES = [aux_ml2.DEFAULT_NORMALISATION_PATH, aux_ml2.SOURCE_NORMALISATION_PATH]


@pytest.mark.parametrize("path", NORMALISATION_FILES, ids=["json", "yaml"])
def test_normalisation_factors(path):
    norm = aux_ml2.load_normalisation_factors(path)
    assert norm.n_features == 26
    assert [feat.name for feat in norm.scalar_features] == [
        "oswNrcs",
        "oswNv",
        "oswIncidenceAngle",
        "oswHeading",
        "oswSkew",
        "oswKurt",
    ]
    factors = {feat.name: feat.factor for feat in norm.scalar_features}
    assert factors == {
        "oswNrcs": None,
        "oswNv": None,
        "oswIncidenceAngle": 38.0,
        "oswHeading": 360.0,
        "oswSkew": None,
        "oswKurt": None,
    }
    assert (norm.cwave_first_index, norm.cwave_count, norm.cwave_factor) == (6, 20, None)
    assert norm.spectrum_name == "oswCartSpecRe"
    assert norm.spectrum_shape == (185, 128, 1)
    assert norm.spectrum_factor == 2000.0
    assert norm.ocn_selection == {"oswLag": 2, "oswAzSize": 0, "oswRaSize": 0}
    new = norm.cwave_settings("new_cwave")
    assert (new["wavelength_min_m"], new["wavelength_max_m"], new["Nk"], new["Nphi"]) == (
        25,
        600,
        4,
        5,
    )


def test_json_normalisation_has_only_new_cwave():
    norm = aux_ml2.load_normalisation_factors()
    assert norm.default_cwave_flavour == "new_cwave"
    assert norm.cwave_settings()["library_version"] == "2026.12.4"
    yaml_norm = aux_ml2.load_normalisation_factors(aux_ml2.SOURCE_NORMALISATION_PATH)
    assert {"old_cwave", "new_cwave"} <= set(yaml_norm.cwave)
    assert yaml_norm.default_cwave_flavour == "new_cwave"


def test_json_normalisation_matches_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((REPOSITORY / "aux_ml2" / "ths-models.schema.json").read_text())
    jsonschema.validate(json.loads(aux_ml2.DEFAULT_NORMALISATION_PATH.read_text()), schema)


def test_env_variable_normalisation(monkeypatch):
    monkeypatch.setenv(aux_ml2.NORMALISATION_ENV_VARIABLE, str(aux_ml2.SOURCE_NORMALISATION_PATH))
    assert aux_ml2.load_normalisation_factors().source_path == aux_ml2.SOURCE_NORMALISATION_PATH


def test_normalisation_factors_same_as_legacy_constants():
    """The factors of the file are those of constant.py (used by the 2024 models)."""
    from s1tools.sarhspredictor.constant import normalisation_factors

    norm = aux_ml2.load_normalisation_factors()
    factors = {feat.name: feat.factor for feat in norm.scalar_features}
    assert factors["oswIncidenceAngle"] == normalisation_factors["incidence_angle"]
    assert factors["oswHeading"] == normalisation_factors["heading_angle"]
    assert norm.spectrum_factor == normalisation_factors["oswCartSpecRe"]


def _json_content():
    return json.loads(aux_ml2.DEFAULT_NORMALISATION_PATH.read_text())


def _write_json(tmp_path, content):
    path = tmp_path / "norm.json"
    path.write_text(json.dumps(content))
    return path


def test_json_normalisation_wrong_length(tmp_path):
    content = _json_content()
    content["divisor"] = content["divisor"][:-1]
    with pytest.raises(ValueError, match="nr_features"):
        aux_ml2.load_normalisation_factors(_write_json(tmp_path, content))


def test_json_normalisation_non_contiguous_cwave(tmp_path):
    content = _json_content()
    content["features_source"][3], content["features_source"][10] = "cwave", "ocn"
    with pytest.raises(ValueError, match="contiguous"):
        aux_ml2.load_normalisation_factors(_write_json(tmp_path, content))


def test_json_normalisation_cwave_count_mismatch(tmp_path):
    content = _json_content()
    content["cwave"]["Nk"] = 3
    with pytest.raises(ValueError, match="Nk"):
        aux_ml2.load_normalisation_factors(_write_json(tmp_path, content))


def test_json_normalisation_bad_divisor_and_scaler(tmp_path):
    content = _json_content()
    content["divisor"][2] = 0.0
    with pytest.raises(ValueError, match="> 0"):
        aux_ml2.load_normalisation_factors(_write_json(tmp_path, content))
    content = _json_content()
    content["scaler_name"] = "minmax"
    with pytest.raises(ValueError, match="scaler"):
        aux_ml2.load_normalisation_factors(_write_json(tmp_path, content))


def test_json_normalisation_cwave_divisors(tmp_path):
    content = _json_content()
    content["divisor"][6:] = [2.0] * 20
    assert aux_ml2.load_normalisation_factors(_write_json(tmp_path, content)).cwave_factor == 2.0
    content["divisor"][6] = 4.0
    factor = aux_ml2.load_normalisation_factors(_write_json(tmp_path, content)).cwave_factor
    np.testing.assert_array_equal(factor, [4.0] + [2.0] * 19)


def test_yaml_normalisation_non_contiguous_features(tmp_path):
    content = yaml.safe_load(open(aux_ml2.SOURCE_NORMALISATION_PATH, encoding="utf-8"))
    content["features"] = [feat for feat in content["features"] if feat["index"] != 3]
    path = tmp_path / "norm.yaml"
    path.write_text(yaml.safe_dump(content))
    with pytest.raises(ValueError, match="contiguous"):
        aux_ml2.load_normalisation_factors(path)


def test_yaml_normalisation_cwave_count_mismatch(tmp_path):
    content = yaml.safe_load(open(aux_ml2.SOURCE_NORMALISATION_PATH, encoding="utf-8"))
    content["cwave"]["new_cwave"]["Nk"] = 3
    path = tmp_path / "norm.yaml"
    path.write_text(yaml.safe_dump(content))
    with pytest.raises(ValueError, match="Nk"):
        aux_ml2.load_normalisation_factors(path)


def test_build_model_inputs_applies_factors():
    xr = pytest.importorskip("xarray")
    norm = aux_ml2.load_normalisation_factors()
    with xr.open_dataset(OCN_TEST_FILE) as ds:
        cwave = np.arange(20, dtype=float)
        x_hlf, x_spec = aux_ml2.build_model_inputs(ds, cwave, norm)
        cell = ds.isel(oswLag=2, oswAzSize=0, oswRaSize=0)
        assert x_hlf.shape == (1, 26) and x_spec.shape == (1, 185, 128)
        assert x_hlf[0, 0] == pytest.approx(float(cell["oswNrcs"]))
        assert x_hlf[0, 2] == pytest.approx(float(cell["oswIncidenceAngle"]) / 38.0)
        assert x_hlf[0, 3] == pytest.approx(float(cell["oswHeading"]) / 360.0)
        np.testing.assert_array_equal(x_hlf[0, 6:], cwave)
        np.testing.assert_allclose(x_spec[0], cell["oswCartSpecRe"].values / 2000.0)


# ------------------------------------------------------------------ inference tests
def test_models_reproduce_training_predictions():
    """The models give the predictions of the training team on test imagettes.

    The reference file holds normalised features of test imagettes (S1C test
    months and S1D) and the (Hs, Hs stdev) predicted at Ifremer with the
    original training checkpoints.
    """
    pytest.importorskip("tensorflow")
    ref = np.load(REFERENCE_PREDICTIONS)
    models = aux_ml2.load_models_per_unit()
    for unit in aux_ml2.SUPPORTED_UNITS:
        x = ref[f"x_{unit}"].astype(np.float64)
        yhat = aux_ml2.predict_hs(models[unit].h5, x, np.zeros((len(x), 185, 128)))
        np.testing.assert_allclose(yhat, ref[f"yhat_{unit}"], rtol=0, atol=1e-5)


def test_end_to_end_from_ocn_file():
    """End-to-end inference from an OCN file (S1A, WV2) with the model of its unit."""
    pytest.importorskip("tensorflow")
    pytest.importorskip("cwaves")
    import xarray as xr
    from cwaves import compute_cwaves
    from cwaves.client import ocn_cartesian_spectrum

    norm = aux_ml2.load_normalisation_factors()
    with xr.open_dataset(OCN_TEST_FILE) as ds:
        cwave = aux_ml2.compute_new_cwaves(ds, norm)
        direct = compute_cwaves(
            ocn_cartesian_spectrum(ds, lag=2),
            cwave_wlmin=25,
            cwave_wlmax=600,
            cwave_Nk=4,
            cwave_Nphi=5,
            part="modulus",
        )
    np.testing.assert_array_equal(cwave, direct.transpose("k_gp", "phi_hf").values.ravel())

    ds_hs = aux_ml2.get_hs_inference_per_unit(OCN_TEST_FILE)
    assert ds_hs.attrs["sentinel1_unit"] == "S1A"
    assert ds_hs["oswTotalHs"].shape == (1, 1)
    hs = float(ds_hs["oswTotalHs"].values.squeeze())
    hs_stdev = float(ds_hs["oswTotalHsStdev"].values.squeeze())
    # value obtained with tensorflow 2.15 when the models were added (December 2026);
    # the 2024 model gives 11.87 m for this imagette (test_predictions_from_ocn.py)
    assert hs == pytest.approx(EXPECTED_END_TO_END["hs"], abs=1e-3)
    assert hs_stdev == pytest.approx(EXPECTED_END_TO_END["hs_stdev"], abs=1e-3)


def test_ipf_entry_point_json_and_yaml_identical():
    """The IPF entry point gives the same Hs with the JSON and the YAML normalization."""
    pytest.importorskip("tensorflow")
    pytest.importorskip("cwaves")
    model = aux_ml2.load_models_per_unit()["S1A"].h5
    results = [
        aux_ml2.ipf_get_hs_inference_from_aux_ml2(OCN_TEST_FILE, model, path)
        for path in NORMALISATION_FILES
    ]
    assert results[0].attrs["normalization"] == aux_ml2.DEFAULT_NORMALISATION_PATH.name
    for name in ("oswTotalHs", "oswTotalHsStdev"):
        np.testing.assert_array_equal(results[0][name].values, results[1][name].values)
    assert float(results[0]["oswTotalHs"].values.squeeze()) == pytest.approx(
        EXPECTED_END_TO_END["hs"], abs=1e-3
    )


def test_ipf_entry_point_rejects_old_cwave(tmp_path):
    content = json.loads(aux_ml2.DEFAULT_NORMALISATION_PATH.read_text())
    content["cwave"]["flavour"] = "old_cwave"
    path = tmp_path / "norm.json"
    path.write_text(json.dumps(content))
    with pytest.raises(NotImplementedError, match="old_cwave"):
        aux_ml2.ipf_get_hs_inference_from_aux_ml2(OCN_TEST_FILE, "model.h5", path)
