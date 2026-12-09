"""Tests of the AUX_ML2 wrapper (models per Sentinel-1 unit + input normalisation file)."""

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
#: Hs of OCN_TEST_FILE with the AUX_ML2 S1A model (tensorflow 2.15, cwaves 2026.12.4)
EXPECTED_END_TO_END = {"hs": 12.3795, "hs_stdev": 1.8239}


# ---------------------------------------------------------------------- AUX_ML2.yaml
def test_default_aux_ml2_has_all_units():
    models = aux_ml2.load_aux_ml2()
    assert set(models) == set(aux_ml2.SUPPORTED_UNITS)
    for path in models.values():
        assert path.is_file() and path.suffix == ".h5"
        assert path.parent == REPOSITORY / "models"


def test_default_aux_ml2_shares_models_between_units():
    """S1A/S1B share one model and S1C/S1D another one (December 2026 decision)."""
    models = aux_ml2.load_aux_ml2()
    assert models["S1A"] == models["S1B"]
    assert models["S1C"] == models["S1D"]
    assert models["S1A"] != models["S1C"]


def test_aux_ml2_relative_paths_resolved_from_yaml_dir(tmp_path):
    model = tmp_path / "sub" / "model.h5"
    model.parent.mkdir()
    model.write_bytes(b"")
    aux = tmp_path / "AUX_ML2.yaml"
    aux.write_text(yaml.safe_dump({unit: "sub/model.h5" for unit in aux_ml2.SUPPORTED_UNITS}))
    models = aux_ml2.load_aux_ml2(aux)
    assert models["S1D"] == model.resolve()


def test_aux_ml2_env_variable(tmp_path, monkeypatch):
    model = tmp_path / "model.h5"
    model.write_bytes(b"")
    aux = tmp_path / "AUX_ML2.yaml"
    aux.write_text(yaml.safe_dump({unit: str(model) for unit in aux_ml2.SUPPORTED_UNITS}))
    monkeypatch.setenv(aux_ml2.AUX_ML2_ENV_VARIABLE, str(aux))
    assert aux_ml2.select_model_path("s1b") == model.resolve()


def test_aux_ml2_missing_unit(tmp_path):
    model = tmp_path / "model.h5"
    model.write_bytes(b"")
    aux = tmp_path / "AUX_ML2.yaml"
    aux.write_text(yaml.safe_dump({"S1A": str(model)}))
    with pytest.raises(ValueError, match="missing"):
        aux_ml2.load_aux_ml2(aux)


def test_aux_ml2_missing_model_file(tmp_path):
    aux = tmp_path / "AUX_ML2.yaml"
    aux.write_text(yaml.safe_dump({unit: "nope.h5" for unit in aux_ml2.SUPPORTED_UNITS}))
    with pytest.raises(FileNotFoundError):
        aux_ml2.load_aux_ml2(aux)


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


# ---------------------------------------------------------- input_normalisation.yaml
def test_default_normalisation_factors():
    norm = aux_ml2.load_normalisation_factors()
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


def test_normalisation_factors_same_as_legacy_constants():
    """The factors of the file are those of constant.py (used by the 2024 models)."""
    from s1tools.sarhspredictor.constant import normalisation_factors

    norm = aux_ml2.load_normalisation_factors()
    factors = {feat.name: feat.factor for feat in norm.scalar_features}
    assert factors["oswIncidenceAngle"] == normalisation_factors["incidence_angle"]
    assert factors["oswHeading"] == normalisation_factors["heading_angle"]
    assert norm.spectrum_factor == normalisation_factors["oswCartSpecRe"]


def test_normalisation_non_contiguous_features(tmp_path):
    content = yaml.safe_load(open(aux_ml2.DEFAULT_NORMALISATION_PATH, encoding="utf-8"))
    content["features"] = [feat for feat in content["features"] if feat["index"] != 3]
    path = tmp_path / "norm.yaml"
    path.write_text(yaml.safe_dump(content))
    with pytest.raises(ValueError, match="contiguous"):
        aux_ml2.load_normalisation_factors(path)


def test_normalisation_cwave_count_mismatch(tmp_path):
    content = yaml.safe_load(open(aux_ml2.DEFAULT_NORMALISATION_PATH, encoding="utf-8"))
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
    """The AUX_ML2 models give the predictions of the training team on test imagettes.

    The reference file holds normalised features of test imagettes (S1C test
    months and S1D) and the (Hs, Hs stdev) predicted at Ifremer with the
    original training checkpoints.
    """
    pytest.importorskip("tensorflow")
    ref = np.load(REFERENCE_PREDICTIONS)
    models = aux_ml2.load_aux_ml2()
    for unit in aux_ml2.SUPPORTED_UNITS:
        x = ref[f"x_{unit}"].astype(np.float64)
        yhat = aux_ml2.predict_hs(models[unit], x, np.zeros((len(x), 185, 128)))
        np.testing.assert_allclose(yhat, ref[f"yhat_{unit}"], rtol=0, atol=1e-5)


def test_end_to_end_from_ocn_file():
    """End-to-end inference from an OCN file (S1A, WV2) with the AUX_ML2 models."""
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

    ds_hs = aux_ml2.get_hs_inference_from_aux_ml2(OCN_TEST_FILE)
    assert ds_hs.attrs["sentinel1_unit"] == "S1A"
    assert ds_hs["oswTotalHs"].shape == (1, 1)
    hs = float(ds_hs["oswTotalHs"].values.squeeze())
    hs_stdev = float(ds_hs["oswTotalHsStdev"].values.squeeze())
    # value obtained with tensorflow 2.15 when the models were added (December 2026);
    # the 2024 model gives 11.87 m for this imagette (test_predictions_from_ocn.py)
    assert hs == pytest.approx(EXPECTED_END_TO_END["hs"], abs=1e-3)
    assert hs_stdev == pytest.approx(EXPECTED_END_TO_END["hs_stdev"], abs=1e-3)
