"""Hs inference driven by the ``AUX_ML2`` model table and the input normalisation file.

This module is the *wrapper* layer used to run the WV total Hs neural networks
from a Sentinel-1 WV OCN measurement file. It does not change the neural
network inference itself (:func:`~s1tools.sarhspredictor.load_hs_wv_keras_model.load_wv_model`,
:class:`~s1tools.sarhspredictor.generator.DataGenerator` and ``model.predict``):
it only decides **which model** to use and **how to build its inputs**, from two
configuration files shipped with the repository:

``models/AUX_ML2.yaml``
    One model file per Sentinel-1 unit (keys ``S1A``, ``S1B``, ``S1C``,
    ``S1D``). The paths are relative to the directory of the YAML file. See
    :func:`load_aux_ml2`.

``sar_features_normalisation_factors/input_normalisation.yaml``
    Order of the 26 scalar inputs of the network, their normalisation factors
    (``x_model = x_ocn / factor``), the factor of the spectrum input, the OCN
    lag / cell selection and the CWAVE settings. See
    :func:`load_normalisation_factors`.

The models referenced by ``AUX_ML2.yaml`` since December 2026 take the **new
CWAVE** parameters as input, computed with the ``cwaves`` library
(https://github.com/s1tools/CWAVES, release ``2026.12.4``, PyPI ``cwaves``).
``cwaves`` is an optional dependency, imported only when the CWAVE are
computed by :func:`compute_new_cwaves`.

Typical use (the paths default to the files of the repository)::

    from s1tools.sarhspredictor.aux_ml2 import get_hs_inference_from_aux_ml2

    ds_hs = get_hs_inference_from_aux_ml2(
        "s1c-wv2-ocn-vv-20250801t005044-...-001.nc",
        aux_ml2_path="/path/to/models/AUX_ML2.yaml",
        normalisation_path="/path/to/sar_features_normalisation_factors/input_normalisation.yaml",
    )
    ds_hs["oswTotalHs"], ds_hs["oswTotalHsStdev"]
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import xarray as xr
import yaml

PathLike = Union[str, "os.PathLike[str]"]

#: Sentinel-1 units that must be present in ``AUX_ML2.yaml``.
SUPPORTED_UNITS: Tuple[str, ...] = ("S1A", "S1B", "S1C", "S1D")

#: Root of the git repository (``src/s1tools/sarhspredictor/aux_ml2.py`` -> 3 levels up).
#: The configuration files are stored outside of the python package, next to
#: ``config.yaml`` and the ``models`` directory.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]

#: Environment variable that overrides the default ``AUX_ML2.yaml`` path.
AUX_ML2_ENV_VARIABLE = "SAR_HS_PREDICTOR_AUX_ML2_PATH"
#: Environment variable that overrides the default normalisation file path.
NORMALISATION_ENV_VARIABLE = "SAR_HS_PREDICTOR_NORMALISATION_PATH"

#: Default ``AUX_ML2.yaml`` of the repository.
DEFAULT_AUX_ML2_PATH = _REPOSITORY_ROOT / "models" / "AUX_ML2.yaml"
#: Default input normalisation file of the repository.
DEFAULT_NORMALISATION_PATH = (
    _REPOSITORY_ROOT / "sar_features_normalisation_factors" / "input_normalisation.yaml"
)

#: Name of the CWAVE settings block used by the models of ``AUX_ML2.yaml``.
DEFAULT_CWAVE_FLAVOUR = "new_cwave"


# --------------------------------------------------------------------------------------
# AUX_ML2.yaml
# --------------------------------------------------------------------------------------
def _resolve_path(path: Optional[PathLike], env_variable: str, default: Path) -> Path:
    """Return ``path``, else the path of ``env_variable``, else ``default``.

    Args:
        path: path given by the caller (has priority when not ``None``).
        env_variable: name of the environment variable read when ``path`` is ``None``.
        default: path used when neither ``path`` nor the environment variable is set.

    Returns:
        The selected path, made absolute.
    """
    if path is None:
        path = os.environ.get(env_variable, default)
    return Path(path).expanduser().resolve()


def load_aux_ml2(aux_ml2_path: Optional[PathLike] = None) -> Dict[str, Path]:
    """Read ``AUX_ML2.yaml`` and return the absolute model path of each Sentinel-1 unit.

    The file is a flat mapping ``unit -> model file``. Relative model paths are
    resolved from the directory of the YAML file, so the ``models`` directory
    can be moved as a whole (e.g. into an IPF auxiliary file)::

        S1A: S1_WV_oswCartSpec_hs_NN_model_S1A_S1B_scratch_newCWAVE_20261130_seed0.h5
        S1B: S1_WV_oswCartSpec_hs_NN_model_S1A_S1B_scratch_newCWAVE_20261130_seed0.h5
        S1C: S1_WV_oswCartSpec_hs_NN_model_S1C_finetune_newCWAVE_20261130_val_loss_0.039.h5
        S1D: S1_WV_oswCartSpec_hs_NN_model_S1C_finetune_newCWAVE_20261130_val_loss_0.039.h5

    Args:
        aux_ml2_path: path of the YAML file. Defaults to the environment variable
            ``SAR_HS_PREDICTOR_AUX_ML2_PATH``, else to ``models/AUX_ML2.yaml`` of
            the repository.

    Returns:
        Mapping ``{"S1A": Path, "S1B": Path, "S1C": Path, "S1D": Path}``.

    Raises:
        FileNotFoundError: if the YAML file or one of the model files does not exist.
        ValueError: if the file is not a mapping or a unit of :data:`SUPPORTED_UNITS`
            is missing.
    """
    aux_ml2_path = _resolve_path(aux_ml2_path, AUX_ML2_ENV_VARIABLE, DEFAULT_AUX_ML2_PATH)
    if not aux_ml2_path.is_file():
        raise FileNotFoundError(f"AUX_ML2 file not found: {aux_ml2_path}")
    with open(aux_ml2_path, "r", encoding="utf-8") as stream:
        content = yaml.safe_load(stream)
    if not isinstance(content, dict):
        raise ValueError(f"{aux_ml2_path} must contain a mapping unit -> model file")
    missing = [unit for unit in SUPPORTED_UNITS if unit not in content]
    if missing:
        raise ValueError(f"{aux_ml2_path}: missing Sentinel-1 unit(s) {missing}")
    models = {}
    for unit, model_file in content.items():
        model_path = Path(model_file).expanduser()
        if not model_path.is_absolute():
            model_path = aux_ml2_path.parent / model_path
        model_path = model_path.resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"{aux_ml2_path}: model of {unit} not found: {model_path}")
        models[str(unit).upper()] = model_path
    logging.debug("AUX_ML2 %s: %s", aux_ml2_path, models)
    return models


def unit_from_measurement_path(measurement_file_path: PathLike) -> str:
    """Return the Sentinel-1 unit (``S1A``, ``S1B``, ``S1C`` or ``S1D``) of an OCN file.

    The unit is read from the first 3 characters of the measurement file name,
    e.g. ``s1c-wv2-ocn-vv-20250801t005044-...nc`` -> ``S1C``.

    Args:
        measurement_file_path: path of a Sentinel-1 WV OCN measurement NetCDF file.

    Returns:
        The upper-case unit acronym.

    Raises:
        ValueError: if the unit is not one of :data:`SUPPORTED_UNITS`.
    """
    unit = os.path.basename(str(measurement_file_path))[0:3].upper()
    if unit not in SUPPORTED_UNITS:
        raise ValueError(
            f"cannot get the Sentinel-1 unit from {measurement_file_path} "
            f"(got {unit!r}, expected one of {SUPPORTED_UNITS})"
        )
    return unit


def select_model_path(unit: str, aux_ml2_path: Optional[PathLike] = None) -> Path:
    """Return the model file to use for a Sentinel-1 unit, according to ``AUX_ML2.yaml``.

    Args:
        unit: Sentinel-1 unit, e.g. ``"S1C"`` (case insensitive).
        aux_ml2_path: path of ``AUX_ML2.yaml`` (see :func:`load_aux_ml2`).

    Returns:
        Absolute path of the ``.h5`` Keras model.

    Raises:
        ValueError: if the unit is not listed in ``AUX_ML2.yaml``.
    """
    models = load_aux_ml2(aux_ml2_path)
    unit = unit.upper()
    if unit not in models:
        raise ValueError(f"no model for {unit} in AUX_ML2 (units: {sorted(models)})")
    return models[unit]


# --------------------------------------------------------------------------------------
# input_normalisation.yaml
# --------------------------------------------------------------------------------------
@dataclass
class ScalarFeature:
    """One scalar input of the network, read from an OCN variable.

    Attributes:
        index: position of the feature in the input vector.
        name: name of the OCN variable (e.g. ``oswIncidenceAngle``).
        factor: normalisation factor (``x_model = x_ocn / factor``); ``None``
            when the value is used as read in the OCN product.
    """

    index: int
    name: str
    factor: Optional[float] = None

    def normalise(self, value: np.ndarray) -> np.ndarray:
        """Apply the normalisation of this feature.

        Args:
            value: value(s) read in the OCN product.

        Returns:
            ``value / factor``, or ``value`` unchanged when there is no factor.
        """
        if self.factor is None:
            return value
        return value / self.factor


@dataclass
class NormalisationFactors:
    """Content of ``input_normalisation.yaml``: how to build the inputs of the network.

    Attributes:
        scalar_features: the OCN scalar inputs (6 in the current models).
        cwave_first_index: index of the first CWAVE parameter in the input vector.
        cwave_count: number of CWAVE parameters (``Nk * Nphi`` = 20).
        cwave_factor: normalisation factor of the CWAVE (``None``: used as computed).
        spectrum_name: OCN variable fed to the spectrum input (``oswCartSpecRe``).
        spectrum_shape: shape of the spectrum input, ``[185, 128, 1]``.
        spectrum_factor: normalisation factor of the spectrum input.
        ocn_selection: ``isel`` indexers applied to the OCN dataset
            (``oswLag``, ``oswAzSize``, ``oswRaSize``).
        cwave: CWAVE settings by flavour (``old_cwave``, ``new_cwave``).
        source_path: path of the YAML file that was read.
        raw: the whole YAML content, for information.
    """

    scalar_features: List[ScalarFeature]
    cwave_first_index: int
    cwave_count: int
    cwave_factor: Optional[float]
    spectrum_name: str
    spectrum_shape: Tuple[int, ...]
    spectrum_factor: Optional[float]
    ocn_selection: Dict[str, int]
    cwave: Dict[str, Any]
    source_path: Optional[Path] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def n_features(self) -> int:
        """Number of scalar inputs of the network (OCN scalars + CWAVE)."""
        return len(self.scalar_features) + self.cwave_count

    def cwave_settings(self, flavour: str = DEFAULT_CWAVE_FLAVOUR) -> Dict[str, Any]:
        """Return the CWAVE settings of a flavour.

        Args:
            flavour: ``"new_cwave"`` (models of ``AUX_ML2.yaml``) or ``"old_cwave"``.

        Returns:
            The settings block of the YAML file (``wavelength_min_m``,
            ``wavelength_max_m``, ``Nk``, ``Nphi``, ...).

        Raises:
            KeyError: if the flavour is not described in the file.
        """
        if flavour not in self.cwave:
            raise KeyError(f"CWAVE flavour {flavour!r} not in {self.source_path}")
        return self.cwave[flavour]


def _parse_index(index: Any) -> Tuple[int, int]:
    """Parse the ``index`` of a feature entry: ``3`` or a range ``"6-25"``.

    Args:
        index: integer index, or a string ``"first-last"`` (inclusive range).

    Returns:
        ``(first, last)`` indexes (equal for a single feature).

    Raises:
        ValueError: if the index cannot be parsed.
    """
    if isinstance(index, int):
        return index, index
    try:
        first, last = (int(part) for part in str(index).split("-"))
    except ValueError as error:
        raise ValueError(f"invalid feature index {index!r}") from error
    return first, last


def _factor(value: Any) -> Optional[float]:
    """Convert a YAML factor (number or ``null``) to ``float`` or ``None``."""
    return None if value is None else float(value)


def load_normalisation_factors(
    normalisation_path: Optional[PathLike] = None,
) -> NormalisationFactors:
    """Read ``input_normalisation.yaml``.

    Expected content (``version: 1``, written by the training team, see the
    file itself for the comments)::

        ocn_selection: {oswLag: 2, oswAzSize: 0, oswRaSize: 0}
        features:
          - {index: 0, name: oswNrcs,           factor: null}
          - {index: 1, name: oswNv,             factor: null}
          - {index: 2, name: oswIncidenceAngle, factor: 38.0}
          - {index: 3, name: oswHeading,        factor: 360.0}
          - {index: 4, name: oswSkew,           factor: null}
          - {index: 5, name: oswKurt,           factor: null}
          - {index: 6-25, name: cwave_1..cwave_20, factor: null}
        spectrum_input: {name: oswCartSpecRe, shape: [185, 128, 1], factor: 2000.0}
        cwave:
          new_cwave: {wavelength_min_m: 25, wavelength_max_m: 600, Nk: 4, Nphi: 5, ...}

    The entry whose index is a range is the block of CWAVE parameters; the
    other entries are OCN variables. If the format of the file changes, this
    function is the only place to adapt.

    Args:
        normalisation_path: path of the YAML file. Defaults to the environment
            variable ``SAR_HS_PREDICTOR_NORMALISATION_PATH``, else to
            ``sar_features_normalisation_factors/input_normalisation.yaml`` of
            the repository.

    Returns:
        The parsed :class:`NormalisationFactors`.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the features are not contiguous from index 0, or if the
            number of CWAVE does not match ``Nk * Nphi`` of the CWAVE settings.
    """
    normalisation_path = _resolve_path(
        normalisation_path, NORMALISATION_ENV_VARIABLE, DEFAULT_NORMALISATION_PATH
    )
    if not normalisation_path.is_file():
        raise FileNotFoundError(f"normalisation file not found: {normalisation_path}")
    with open(normalisation_path, "r", encoding="utf-8") as stream:
        content = yaml.safe_load(stream)

    scalar_features = []
    cwave_block = None
    expected_index = 0
    for entry in sorted(content["features"], key=lambda item: _parse_index(item["index"])[0]):
        first, last = _parse_index(entry["index"])
        if first != expected_index:
            raise ValueError(
                f"{normalisation_path}: features must be contiguous from 0, "
                f"index {first} found where {expected_index} was expected"
            )
        if last > first:
            if cwave_block is not None:
                raise ValueError(f"{normalisation_path}: only one CWAVE block is supported")
            cwave_block = (first, last - first + 1, _factor(entry.get("factor")))
        else:
            scalar_features.append(
                ScalarFeature(
                    index=first, name=str(entry["name"]), factor=_factor(entry.get("factor"))
                )
            )
        expected_index = last + 1
    if cwave_block is None:
        raise ValueError(f"{normalisation_path}: no CWAVE block (index range) in features")

    cwave = content.get("cwave", {})
    for flavour in ("old_cwave", "new_cwave"):
        if flavour in cwave:
            n_cwave = int(cwave[flavour]["Nk"]) * int(cwave[flavour]["Nphi"])
            if n_cwave != cwave_block[1]:
                raise ValueError(
                    f"{normalisation_path}: {flavour} Nk*Nphi={n_cwave} but "
                    f"{cwave_block[1]} CWAVE features are declared"
                )

    spectrum = content.get("spectrum_input", {})
    factors = NormalisationFactors(
        scalar_features=scalar_features,
        cwave_first_index=cwave_block[0],
        cwave_count=cwave_block[1],
        cwave_factor=cwave_block[2],
        spectrum_name=str(spectrum.get("name", "oswCartSpecRe")),
        spectrum_shape=tuple(int(size) for size in spectrum.get("shape", [185, 128, 1])),
        spectrum_factor=_factor(spectrum.get("factor")),
        ocn_selection={str(key): int(val) for key, val in content["ocn_selection"].items()},
        cwave=cwave,
        source_path=normalisation_path,
        raw=content,
    )
    logging.debug("normalisation factors read from %s", normalisation_path)
    return factors


# --------------------------------------------------------------------------------------
# Inputs of the network
# --------------------------------------------------------------------------------------
def compute_new_cwaves(
    ds_ocn: xr.Dataset, normalisation: NormalisationFactors, flavour: str = DEFAULT_CWAVE_FLAVOUR
) -> np.ndarray:
    """Compute the new CWAVE parameters of one WV imagette with the ``cwaves`` library.

    This is exactly the computation used to train the models of ``AUX_ML2.yaml``::

        cwaves.compute_cwaves(
            ocn_cartesian_spectrum(ds, lag=2),
            cwave_wlmin=25, cwave_wlmax=600, cwave_Nk=4, cwave_Nphi=5, part="modulus",
        )

    ``ocn_cartesian_spectrum`` takes ``oswCartSpecRe + 1j * oswCartSpecIm`` of
    the selected lag / cell on its native sinh grid, with the wavenumbers
    ``oswKx / oswGroundRngSize`` and ``oswKy / oswAziSize`` (rad/m). The 20
    values are returned in the order of the ``(k_gp, phi_hf)`` array flattened
    in C order, as in the training datasets.

    Args:
        ds_ocn: the OCN measurement dataset, **before** any lag / cell selection.
        normalisation: the parsed normalisation file (gives the lag, the cell and
            the CWAVE settings).
        flavour: CWAVE settings block to use (default ``"new_cwave"``).

    Returns:
        The CWAVE parameters, shape ``(normalisation.cwave_count,)``, float64.

    Raises:
        ImportError: if the ``cwaves`` library is not installed.
    """
    try:
        from cwaves import compute_cwaves
        from cwaves.client import ocn_cartesian_spectrum
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise ImportError(
            "the new CWAVE need the 'cwaves' library (pip install cwaves==2026.12.4, "
            "https://github.com/s1tools/CWAVES)"
        ) from error

    settings = normalisation.cwave_settings(flavour)
    selection = normalisation.ocn_selection
    spectrum = ocn_cartesian_spectrum(
        ds_ocn,
        lag=selection.get("oswLag", 2),
        iaz=selection.get("oswAzSize", 0),
        ira=selection.get("oswRaSize", 0),
    )
    cwave = compute_cwaves(
        spectrum,
        cwave_wlmin=float(settings["wavelength_min_m"]),
        cwave_wlmax=float(settings["wavelength_max_m"]),
        cwave_Nk=int(settings["Nk"]),
        cwave_Nphi=int(settings["Nphi"]),
        part=settings.get("part", "modulus"),
    )
    cwave = np.asarray(cwave.transpose("k_gp", "phi_hf").values, dtype=np.float64).ravel()
    if cwave.size != normalisation.cwave_count:
        raise ValueError(f"{cwave.size} CWAVE computed, {normalisation.cwave_count} expected")
    return cwave


def build_model_inputs(
    ds_ocn: xr.Dataset, cwave: np.ndarray, normalisation: NormalisationFactors
) -> Tuple[np.ndarray, np.ndarray]:
    """Build the two inputs of the network for one WV imagette.

    Args:
        ds_ocn: the OCN measurement dataset, before any lag / cell selection.
        cwave: the CWAVE parameters of the imagette (see :func:`compute_new_cwaves`).
        normalisation: the parsed normalisation file.

    Returns:
        ``(x_hlf, x_spec)``:

        * ``x_hlf``: scalar inputs, shape ``(1, n_features)`` (26), in the order of
          the normalisation file, each OCN scalar divided by its factor;
        * ``x_spec``: spectrum input, shape ``(1, 185, 128)``, ``oswCartSpecRe``
          of the selected lag / cell divided by its factor. This input is part of
          the architecture but is not connected to the output.
    """
    ds_cell = ds_ocn.isel(
        {dim: idx for dim, idx in normalisation.ocn_selection.items() if dim in ds_ocn.dims}
    )
    x_hlf = np.empty((1, normalisation.n_features), dtype=np.float64)
    for feature in normalisation.scalar_features:
        value = float(np.asarray(ds_cell[feature.name].values).squeeze())
        x_hlf[0, feature.index] = feature.normalise(value)
    cwave = np.asarray(cwave, dtype=np.float64).ravel()
    if normalisation.cwave_factor is not None:
        cwave = cwave / normalisation.cwave_factor
    first = normalisation.cwave_first_index
    x_hlf[0, first : first + normalisation.cwave_count] = cwave

    spectrum = np.asarray(ds_cell[normalisation.spectrum_name].values, dtype=np.float64).squeeze()
    if normalisation.spectrum_factor is not None:
        spectrum = spectrum / normalisation.spectrum_factor
    x_spec = spectrum.reshape((1,) + tuple(normalisation.spectrum_shape[:2]))
    return x_hlf, x_spec


def predict_hs(path_model: PathLike, x_hlf: np.ndarray, x_spec: np.ndarray) -> np.ndarray:
    """Run the network on prepared inputs (unchanged inference of the library).

    The model is loaded with
    :func:`~s1tools.sarhspredictor.load_hs_wv_keras_model.load_wv_model` and fed
    through :class:`~s1tools.sarhspredictor.generator.DataGenerator`, as in
    :func:`~s1tools.sarhspredictor.predict_hs_from_wv_ocn_cartesian_xspec.ipf_get_hs_inference_from_cartesian_xspectra`.

    Args:
        path_model: path of the ``.h5`` Keras model.
        x_hlf: scalar inputs, shape ``(n, 26)``.
        x_spec: spectrum inputs, shape ``(n, 185, 128)``.

    Returns:
        Array of shape ``(n, 2)``: Hs (m) and its standard deviation (m).
    """
    # imported here so that the configuration helpers above do not need tensorflow
    from s1tools.sarhspredictor.generator import DataGenerator
    from s1tools.sarhspredictor.load_hs_wv_keras_model import load_wv_model

    targets = np.full((len(x_hlf), 1), np.nan)  # the altimeter Hs is not needed to predict
    data_wv = DataGenerator(x_hlf=x_hlf, x_spectra=x_spec, y_set=targets, batch_size=128)
    model_wv = load_wv_model(model_tag=None, path_model=str(path_model))
    return np.asarray(model_wv.predict(data_wv, verbose=0))


def _osw_hs_dataset(hs: float, hs_stdev: float) -> xr.Dataset:
    """Pack Hs and its standard deviation as the OSW variables of the OCN product.

    Args:
        hs: total significant wave height (m).
        hs_stdev: standard deviation of the total significant wave height (m).

    Returns:
        Dataset with ``oswTotalHs`` and ``oswTotalHsStdev``, dims
        ``(oswRaSize, oswAzSize)`` of size 1, as the other inference functions.
    """
    ds = xr.Dataset()
    ds["oswTotalHs"] = xr.DataArray(
        np.array([hs]).reshape(1, 1),
        dims=["oswRaSize", "oswAzSize"],
        attrs={"long_name": "Total significant wave height", "units": "m"},
    )
    ds["oswTotalHsStdev"] = xr.DataArray(
        np.array([hs_stdev]).reshape(1, 1),
        dims=["oswRaSize", "oswAzSize"],
        attrs={"long_name": "Standard deviation of total significant wave height", "units": "m"},
    )
    return ds


def get_hs_inference_from_aux_ml2(
    measurement_file_path: PathLike,
    aux_ml2_path: Optional[PathLike] = None,
    normalisation_path: Optional[PathLike] = None,
    cwave_flavour: str = DEFAULT_CWAVE_FLAVOUR,
) -> xr.Dataset:
    """Predict ``oswTotalHs`` / ``oswTotalHsStdev`` of one WV OCN imagette with AUX_ML2.

    Steps:

    1. the Sentinel-1 unit is read from the file name and the model of this unit
       is taken from ``AUX_ML2.yaml`` (:func:`select_model_path`);
    2. the normalisation file gives the order and the factors of the inputs
       (:func:`load_normalisation_factors`);
    3. the CWAVE are computed from ``oswCartSpecRe/Im`` (:func:`compute_new_cwaves`);
    4. the inputs are built (:func:`build_model_inputs`) and the network is run
       (:func:`predict_hs`).

    Args:
        measurement_file_path: path of a Sentinel-1 WV OCN measurement NetCDF file.
        aux_ml2_path: path of ``AUX_ML2.yaml`` (default: the file of the repository,
            or ``$SAR_HS_PREDICTOR_AUX_ML2_PATH``).
        normalisation_path: path of ``input_normalisation.yaml`` (default: the file
            of the repository, or ``$SAR_HS_PREDICTOR_NORMALISATION_PATH``).
        cwave_flavour: CWAVE settings of the normalisation file to use. The models
            of ``AUX_ML2.yaml`` need ``"new_cwave"`` (default).

    Returns:
        Dataset with ``oswTotalHs`` and ``oswTotalHsStdev`` (m), dims
        ``(oswRaSize, oswAzSize)`` of size 1.
    """
    unit = unit_from_measurement_path(measurement_file_path)
    path_model = select_model_path(unit, aux_ml2_path)
    normalisation = load_normalisation_factors(normalisation_path)
    logging.debug("%s: unit %s, model %s", measurement_file_path, unit, path_model)
    with xr.open_dataset(measurement_file_path) as ds_ocn:
        if cwave_flavour == "new_cwave":
            cwave = compute_new_cwaves(ds_ocn, normalisation, flavour=cwave_flavour)
        else:
            raise NotImplementedError(
                f"CWAVE flavour {cwave_flavour!r}: only 'new_cwave' is used by the AUX_ML2 models; "
                "the old CWAVE models are run with get_hs_inference_from_cartesian_xspectra"
            )
        x_hlf, x_spec = build_model_inputs(ds_ocn, cwave, normalisation)
    logging.debug("x_hlf: %s", x_hlf)
    yhat = predict_hs(path_model, x_hlf, x_spec)[0]  # 2 columns: Hs and Hs stdev
    ds = _osw_hs_dataset(float(yhat[0]), float(yhat[1]))
    ds.attrs.update(
        {
            "sentinel1_unit": unit,
            "hs_model": path_model.name,
            "cwave_flavour": cwave_flavour,
        }
    )
    return ds
