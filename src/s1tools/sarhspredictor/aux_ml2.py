"""Total Hs (``TotalHS``) inference of the AUX_ML2 models, with explicit input normalization.

This module is the *wrapper* layer used to run the WV total Hs neural networks
from a Sentinel-1 WV OCN measurement file. It does not change the neural
network inference itself (:func:`~s1tools.sarhspredictor.load_hs_wv_keras_model.load_wv_model`,
:class:`~s1tools.sarhspredictor.generator.DataGenerator` and ``model.predict``):
it only builds the inputs of the network from **a model file and a
normalization file given as arguments**.

Two entry points:

:func:`ipf_get_hs_inference_from_aux_ml2`
    For the IPF. Both files are taken from the ``AUX_ML2`` product of the
    mission (``data/ths-models/``, listed in the ``TotalHS`` block of
    ``data/mmm-aux-ml2.json``): no table, no default path, no unit guess. It
    replaces ``ipf_get_hs_inference_from_cartesian_xspectra(measurement, path_model)``
    of the 2024 model, whose normalization is hard-coded.

:func:`get_hs_inference_per_unit`
    For the users of the repository. The model and the normalization of the
    unit (read from the file name) are taken from ``models/models_per_unit.yaml``
    (:func:`load_models_per_unit`).

Normalization files (:func:`load_normalisation_factors`):

``sar_features_normalisation_factors/s1-wv-heteroskedastic-normalization-g20261130.json``
    Format proposed for ``AUX_ML2`` (schema ``aux_ml2/ths-models.schema.json``):
    order of the 26 scalar inputs, their divisor (``x_model = x / divisor``),
    the divisor of the spectrum input, the OCN lag / cell selection and the
    CWAVE settings.

``sar_features_normalisation_factors/input_normalisation.yaml``
    The same content, as written by the training team (kept as the source,
    still readable).

The December 2026 models take the **new CWAVE** parameters as input, computed
with the ``cwaves`` library (https://github.com/s1tools/CWAVES, release
``2026.12.4``, PyPI ``cwaves``). ``cwaves`` is an optional dependency,
imported only when the CWAVE are computed by :func:`compute_new_cwaves`.

Typical use in the IPF::

    from s1tools.sarhspredictor.aux_ml2 import ipf_get_hs_inference_from_aux_ml2

    ds_hs = ipf_get_hs_inference_from_aux_ml2(
        "s1c-wv2-ocn-vv-20250801t013906-...-018.nc",
        path_model=".../data/ths-models/s1c-wv-heteroskedastic-g20261130.h5",
        path_normalization=".../data/ths-models/s1c-wv-heteroskedastic-normalization-g20261130.json",
    )
    ds_hs["oswTotalHs"], ds_hs["oswTotalHsStdev"]
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import xarray as xr
import yaml

PathLike = Union[str, "os.PathLike[str]"]

#: Sentinel-1 units that must be present in ``models_per_unit.yaml``.
SUPPORTED_UNITS: Tuple[str, ...] = ("S1A", "S1B", "S1C", "S1D")

#: Root of the git repository (``src/s1tools/sarhspredictor/aux_ml2.py`` -> 3 levels up).
#: The configuration files are stored outside of the python package, next to
#: ``config.yaml`` and the ``models`` directory.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]

#: Environment variable that overrides the default ``models_per_unit.yaml`` path.
MODELS_PER_UNIT_ENV_VARIABLE = "SAR_HS_PREDICTOR_MODELS_PER_UNIT_PATH"
#: Environment variable that overrides the default normalization file path.
NORMALISATION_ENV_VARIABLE = "SAR_HS_PREDICTOR_NORMALISATION_PATH"

#: Default table of the models per unit of the repository.
DEFAULT_MODELS_PER_UNIT_PATH = _REPOSITORY_ROOT / "models" / "models_per_unit.yaml"
#: Directory of the normalization files of the repository.
NORMALISATION_DIRECTORY = _REPOSITORY_ROOT / "sar_features_normalisation_factors"
#: Default input normalization file (JSON format proposed for AUX_ML2).
DEFAULT_NORMALISATION_PATH = (
    NORMALISATION_DIRECTORY / "s1-wv-heteroskedastic-normalization-g20261130.json"
)
#: Normalization file written by the training team (same content, YAML).
SOURCE_NORMALISATION_PATH = NORMALISATION_DIRECTORY / "input_normalisation.yaml"

#: Name of the CWAVE settings used by the December 2026 models.
DEFAULT_CWAVE_FLAVOUR = "new_cwave"


# --------------------------------------------------------------------------------------
# models_per_unit.yaml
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


@dataclass(frozen=True)
class UnitModel:
    """Files used for one Sentinel-1 unit.

    Attributes:
        h5: Keras HDF5 model file.
        normalization: input normalization file (JSON, or the YAML of the training team).
    """

    h5: Path
    normalization: Path


def _existing_file(table_path: Path, value: Any, what: str) -> Path:
    """Resolve a file of the table relatively to the table and check that it exists.

    Args:
        table_path: path of ``models_per_unit.yaml``.
        value: path read in the table (absolute, or relative to the table).
        what: description of the file, for the error message.

    Returns:
        The absolute path.

    Raises:
        FileNotFoundError: if the file does not exist.
    """
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = table_path.parent / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{table_path}: {what} not found: {path}")
    return path


def load_models_per_unit(models_per_unit_path: Optional[PathLike] = None) -> Dict[str, UnitModel]:
    """Read ``models_per_unit.yaml``: the model and normalization files of each unit.

    Each unit has the keys ``h5`` and ``normalization`` (as the models of the
    ``OceanPrecipitationRate`` block of ``mmm-aux-ml2.json``)::

        S1C:
          h5: S1_WV_oswCartSpec_hs_NN_model_S1C_finetune_newCWAVE_20261130_val_loss_0.039.h5
          normalization: ../sar_features_normalisation_factors/s1-wv-...-g20261130.json

    A plain string is also accepted (``S1C: model.h5``): the normalization is
    then :data:`DEFAULT_NORMALISATION_PATH`. Relative paths are resolved from
    the directory of the YAML file.

    This table is a repository helper: in the IPF, the unit is selected by the
    ``AUX_ML2`` product of the mission (see :mod:`s1tools.sarhspredictor.aux_ml2_product`).

    Args:
        models_per_unit_path: path of the YAML file. Defaults to the environment
            variable ``SAR_HS_PREDICTOR_MODELS_PER_UNIT_PATH``, else to
            ``models/models_per_unit.yaml`` of the repository.

    Returns:
        Mapping ``{"S1A": UnitModel, "S1B": ..., "S1C": ..., "S1D": ...}``.

    Raises:
        FileNotFoundError: if the YAML file or one of the files it lists does not exist.
        ValueError: if the file is not a mapping, a unit of :data:`SUPPORTED_UNITS`
            is missing or an entry has no ``h5``.
    """
    table_path = _resolve_path(
        models_per_unit_path, MODELS_PER_UNIT_ENV_VARIABLE, DEFAULT_MODELS_PER_UNIT_PATH
    )
    if not table_path.is_file():
        raise FileNotFoundError(f"models per unit file not found: {table_path}")
    with open(table_path, "r", encoding="utf-8") as stream:
        content = yaml.safe_load(stream)
    if not isinstance(content, dict):
        raise ValueError(f"{table_path} must contain a mapping unit -> {{h5, normalization}}")
    missing = [unit for unit in SUPPORTED_UNITS if unit not in content]
    if missing:
        raise ValueError(f"{table_path}: missing Sentinel-1 unit(s) {missing}")
    models = {}
    for unit, entry in content.items():
        if not isinstance(entry, dict):
            entry = {"h5": entry, "normalization": DEFAULT_NORMALISATION_PATH}
        if "h5" not in entry:
            raise ValueError(f"{table_path}: no 'h5' for {unit}")
        models[str(unit).upper()] = UnitModel(
            h5=_existing_file(table_path, entry["h5"], f"model of {unit}"),
            normalization=_existing_file(
                table_path,
                entry.get("normalization", DEFAULT_NORMALISATION_PATH),
                f"normalization of {unit}",
            ),
        )
    logging.debug("models per unit %s: %s", table_path, models)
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


def select_unit_model(unit: str, models_per_unit_path: Optional[PathLike] = None) -> UnitModel:
    """Return the model and normalization files of a Sentinel-1 unit.

    Args:
        unit: Sentinel-1 unit, e.g. ``"S1C"`` (case insensitive).
        models_per_unit_path: path of ``models_per_unit.yaml`` (see
            :func:`load_models_per_unit`).

    Returns:
        The :class:`UnitModel` of the unit.

    Raises:
        ValueError: if the unit is not listed in the table.
    """
    models = load_models_per_unit(models_per_unit_path)
    unit = unit.upper()
    if unit not in models:
        raise ValueError(f"no model for {unit} (units: {sorted(models)})")
    return models[unit]


# --------------------------------------------------------------------------------------
# Input normalization files (JSON for AUX_ML2, YAML of the training team)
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
    """Content of a normalization file: how to build the inputs of the network.

    Attributes:
        scalar_features: the OCN scalar inputs (6 in the current models).
        cwave_first_index: index of the first CWAVE parameter in the input vector.
        cwave_count: number of CWAVE parameters (``Nk * Nphi`` = 20).
        cwave_factor: normalisation factor of the CWAVE: ``None`` (used as computed),
            one number, or one number per CWAVE parameter.
        spectrum_name: OCN variable fed to the spectrum input (``oswCartSpecRe``).
        spectrum_shape: shape of the spectrum input, ``[185, 128, 1]``.
        spectrum_factor: normalisation factor of the spectrum input.
        ocn_selection: ``isel`` indexers applied to the OCN dataset
            (``oswLag``, ``oswAzSize``, ``oswRaSize``).
        cwave: CWAVE settings by flavour (``old_cwave``, ``new_cwave``); a JSON
            file describes only the flavour of its model.
        source_path: path of the file that was read.
        raw: the whole content of the file, for information.
    """

    scalar_features: List[ScalarFeature]
    cwave_first_index: int
    cwave_count: int
    cwave_factor: Optional[Union[float, np.ndarray]]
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

    @property
    def default_cwave_flavour(self) -> str:
        """CWAVE flavour of the model: the only one of the file, else ``"new_cwave"``."""
        if len(self.cwave) == 1:
            return next(iter(self.cwave))
        return DEFAULT_CWAVE_FLAVOUR

    def cwave_settings(self, flavour: Optional[str] = None) -> Dict[str, Any]:
        """Return the CWAVE settings of a flavour.

        Args:
            flavour: ``"new_cwave"`` (December 2026 models) or ``"old_cwave"``;
                ``None``: :attr:`default_cwave_flavour`.

        Returns:
            The settings (``wavelength_min_m``, ``wavelength_max_m``, ``Nk``,
            ``Nphi``, ``part``, ...).

        Raises:
            KeyError: if the flavour is not described in the file.
        """
        if flavour is None:
            flavour = self.default_cwave_flavour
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
    """Read an input normalization file (JSON or YAML, chosen by the file extension).

    * ``.json``: format proposed for ``AUX_ML2`` (:func:`_load_normalisation_json`,
      schema ``aux_ml2/ths-models.schema.json``);
    * ``.yaml`` / ``.yml``: file of the training team (:func:`_load_normalisation_yaml`).

    Both give the same :class:`NormalisationFactors` for the December 2026 models.

    Args:
        normalisation_path: path of the file. Defaults to the environment variable
            ``SAR_HS_PREDICTOR_NORMALISATION_PATH``, else to
            :data:`DEFAULT_NORMALISATION_PATH`.

    Returns:
        The parsed :class:`NormalisationFactors`.

    Raises:
        FileNotFoundError: if the file does not exist.
        ValueError: if the content is not consistent (see the two readers).
    """
    normalisation_path = _resolve_path(
        normalisation_path, NORMALISATION_ENV_VARIABLE, DEFAULT_NORMALISATION_PATH
    )
    if not normalisation_path.is_file():
        raise FileNotFoundError(f"normalisation file not found: {normalisation_path}")
    if normalisation_path.suffix.lower() == ".json":
        factors = _load_normalisation_json(normalisation_path)
    else:
        factors = _load_normalisation_yaml(normalisation_path)
    logging.debug("normalisation factors read from %s", normalisation_path)
    return factors


def _load_normalisation_json(normalisation_path: Path) -> NormalisationFactors:
    """Read a JSON normalization file (format proposed for ``AUX_ML2``).

    Content (schema ``aux_ml2/ths-models.schema.json``, close to the scalers of
    the ``HsWindSea`` models)::

        {
          "scaler_name": "divisor",
          "nr_features": 26,
          "features_names_order": ["oswNrcs", "oswNv", "oswIncidenceAngle", ..., "cwave_20"],
          "features_source": ["ocn", ..., "cwave", ...],
          "divisor": [1.0, 1.0, 38.0, 360.0, 1.0, 1.0, 1.0, ...],
          "spectrum_input": {"name": "oswCartSpecRe", "shape": [185, 128, 1], "divisor": 2000.0},
          "ocn_selection": {"oswLag": 2, "oswAzSize": 0, "oswRaSize": 0},
          "cwave": {"flavour": "new_cwave", "library": "cwaves", "library_version": "2026.12.4",
                    "part": "modulus", "wavelength_min_m": 25.0, "wavelength_max_m": 600.0,
                    "Nk": 4, "Nphi": 5}
        }

    ``x_model = x / divisor``. The ``ocn`` features are OCN variables, the
    ``cwave`` features must be one contiguous block of ``Nk * Nphi`` values.

    Args:
        normalisation_path: path of the JSON file.

    Returns:
        The parsed :class:`NormalisationFactors`.

    Raises:
        ValueError: if the lists do not have ``nr_features`` items, a divisor is not
            strictly positive, the CWAVE block is not contiguous or its size is
            not ``Nk * Nphi``.
    """
    with open(normalisation_path, "r", encoding="utf-8") as stream:
        content = json.load(stream)
    if content.get("scaler_name") != "divisor":
        raise ValueError(f"{normalisation_path}: unsupported scaler {content.get('scaler_name')!r}")
    n_features = int(content["nr_features"])
    names = [str(name) for name in content["features_names_order"]]
    sources = [str(source) for source in content["features_source"]]
    divisors = [float(value) for value in content["divisor"]]
    if not len(names) == len(sources) == len(divisors) == n_features:
        raise ValueError(
            f"{normalisation_path}: features_names_order, features_source and divisor "
            f"must have nr_features={n_features} items"
        )
    if min(divisors) <= 0:
        raise ValueError(f"{normalisation_path}: divisors must be > 0")

    scalar_features = []
    cwave_indexes = []
    for index, (name, source, divisor) in enumerate(zip(names, sources, divisors)):
        if source == "ocn":
            factor = None if divisor == 1.0 else divisor
            scalar_features.append(ScalarFeature(index=index, name=name, factor=factor))
        elif source == "cwave":
            cwave_indexes.append(index)
        else:
            raise ValueError(f"{normalisation_path}: unknown source {source!r} for {name}")
    if not cwave_indexes or cwave_indexes != list(
        range(cwave_indexes[0], cwave_indexes[0] + len(cwave_indexes))
    ):
        raise ValueError(f"{normalisation_path}: the cwave features must be one contiguous block")

    cwave = dict(content["cwave"])
    if int(cwave["Nk"]) * int(cwave["Nphi"]) != len(cwave_indexes):
        raise ValueError(
            f"{normalisation_path}: Nk*Nphi={int(cwave['Nk']) * int(cwave['Nphi'])} but "
            f"{len(cwave_indexes)} cwave features are declared"
        )
    cwave_divisors = np.array([divisors[index] for index in cwave_indexes])
    if np.all(cwave_divisors == 1.0):
        cwave_factor = None
    elif np.all(cwave_divisors == cwave_divisors[0]):
        cwave_factor = float(cwave_divisors[0])
    else:
        cwave_factor = cwave_divisors

    spectrum = content["spectrum_input"]
    return NormalisationFactors(
        scalar_features=scalar_features,
        cwave_first_index=cwave_indexes[0],
        cwave_count=len(cwave_indexes),
        cwave_factor=cwave_factor,
        spectrum_name=str(spectrum["name"]),
        spectrum_shape=tuple(int(size) for size in spectrum["shape"]),
        spectrum_factor=_factor(spectrum["divisor"]),
        ocn_selection={str(key): int(val) for key, val in content["ocn_selection"].items()},
        cwave={str(cwave.get("flavour", DEFAULT_CWAVE_FLAVOUR)): cwave},
        source_path=normalisation_path,
        raw=content,
    )


def _load_normalisation_yaml(normalisation_path: Path) -> NormalisationFactors:
    """Read ``input_normalisation.yaml``, the file of the training team.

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
    other entries are OCN variables.

    Args:
        normalisation_path: path of the YAML file.

    Returns:
        The parsed :class:`NormalisationFactors`.

    Raises:
        ValueError: if the features are not contiguous from index 0, or if the
            number of CWAVE does not match ``Nk * Nphi`` of the CWAVE settings.
    """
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
    return factors


# --------------------------------------------------------------------------------------
# Inputs of the network
# --------------------------------------------------------------------------------------
def compute_new_cwaves(
    ds_ocn: xr.Dataset, normalisation: NormalisationFactors, flavour: Optional[str] = None
) -> np.ndarray:
    """Compute the new CWAVE parameters of one WV imagette with the ``cwaves`` library.

    This is exactly the computation used to train the December 2026 models::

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
        flavour: CWAVE settings block to use (default: the flavour of the file,
            see :attr:`NormalisationFactors.default_cwave_flavour`).

    Returns:
        The CWAVE parameters, shape ``(normalisation.cwave_count,)``, float64.

    A warning is logged if the installed ``cwaves`` is not the
    ``library_version`` of the normalization file.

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
    expected_version = settings.get("library_version")
    installed_version = _installed_cwaves_version()
    if expected_version and installed_version != str(expected_version):
        logging.warning(
            "cwaves %s installed, the model was trained with cwaves %s",
            installed_version,
            expected_version,
        )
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


def _installed_cwaves_version() -> Optional[str]:
    """Return the version of the installed ``cwaves`` library (``None`` if unknown)."""
    try:
        from importlib.metadata import version

        return version("cwaves")
    except Exception:  # pragma: no cover - depends on the environment
        return None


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


def ipf_get_hs_inference_from_aux_ml2(
    measurement_file_path: PathLike,
    path_model: PathLike,
    path_normalization: PathLike,
) -> xr.Dataset:
    """Predict ``oswTotalHs`` / ``oswTotalHsStdev`` of one WV OCN imagette (IPF entry point).

    Both files come from the ``AUX_ML2`` product of the mission, ``TotalHS`` block
    of ``data/mmm-aux-ml2.json`` (``Dir`` + ``wv1``/``wv2`` ``h5`` and
    ``normalization``). The function has no default path and does not look at
    the unit: the IPF has already selected the ``AUX_ML2`` of the mission.

    Steps:

    1. the normalization file gives the order and the divisors of the inputs,
       the OCN lag / cell and the CWAVE settings (:func:`load_normalisation_factors`);
    2. the CWAVE are computed from ``oswCartSpecRe/Im`` (:func:`compute_new_cwaves`);
    3. the inputs are built (:func:`build_model_inputs`) and the network is run
       (:func:`predict_hs`).

    Args:
        measurement_file_path: path of a Sentinel-1 WV OCN measurement NetCDF file
            (WV1 or WV2).
        path_model: path of the ``.h5`` Keras model.
        path_normalization: path of the normalization file (``.json``; the
            ``.yaml`` of the training team is also accepted).

    Returns:
        Dataset with ``oswTotalHs`` and ``oswTotalHsStdev`` (m), dims
        ``(oswRaSize, oswAzSize)`` of size 1, as
        ``ipf_get_hs_inference_from_cartesian_xspectra``.

    Raises:
        NotImplementedError: if the normalization file describes the old CWAVE
            (the 2024 models are run with ``ipf_get_hs_inference_from_cartesian_xspectra``).
    """
    path_model = Path(path_model)
    normalisation = load_normalisation_factors(path_normalization)
    flavour = normalisation.default_cwave_flavour
    if flavour != "new_cwave":
        raise NotImplementedError(
            f"CWAVE flavour {flavour!r}: only 'new_cwave' is implemented here; "
            "the old CWAVE models are run with ipf_get_hs_inference_from_cartesian_xspectra"
        )
    logging.debug(
        "%s: model %s, normalization %s", measurement_file_path, path_model, path_normalization
    )
    with xr.open_dataset(measurement_file_path) as ds_ocn:
        cwave = compute_new_cwaves(ds_ocn, normalisation, flavour=flavour)
        x_hlf, x_spec = build_model_inputs(ds_ocn, cwave, normalisation)
    logging.debug("x_hlf: %s", x_hlf)
    yhat = predict_hs(path_model, x_hlf, x_spec)[0]  # 2 columns: Hs and Hs stdev
    ds = _osw_hs_dataset(float(yhat[0]), float(yhat[1]))
    ds.attrs.update(
        {
            "hs_model": path_model.name,
            "normalization": Path(path_normalization).name,
            "cwave_flavour": flavour,
        }
    )
    return ds


def get_hs_inference_per_unit(
    measurement_file_path: PathLike,
    models_per_unit_path: Optional[PathLike] = None,
    normalisation_path: Optional[PathLike] = None,
) -> xr.Dataset:
    """Predict ``oswTotalHs`` / ``oswTotalHsStdev`` with the model of the unit of the file.

    The unit is read from the file name (:func:`unit_from_measurement_path`), its
    model and normalization files from ``models_per_unit.yaml``
    (:func:`select_unit_model`), then :func:`ipf_get_hs_inference_from_aux_ml2`
    is called.

    Args:
        measurement_file_path: path of a Sentinel-1 WV OCN measurement NetCDF file.
        models_per_unit_path: path of ``models_per_unit.yaml`` (default: the file of
            the repository, or ``$SAR_HS_PREDICTOR_MODELS_PER_UNIT_PATH``).
        normalisation_path: normalization file to use instead of the one of the
            table (e.g. ``input_normalisation.yaml``).

    Returns:
        Dataset with ``oswTotalHs`` and ``oswTotalHsStdev`` (m), with the unit in
        the attribute ``sentinel1_unit``.
    """
    unit = unit_from_measurement_path(measurement_file_path)
    unit_model = select_unit_model(unit, models_per_unit_path)
    path_normalization = (
        unit_model.normalization if normalisation_path is None else normalisation_path
    )
    ds = ipf_get_hs_inference_from_aux_ml2(measurement_file_path, unit_model.h5, path_normalization)
    ds.attrs["sentinel1_unit"] = unit
    return ds
