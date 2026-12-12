r"""Build the ``TotalHS`` part of an ``AUX_ML2`` product (proposal for IPF >= 4.20).

The IPF reads the total Hs model from the ``AUX_ML2`` product of the mission
(``MMM_AUX_ML2_V..._G....SAFE``, Sentinel-1 Auxiliary Product Specification
DI-MPC-PB-0241, section 9). Since IPF 3.80 the ``TotalHS`` block of
``data/mmm-aux-ml2.json`` gives one ``.h5`` per WV beam; the input normalization
is hard-coded in the processor. This module writes the proposed new layout, in
which the normalization is a file of the product, as for the
``OceanPrecipitationRate`` models::

    MMM_AUX_ML2_V..._G....SAFE
    ├── data
    │   ├── mmm-aux-ml2.json                        TotalHS block replaced (see below)
    │   └── ths-models
    │       ├── mmm-wv-heteroskedastic-gYYYYMMDD.h5
    │       └── mmm-wv-heteroskedastic-normalization-gYYYYMMDD.json
    └── support
        ├── s1-aux-ml2.schema.json                  TotalHS part replaced
        ├── ths-models.schema.json                  schema of the normalization file
        └── test/ths-models
            ├── mmm-wv1-ocn-vv-*.nc, mmm-wv2-ocn-vv-*.nc
            └── test_ipf_ths_models.py

``TotalHS`` block::

    "TotalHS": {
        "Dir": "ths-models",
        "wv1": {"h5": "s1c-wv-heteroskedastic-g20261130.h5",
                "normalization": "s1c-wv-heteroskedastic-normalization-g20261130.json"},
        "wv2": {...},
        "test": {"wv1": {"reference": "s1c-wv1-ocn-vv-....nc",
                         "expected_value": {"hs": 2.9, "hs_std": 0.4}},
                 "wv2": {...}}
    }

With ``--base-safe`` the other models of an existing product are kept and only
the ``TotalHS`` part is replaced. ``manifest.safe`` and the product name are not
updated: they are part of the packaging done by the IPF team.

The source files come from the repository: ``models/models_per_unit.yaml``
(model and normalization of the unit), ``aux_ml2/`` (schemas, test script, test
OCN files and their expected values).

Command line::

    python -m s1tools.sarhspredictor.aux_ml2_product --mission S1C --outdir /tmp/S1C_ths \
        [--base-safe S1C_AUX_ML2_V20250224T000000_G20261021T093108.SAFE]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Union

from s1tools.sarhspredictor.aux_ml2 import (
    _REPOSITORY_ROOT,
    SUPPORTED_UNITS,
    PathLike,
    load_models_per_unit,
)

#: Directory of the repository with the AUX_ML2 support files.
AUX_ML2_DIRECTORY = _REPOSITORY_ROOT / "aux_ml2"
#: Test OCN files, test script and expected values.
TEST_DIRECTORY = AUX_ML2_DIRECTORY / "test" / "ths-models"
#: Expected values of the test files, by model sha256 then by file name.
EXPECTED_VALUES_PATH = TEST_DIRECTORY / "expected_values.json"
#: Test program copied in ``support/test/ths-models``.
TEST_SCRIPT_NAME = "test_ipf_ths_models.py"
#: Schema of the normalization file, copied in ``support``.
NORMALIZATION_SCHEMA_NAME = "ths-models.schema.json"
#: Proposed schema of the ``TotalHS`` block of ``mmm-aux-ml2.json``.
TOTALHS_SCHEMA_PATH = AUX_ML2_DIRECTORY / "s1-aux-ml2.TotalHS.schema.json"
#: Directory of the models in ``data`` (``Dir`` of the ``TotalHS`` block).
THS_DIR = "ths-models"
#: WV beams of the ``TotalHS`` block.
BEAMS = ("wv1", "wv2")
#: Units without test files of their own use the files of the unit sharing their model.
TEST_FILES_FALLBACK = {"S1B": "S1A"}


def sha256(path: PathLike) -> str:
    """Return the sha256 of a file (hexadecimal).

    Args:
        path: file to hash.

    Returns:
        The 64 hexadecimal characters of the sha256.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reference_test_file(mission: str, beam: str) -> Path:
    """Return the test OCN file of the repository for a mission and a beam.

    Args:
        mission: ``S1A``, ``S1B``, ``S1C`` or ``S1D``.
        beam: ``wv1`` or ``wv2``.

    Returns:
        Path of ``mmm-wvN-ocn-vv-*.nc`` in ``aux_ml2/test/ths-models``. For a
        mission without files (S1B), the files of :data:`TEST_FILES_FALLBACK`.

    Raises:
        FileNotFoundError: if there is not exactly one file.
    """
    source = TEST_FILES_FALLBACK.get(mission, mission).lower()
    files = sorted(TEST_DIRECTORY.glob(f"{source}-{beam}-ocn-*.nc"))
    if len(files) != 1:
        raise FileNotFoundError(
            f"{len(files)} test file(s) {source}-{beam}-ocn-*.nc in {TEST_DIRECTORY}"
        )
    return files[0]


def expected_values(model_path: PathLike, reference: str) -> Dict[str, float]:
    """Return the expected Hs / Hs stdev of a test file with a model.

    The values are in ``aux_ml2/test/ths-models/expected_values.json``, computed
    with :func:`~s1tools.sarhspredictor.aux_ml2.ipf_get_hs_inference_from_aux_ml2`
    (tensorflow 2.15, cwaves 2026.12.4) and indexed by the sha256 of the model,
    so that a renamed model keeps its values.

    Args:
        model_path: the ``.h5`` model.
        reference: file name of the test OCN file.

    Returns:
        ``{"hs": ..., "hs_std": ...}`` (m).

    Raises:
        KeyError: if the model or the file is not in the expected values.
    """
    with open(EXPECTED_VALUES_PATH, "r", encoding="utf-8") as stream:
        values = json.load(stream)["models"]
    digest = sha256(model_path)
    if digest not in values:
        raise KeyError(f"no expected values for the model {model_path} (sha256 {digest})")
    entry = values[digest]["expected_value"]
    if reference not in entry:
        raise KeyError(f"no expected value of {reference} for the model {model_path}")
    return {"hs": float(entry[reference]["hs"]), "hs_std": float(entry[reference]["hs_std"])}


def totalhs_block(mission: str, generation_date: str, models_per_unit_path=None) -> Dict[str, Any]:
    """Return the ``TotalHS`` block of ``mmm-aux-ml2.json`` for a mission.

    Args:
        mission: ``S1A``, ``S1B``, ``S1C`` or ``S1D``.
        generation_date: ``YYYYMMDD`` of the model, used in the file names.
        models_per_unit_path: table of the models (default: the one of the repository).

    Returns:
        The block, with the names of the files in the product.
    """
    mmm = mission.lower()
    unit_model = load_models_per_unit(models_per_unit_path)[mission]
    h5_name = f"{mmm}-wv-heteroskedastic-g{generation_date}.h5"
    normalization_name = f"{mmm}-wv-heteroskedastic-normalization-g{generation_date}.json"
    block: Dict[str, Any] = {"Dir": THS_DIR}
    for beam in BEAMS:
        block[beam] = {"h5": h5_name, "normalization": normalization_name}
    block["test"] = {}
    for beam in BEAMS:
        reference = reference_test_file(mission, beam).name
        block["test"][beam] = {
            "reference": reference,
            "expected_value": expected_values(unit_model.h5, reference),
        }
    return block


def build_ths_aux_ml2(
    mission: str,
    outdir: PathLike,
    base_safe: Optional[PathLike] = None,
    generation_date: str = "20261130",
    models_per_unit_path: Optional[PathLike] = None,
) -> Path:
    """Write the ``TotalHS`` part of an ``AUX_ML2`` product.

    Args:
        mission: ``S1A``, ``S1B``, ``S1C`` or ``S1D``.
        outdir: product directory to write; must not exist.
        base_safe: existing ``AUX_ML2`` ``.SAFE`` directory to copy first. Its
            ``TotalHS`` files, block and schema are replaced, the other models
            are kept.
        generation_date: ``YYYYMMDD`` used in the names of the model files.
        models_per_unit_path: table of the models (default: the one of the repository).

    Returns:
        The product directory.

    Raises:
        ValueError: if the mission is not supported.
        FileExistsError: if ``outdir`` exists.
    """
    mission = mission.upper()
    if mission not in SUPPORTED_UNITS:
        raise ValueError(f"mission {mission!r} not in {SUPPORTED_UNITS}")
    outdir = Path(outdir)
    if outdir.exists():
        raise FileExistsError(outdir)
    mmm = mission.lower()
    if base_safe is not None:
        shutil.copytree(base_safe, outdir, symlinks=False)
        for old in (outdir / "data" / THS_DIR, outdir / "support" / "test" / THS_DIR):
            if old.exists():
                shutil.rmtree(old)

    data_dir = outdir / "data" / THS_DIR
    test_dir = outdir / "support" / "test" / THS_DIR
    data_dir.mkdir(parents=True)
    test_dir.mkdir(parents=True)

    unit_model = load_models_per_unit(models_per_unit_path)[mission]
    block = totalhs_block(mission, generation_date, models_per_unit_path)
    shutil.copyfile(unit_model.h5, data_dir / block["wv1"]["h5"])
    shutil.copyfile(unit_model.normalization, data_dir / block["wv1"]["normalization"])
    for beam in BEAMS:
        shutil.copyfile(
            reference_test_file(mission, beam), test_dir / block["test"][beam]["reference"]
        )
    shutil.copyfile(TEST_DIRECTORY / TEST_SCRIPT_NAME, test_dir / TEST_SCRIPT_NAME)
    shutil.copyfile(
        AUX_ML2_DIRECTORY / NORMALIZATION_SCHEMA_NAME,
        outdir / "support" / NORMALIZATION_SCHEMA_NAME,
    )

    aux_json_path = outdir / "data" / f"{mmm}-aux-ml2.json"
    content: Dict[str, Any] = {"Models": {}}
    if aux_json_path.is_file():
        with open(aux_json_path, "r", encoding="utf-8") as stream:
            content = json.load(stream)
    content["Models"]["TotalHS"] = block
    with open(aux_json_path, "w", encoding="utf-8") as stream:
        json.dump(content, stream, indent=4)
        stream.write("\n")

    schema_path = outdir / "support" / "s1-aux-ml2.schema.json"
    if schema_path.is_file():
        with open(schema_path, "r", encoding="utf-8") as stream:
            schema = json.load(stream)
        with open(TOTALHS_SCHEMA_PATH, "r", encoding="utf-8") as stream:
            schema["properties"]["Models"]["properties"]["TotalHS"] = json.load(stream)
        with open(schema_path, "w", encoding="utf-8") as stream:
            json.dump(schema, stream, indent=2)
            stream.write("\n")
    logging.info("TotalHS of %s written in %s", mission, outdir)
    return outdir


def main(argv: Optional[Union[list, tuple]] = None) -> None:
    """Command line interface of :func:`build_ths_aux_ml2`.

    Args:
        argv: arguments (default: ``sys.argv[1:]``).
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mission", required=True, choices=SUPPORTED_UNITS)
    parser.add_argument("--outdir", required=True, type=Path, help="product directory to write")
    parser.add_argument("--base-safe", type=Path, help="existing AUX_ML2 .SAFE to start from")
    parser.add_argument("--generation-date", default="20261130", help="YYYYMMDD in file names")
    parser.add_argument("--models-per-unit", type=Path, help="table of the models per unit")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_ths_aux_ml2(
        args.mission, args.outdir, args.base_safe, args.generation_date, args.models_per_unit
    )


if __name__ == "__main__":  # pragma: no cover
    main()
