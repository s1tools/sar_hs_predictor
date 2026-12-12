"""Tests of the generator of the TotalHS part of an AUX_ML2 product."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from s1tools.sarhspredictor import aux_ml2
from s1tools.sarhspredictor import aux_ml2_product as product

REPOSITORY = Path(__file__).resolve().parents[1]


def _minimal_base_safe(tmp_path):
    """A fake existing AUX_ML2 with another model and the current (2024) TotalHS block."""
    base = tmp_path / "S1C_AUX_ML2_V20250224T000000_G20261021T093108.SAFE"
    (base / "data" / "ths-models").mkdir(parents=True)
    (base / "data" / "ths-models" / "s1c-wv-heteroskedastic-g20240902.h5").write_bytes(b"old")
    (base / "data" / "qf-models").mkdir()
    (base / "data" / "qf-models" / "keep.ubj").write_bytes(b"qf")
    (base / "support" / "test" / "ths-models").mkdir(parents=True)
    (base / "support" / "test" / "ths-models" / "test_ipf639.py").write_text("")
    old_block = {"Dir": "ths-models", "wv1": "s1c-wv-heteroskedastic-g20240902.h5"}
    (base / "data" / "s1c-aux-ml2.json").write_text(
        json.dumps({"Models": {"QualityFlag": {"Dir": "qf-models"}, "TotalHS": old_block}})
    )
    schema = {"type": "object", "properties": {"Models": {"type": "object", "properties": {}}}}
    (base / "support" / "s1-aux-ml2.schema.json").write_text(json.dumps(schema))
    return base


@pytest.mark.parametrize("mission", aux_ml2.SUPPORTED_UNITS)
def test_totalhs_block(mission):
    block = product.totalhs_block(mission, "20261130")
    mmm = mission.lower()
    assert block["Dir"] == "ths-models"
    for beam in product.BEAMS:
        assert block[beam] == {
            "h5": f"{mmm}-wv-heteroskedastic-g20261130.h5",
            "normalization": f"{mmm}-wv-heteroskedastic-normalization-g20261130.json",
        }
        reference = block["test"][beam]["reference"]
        source = product.TEST_FILES_FALLBACK.get(mission, mission).lower()
        assert reference.startswith(f"{source}-{beam}-ocn-")
        assert set(block["test"][beam]["expected_value"]) == {"hs", "hs_std"}


def test_totalhs_block_matches_proposed_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(product.TOTALHS_SCHEMA_PATH.read_text())
    jsonschema.validate(product.totalhs_block("S1C", "20261130"), schema)


def test_expected_values_cover_models_and_files():
    values = json.loads(product.EXPECTED_VALUES_PATH.read_text())["models"]
    models = aux_ml2.load_models_per_unit()
    test_files = sorted(path.name for path in product.TEST_DIRECTORY.glob("*.nc"))
    assert len(test_files) == 6
    for unit_model in models.values():
        entry = values[product.sha256(unit_model.h5)]
        assert entry["model"] == unit_model.h5.name
        assert sorted(entry["expected_value"]) == test_files


def test_build_replaces_totalhs_only(tmp_path):
    base = _minimal_base_safe(tmp_path)
    out = product.build_ths_aux_ml2("S1C", tmp_path / "new.SAFE", base_safe=base)
    assert sorted(p.name for p in (out / "data" / "ths-models").iterdir()) == [
        "s1c-wv-heteroskedastic-g20261130.h5",
        "s1c-wv-heteroskedastic-normalization-g20261130.json",
    ]
    assert (out / "data" / "qf-models" / "keep.ubj").read_bytes() == b"qf"
    test_dir = out / "support" / "test" / "ths-models"
    assert not (test_dir / "test_ipf639.py").exists()
    assert (test_dir / product.TEST_SCRIPT_NAME).is_file()
    assert len(list(test_dir.glob("s1c-wv*-ocn-*.nc"))) == 2
    content = json.loads((out / "data" / "s1c-aux-ml2.json").read_text())
    assert content["Models"]["QualityFlag"] == {"Dir": "qf-models"}
    assert content["Models"]["TotalHS"] == product.totalhs_block("S1C", "20261130")
    schema = json.loads((out / "support" / "s1-aux-ml2.schema.json").read_text())
    assert schema["properties"]["Models"]["properties"]["TotalHS"] == json.loads(
        product.TOTALHS_SCHEMA_PATH.read_text()
    )
    assert (out / "support" / product.NORMALIZATION_SCHEMA_NAME).is_file()
    model = aux_ml2.load_models_per_unit()["S1C"].h5
    assert product.sha256(out / "data" / "ths-models" / "s1c-wv-heteroskedastic-g20261130.h5") == (
        product.sha256(model)
    )


def test_build_refuses_existing_outdir_and_bad_mission(tmp_path):
    with pytest.raises(FileExistsError):
        product.build_ths_aux_ml2("S1A", tmp_path)
    with pytest.raises(ValueError):
        product.build_ths_aux_ml2("S2A", tmp_path / "x")


@pytest.mark.parametrize("mission", ["S1A", "S1C"])
def test_support_test_program_passes_in_built_product(tmp_path, mission):
    """The support test program of the product passes (as run by the IPF)."""
    pytest.importorskip("tensorflow")
    pytest.importorskip("cwaves")
    out = tmp_path / f"{mission}_AUX_ML2.SAFE"
    product.main(["--mission", mission, "--outdir", str(out)])
    script = out / "support" / "test" / "ths-models" / product.TEST_SCRIPT_NAME
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 passed" in result.stdout
