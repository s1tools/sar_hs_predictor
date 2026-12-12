r"""Check the AUX_ML2 models against the test results of the training team (December 2026).

This script is meant to be run at Ifremer, where the training datasets are stored. It:

1. runs the models of ``models/models_per_unit.yaml`` on the test datasets of the
   training (features already normalised, ``x.npy``) and computes the bias,
   RMSE and correlation against the altimeter Hs, for all the imagettes, WV1
   and WV2;
2. compares these statistics with ``stats_per_seed_all_cases.csv`` written at
   training time (the rows of the selected seeds);
3. optionally (``--ocn-check N``) recomputes the inputs of N test imagettes from
   their OCN files with :func:`s1tools.sarhspredictor.aux_ml2.build_model_inputs`
   (normalisation file + new CWAVE) and compares them with the features of the
   training dataset, and the predicted Hs with the end-to-end wrapper
   :func:`s1tools.sarhspredictor.aux_ml2.get_hs_inference_per_unit`;
4. writes a CSV table and density scatter plots in ``--outdir``.

Usage::

    python validation/validate_aux_ml2_models.py --training-dir TRAINING_DIR \
        --outdir /tmp/validation_aux_ml2 --ocn-check 50

where ``TRAINING_DIR`` is, at Ifremer,
``/scale/project/lops-siam-sentinel1-workbench/data/ifremer/wv_retrain_ipf_model_s1c_dec2026``.

The exit code is 0 when every statistic matches the training table within
``--tolerance-cm`` (bias) and ``--tolerance-rmse-m`` (RMSE).
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from s1tools.sarhspredictor import aux_ml2

#: The validation cases: (case name in stats_per_seed_all_cases.csv, seed,
#: AUX_ML2 unit whose model is evaluated, dataset folder, test file prefix).
#: ``x_file`` / ``meta_file`` are relative to ``<training-dir>/new_cwaves/datasets``.
CASES = [
    {
        "case": "2_scratch_S1A_S1B",
        "seed": "seed0",
        "unit": "S1A",
        "dataset": "S1C test",
        "x_file": "s1c_cmems_newcwave_split4m_20261130/test_x.npy",
        "y_file": "s1c_cmems_newcwave_split4m_20261130/test_y.npy",
        "meta_file": "s1c_cmems_newcwave_split4m_20261130/meta_test.parquet",
    },
    {
        "case": "3_S1A_S1B_finetune_S1C",
        "seed": "seed3",
        "unit": "S1C",
        "dataset": "S1C test",
        "x_file": "s1c_cmems_newcwave_split4m_20261130/test_x.npy",
        "y_file": "s1c_cmems_newcwave_split4m_20261130/test_y.npy",
        "meta_file": "s1c_cmems_newcwave_split4m_20261130/meta_test.parquet",
    },
    {
        "case": "4_inference_S1D",
        "seed": "seed3",
        "unit": "S1D",
        "dataset": "S1D (whole SOBA)",
        "x_file": "soba_s1d_cmems_newcwave_20261202/x.npy",
        "y_file": None,  # the altimeter Hs is the column "y" of meta.parquet
        "meta_file": "soba_s1d_cmems_newcwave_20261202/meta.parquet",
    },
]

#: shape of the spectrum input; the spectrum is not connected to the output.
SPECTRUM_SHAPE = (185, 128)


def statistics(hs_pred: np.ndarray, hs_alti: np.ndarray) -> dict:
    """Return the statistics of the training table for predicted vs altimeter Hs.

    Args:
        hs_pred: predicted Hs (m).
        hs_alti: altimeter Hs (m).

    Returns:
        ``{"n", "bias_cm", "rmse_m", "corr"}`` with bias = mean(pred - alti).
    """
    diff = hs_pred - hs_alti
    return {
        "n": int(diff.size),
        "bias_cm": float(np.mean(diff) * 100.0),
        "rmse_m": float(np.sqrt(np.mean(diff**2))),
        "corr": float(np.corrcoef(hs_pred, hs_alti)[0, 1]),
    }


def load_case(training_dir: Path, case: dict) -> tuple:
    """Load the features, altimeter Hs and metadata of a validation case.

    Args:
        training_dir: root of the training folder.
        case: one item of :data:`CASES`.

    Returns:
        ``(x, y, meta)`` restricted to the usable rows (``ok == True``).
    """
    datasets = training_dir / "new_cwaves" / "datasets"
    x = np.load(datasets / case["x_file"])
    meta = pd.read_parquet(datasets / case["meta_file"])
    y = np.load(datasets / case["y_file"]) if case["y_file"] else meta["y"].to_numpy()
    keep = meta["ok"].to_numpy(dtype=bool) if "ok" in meta else np.ones(len(meta), dtype=bool)
    return x[keep], y[keep], meta[keep].reset_index(drop=True)


def scatter_plot(hs_alti: np.ndarray, hs_pred: np.ndarray, title: str, path: Path) -> None:
    """Write a density scatter plot of predicted vs altimeter Hs.

    Args:
        hs_alti: altimeter Hs (m).
        hs_pred: predicted Hs (m).
        title: title of the figure.
        path: output PNG file.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    stats = statistics(hs_pred, hs_alti)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    hist = ax.hist2d(
        hs_alti, hs_pred, bins=120, range=[[0, 12], [0, 12]], norm=LogNorm(), cmap="viridis"
    )
    fig.colorbar(hist[3], ax=ax, label="count")
    ax.plot([0, 12], [0, 12], "k--", lw=0.8)
    ax.set_xlabel("altimeter Hs (m)")
    ax.set_ylabel("predicted Hs (m)")
    ax.set_title(title, fontsize=7)
    ax.text(
        0.03,
        0.97,
        f"n={stats['n']}\nbias={stats['bias_cm']:+.2f} cm\nRMSE={stats['rmse_m']:.3f} m\n"
        f"r={stats['corr']:.4f}",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
    )
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def ocn_check(
    meta: pd.DataFrame, x: np.ndarray, n_files: int, models_per_unit_path, normalisation_path
) -> pd.DataFrame:
    """Rebuild the inputs of ``n_files`` imagettes from their OCN files and compare.

    Args:
        meta: metadata of the case (needs the column ``path`` of the OCN file).
        x: features of the training dataset (same rows as ``meta``).
        n_files: number of imagettes to check (evenly spread over the dataset).
        models_per_unit_path: path of ``models_per_unit.yaml``.
        normalisation_path: path of the normalisation file (default: the one of
            the table for each unit).

    Returns:
        One row per imagette: maximum absolute difference of the 6 OCN scalars,
        of the 20 CWAVE, and of the Hs predicted from the OCN file vs from ``x``.
    """
    import xarray as xr

    rows = []
    for idx in np.linspace(0, len(meta) - 1, n_files).astype(int):
        path = meta.loc[idx, "path"]
        unit = aux_ml2.unit_from_measurement_path(path)
        unit_model = aux_ml2.select_unit_model(unit, models_per_unit_path)
        normalisation = aux_ml2.load_normalisation_factors(
            normalisation_path or unit_model.normalization
        )
        with xr.open_dataset(path) as ds_ocn:
            cwave = aux_ml2.compute_new_cwaves(ds_ocn, normalisation)
            x_hlf, _ = aux_ml2.build_model_inputs(ds_ocn, cwave, normalisation)
        x_ref = x[idx : idx + 1].astype(np.float64)
        hs_ref = aux_ml2.predict_hs(unit_model.h5, x_ref, np.zeros((1,) + SPECTRUM_SHAPE))[0]
        ds_hs = aux_ml2.get_hs_inference_per_unit(path, models_per_unit_path, normalisation_path)
        first = normalisation.cwave_first_index
        rows.append(
            {
                "name": Path(path).name,
                "max_abs_diff_ocn_scalars": float(
                    np.max(np.abs(x_hlf[0, :first] - x_ref[0, :first]))
                ),
                "max_abs_diff_cwave": float(np.max(np.abs(x_hlf[0, first:] - x_ref[0, first:]))),
                "hs_from_features_m": float(hs_ref[0]),
                "hs_from_ocn_m": float(ds_hs["oswTotalHs"].values.squeeze()),
                "abs_diff_hs_m": float(abs(ds_hs["oswTotalHs"].values.squeeze() - hs_ref[0])),
                "abs_diff_hs_stdev_m": float(
                    abs(ds_hs["oswTotalHsStdev"].values.squeeze() - hs_ref[1])
                ),
            }
        )
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    """Command line entry point.

    Args:
        argv: command line arguments (default: ``sys.argv[1:]``).

    Returns:
        0 if every statistic matches the training table, 1 otherwise.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--training-dir", type=Path, required=True, help="training folder (Ifremer)"
    )
    parser.add_argument("--outdir", type=Path, required=True, help="output folder (CSV, PNG)")
    parser.add_argument(
        "--models-per-unit",
        default=None,
        help="models_per_unit.yaml (default: the repository file)",
    )
    parser.add_argument(
        "--normalisation", default=None, help="normalisation file (default: the repository file)"
    )
    parser.add_argument(
        "--ocn-check", type=int, default=0, help="number of OCN files to check end-to-end"
    )
    parser.add_argument(
        "--tolerance-cm", type=float, default=0.01, help="tolerance on the bias (cm)"
    )
    parser.add_argument(
        "--tolerance-rmse-m", type=float, default=1e-4, help="tolerance on the RMSE (m)"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args.outdir.mkdir(parents=True, exist_ok=True)

    reference = pd.read_csv(args.training_dir / "stats_per_seed_all_cases.csv")
    reference = reference[reference["cwave"] == "new_cwave"]
    models = {
        unit: entry.h5 for unit, entry in aux_ml2.load_models_per_unit(args.models_per_unit).items()
    }

    rows = []
    checked_datasets = set()
    for case in CASES:
        x, y, meta = load_case(args.training_dir, case)
        model = models[case["unit"]]
        logging.info("%s: %d imagettes, model %s", case["case"], len(x), model.name)
        yhat = aux_ml2.predict_hs(model, x.astype(np.float64), np.zeros((len(x),) + SPECTRUM_SHAPE))
        np.save(args.outdir / f"yhat_{case['case']}.npy", yhat)
        scatter_plot(
            y,
            yhat[:, 0],
            f"{case['case']} ({case['dataset']})\n" + model.name.replace("_hs_NN_model_", "\n"),
            args.outdir / f"scatter_{case['case']}.png",
        )
        for mode in ("all", "WV1", "WV2"):
            sel = (
                np.ones(len(y), dtype=bool) if mode == "all" else (meta["mode"] == mode).to_numpy()
            )
            stats = statistics(yhat[sel, 0], y[sel])
            ref = reference[
                (reference["case"] == case["case"])
                & (reference["seed"] == case["seed"])
                & (reference["mode"] == mode)
            ].iloc[0]
            rows.append(
                {
                    "case": case["case"],
                    "seed": case["seed"],
                    "unit": case["unit"],
                    "model": model.name,
                    "mode": mode,
                    **stats,
                    "ref_n": int(ref["n"]),
                    "ref_bias_cm": float(ref["bias_cm"]),
                    "ref_rmse_m": float(ref["rmse_m"]),
                    "ref_corr": float(ref["corr"]),
                }
            )
        if args.ocn_check > 0 and "path" in meta and case["x_file"] not in checked_datasets:
            checked_datasets.add(case["x_file"])
            check = ocn_check(meta, x, args.ocn_check, args.models_per_unit, args.normalisation)
            check.to_csv(args.outdir / f"ocn_check_{case['case']}.csv", index=False)
            logging.info("OCN check %s:\n%s", case["case"], check.describe().T.to_string())

    table = pd.DataFrame(rows)
    table["diff_bias_cm"] = table["bias_cm"] - table["ref_bias_cm"]
    table["diff_rmse_m"] = table["rmse_m"] - table["ref_rmse_m"]
    table.to_csv(args.outdir / "validation_vs_training_stats.csv", index=False)
    pd.set_option("display.width", 200)
    print(
        table[
            [
                "case",
                "unit",
                "mode",
                "n",
                "ref_n",
                "bias_cm",
                "ref_bias_cm",
                "rmse_m",
                "ref_rmse_m",
                "corr",
            ]
        ].to_string(index=False, float_format=lambda val: f"{val:.4f}")
    )
    ok = (
        (table["n"] == table["ref_n"]).all()
        and (table["diff_bias_cm"].abs() <= args.tolerance_cm).all()
        and (table["diff_rmse_m"].abs() <= args.tolerance_rmse_m).all()
    )
    print("RESULT:", "OK, statistics identical to the training table" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
