# Validation of the AUX_ML2 models (December 2026)

`validate_aux_ml2_models.py` checks that the files of this repository (`models/models_per_unit.yaml`,
the `.h5` models, the normalization file of each unit and the wrapper
`s1tools.sarhspredictor.aux_ml2`) reproduce the results of the training done at Ifremer LOPS.
It needs the training datasets, stored at Ifremer in
`/scale/project/lops-siam-sentinel1-workbench/data/ifremer/wv_retrain_ipf_model_s1c_dec2026`.

```
pip install -e ".[cwaves,validation]"
python validation/validate_aux_ml2_models.py --training-dir TRAINING_DIR --outdir OUTDIR --ocn-check 50
```

What is checked:

1. **Statistics**: the models of `models_per_unit.yaml` are run on the test features of the training
   (`x.npy`, already normalised, spectrum input set to zeros). Bias, RMSE and correlation against
   the altimeter Hs are compared with `stats_per_seed_all_cases.csv` written at training time
   (rows `new_cwave`, selected seeds), for all imagettes, WV1 and WV2:
   - `2_scratch_S1A_S1B` seed0 (model of S1A/S1B) on the S1C test set;
   - `3_S1A_S1B_finetune_S1C` seed3 (model of S1C/S1D) on the S1C test set;
   - `4_inference_S1D` seed3 (model of S1C/S1D) on the whole SOBA S1D.
2. **End-to-end** (`--ocn-check N`): for N imagettes of each test set, the 26 inputs are rebuilt
   from the OCN file (normalisation file + `cwaves` 2026.12.4) and compared with the training
   features; the Hs of `get_hs_inference_per_unit` is compared with the Hs predicted from the
   training features.

## Results (2026-12-09, tensorflow 2.15, python 3.11, cwaves 2026.12.4)

`RESULT: OK, statistics identical to the training table`

- Statistics: identical to the training table (largest differences: 2.5e-7 cm on the bias,
  1.4e-8 m on the RMSE, 2e-11 on the correlation; same numbers of imagettes). Full table:
  [results_20261209.csv](results_20261209.csv) / [results_20261209.rst](results_20261209.rst).

Rerun on 2026-12-12 with the JSON normalization file and `models/models_per_unit.yaml`
(`--ocn-check 30`): same statistics, Hs from the OCN files identical to the Hs from the training
features.
- End-to-end, 50 S1C test + 50 S1D imagettes: OCN scalars within 3e-8, new CWAVE within 4.4e-7 of
  the training features (stored in float32), Hs and Hs standard deviation identical (difference 0).

| case | unit | mode | n | bias (cm) | RMSE (m) | corr |
|---|---|---|---|---|---|---|
| 2_scratch_S1A_S1B | S1A/S1B | all / WV1 / WV2 | 8604 / 4972 / 3632 | +4.59 / +1.46 / +8.87 | 0.288 / 0.265 / 0.317 | 0.971 / 0.977 / 0.962 |
| 3_S1A_S1B_finetune_S1C | S1C/S1D | all / WV1 / WV2 | 8604 / 4972 / 3632 | −0.18 / −0.57 / +0.36 | 0.272 / 0.255 / 0.293 | 0.974 / 0.978 / 0.965 |
| 4_inference_S1D | S1C/S1D | all / WV1 / WV2 | 3107 / 1667 / 1440 | −2.55 / −2.02 / −3.17 | 0.265 / 0.241 / 0.290 | 0.956 / 0.959 / 0.954 |

Scatter plots: `docs/images/aux_ml2_scatter_*.png`.

## How the model files were made

- S1C/S1D: `S1_WV_oswCartSpec_hs_NN_model_S1C_finetune_newCWAVE_20261130_val_loss_0.039.h5` is the
  file exported by the training team (sha256 `8615a865…`), identical weights to
  `3_S1A_S1B_finetune_S1C/all_seeds/seed3/best_model.h5`.
- S1A/S1B: `2_scratch_S1A_S1B/all_seeds/seed0/best_model.h5` loaded with
  `tf.keras.models.load_model(f, compile=False)` and saved with
  `model.save(out, include_optimizer=False, save_format="h5")` (tensorflow 2.15): same export
  as the S1C file, without optimizer state (3.2 MB instead of 9.7 MB). Weights identical,
  predictions identical (maximum difference 0) on the 11 711 test imagettes.
