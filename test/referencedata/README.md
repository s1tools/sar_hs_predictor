# Reference data of the tests

- `S1A_WV_OCN__2SSV_20231003T122250_...SAFE/`: one S1A WV2 OCN measurement, used for end-to-end
  tests (2024 model: `test_predictions_from_ocn.py`; AUX_ML2 models: `test_aux_ml2.py`).
- `S1_WV_OCN_reference_test_dataset_Hs_model_cartSpec_{before,after}_WV2_EAP.pkl`: inputs and
  predictions of the 2024 models (`test_predictions.py`).
- `aux_ml2_reference_predictions_20261130.npz`: for each unit `U` in S1A, S1B, S1C, S1D,
  40 imagettes drawn at random (seed 20261130) from the test / validation sets of the training
  of December 2026:
  - `x_U` (40 × 26, float32): normalised inputs (6 OCN scalars + 20 new CWAVE), as in the
    training datasets;
  - `yhat_U` (40 × 2, float32): Hs and Hs standard deviation predicted at Ifremer with the
    **original training checkpoints** (spectrum input set to zeros);
  - `name_U`: OCN measurement file names.

  S1A: S1A+S1B test set (S1A); S1B: S1A+S1B validation set; S1C: S1C test months; S1D: SOBA S1D.
