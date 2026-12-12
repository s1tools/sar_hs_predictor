Validation of the AUX_ML2 models
================================

``validation/validate_aux_ml2_models.py`` checks, at Ifremer where the training datasets are
stored, that the files of the repository give the results of the training:

1. the models of ``models/models_per_unit.yaml`` are run on the test features of the training
   (``x.npy``, already normalised; spectrum input set to zeros), and the bias, RMSE and
   correlation against the altimeter Hs are compared with ``stats_per_seed_all_cases.csv``
   written at training time, for all imagettes, WV1 and WV2;
2. with ``--ocn-check N``, the inputs of N test imagettes are rebuilt from their OCN files with
   the normalization file of each unit and ``cwaves`` 2026.12.4, and compared with the training
   features; the Hs of the end-to-end wrapper is compared with the Hs predicted from the training
   features.

.. code-block:: bash

   python validation/validate_aux_ml2_models.py --training-dir TRAINING_DIR \
       --outdir /tmp/validation_aux_ml2 --ocn-check 50

Results (December 2026, tensorflow 2.15)
----------------------------------------

All the statistics are identical to the training table (bias to better than 1e-4 cm, RMSE to
better than 1e-6 m, same number of imagettes):

.. include:: ../validation/results_20261209.rst

End-to-end check from the OCN files (50 S1C test and 50 S1D imagettes): the 6 OCN inputs match
the training features to 3e-8 and the 20 new CWAVE to 5e-7 (float32 storage of the training
features), and the Hs and Hs standard deviation are identical.

Unit tests
----------

``test/test_aux_ml2.py`` checks the parsing of the two YAML files, the selection of the model per
unit, the normalisation of the inputs, the predictions of the four units on 40 reference
imagettes each (``test/referencedata/aux_ml2_reference_predictions_20261130.npz``, predictions of
the original training checkpoints), and the end-to-end inference on the S1A OCN file of
``test/referencedata``.
