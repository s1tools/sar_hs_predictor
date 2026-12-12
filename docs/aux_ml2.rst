AUX_ML2 models
==============

Why new models
--------------

With the 2024 model ``05AfterEAP.36``, trained on S1A and S1B, ``oswTotalHs`` is biased by about
+8 cm on S1C WV2 (36.8° incidence) and by about +6 cm on S1D (MPCS-4387). The bias was attributed
to the better signal-to-noise ratio of S1C and S1D. In November 2026, Ifremer LOPS retrained the
network against the CMEMS L3 altimeter Hs colocated in SOBA (curated WV × altimeter release 2.0:
no rain, altimeter Hs within 30 % of WW3), with the new CWAVE parameters.

The ``models/models_per_unit.yaml`` table
-----------------------------------------

The model (``h5``) and the input normalization file (``normalization``) of each Sentinel-1 unit.
Relative paths are relative to the directory of the YAML file:

.. literalinclude:: ../models/models_per_unit.yaml
   :language: yaml

It is read by :func:`s1tools.sarhspredictor.aux_ml2.load_models_per_unit`. The four units
``S1A``, ``S1B``, ``S1C`` and ``S1D`` are mandatory.

This table is a helper of the repository, **not** the IPF ``AUX_ML2`` product: the IPF receives
one ``AUX_ML2`` product per mission, which selects the unit by itself. The ``TotalHS`` part of
these products is built from this table, see :doc:`aux_ml2_product`.

* **S1A, S1B**: model trained from scratch on 53 883 S1A+S1B imagettes (seed 0).
* **S1C, S1D**: the S1A+S1B model (seed 3) fine-tuned on 26 686 S1C imagettes (learning rate
  3e-5). No S1D data was used.

S1A and S1B have a close enough signal to share one model, as do S1C and S1D; S1C and S1D may
get distinct models when more S1D data is available.

Training settings: Adam, batch 128, dropout 0.337, ReduceLROnPlateau (factor 0.2, patience 4),
early stopping (patience 10), Gaussian negative log-likelihood loss, learning rate 3e-4 from
scratch. The files are stored without optimizer state (inference only, Keras 2.15); their weights
are identical to the training checkpoints.

Performances
------------

Against the altimeter Hs (S1C test: 4 whole months never used for training, 2025-08, 2025-12,
2026-04 and 2026-09; S1D: whole SOBA S1D, 2026-06 to 2026-11):

==================================  ==========  =======  ===========  ========  ======
model                               test set    n        bias (cm)    RMSE (m)  corr
==================================  ==========  =======  ===========  ========  ======
ESA OCN ``oswTotalHs`` (2024)       S1C test    8604     +4.7         0.255
S1A/S1B model                       S1C test    8604     +4.59        0.288     0.971
S1C/S1D model                       S1C test    8604     −0.18        0.272     0.974
S1C/S1D model, WV1                  S1C test    4972     −0.57        0.255     0.978
S1C/S1D model, WV2                  S1C test    3632     +0.36        0.293     0.965
ESA OCN ``oswTotalHs`` (2024)       S1D         3107     +2.8         0.252
S1C/S1D model                       S1D         3107     −2.55        0.265     0.956
S1C/S1D model, WV1                  S1D         1667     −2.02        0.241     0.959
S1C/S1D model, WV2                  S1D         1440     −3.17        0.290     0.954
==================================  ==========  =======  ===========  ========  ======

.. image:: images/aux_ml2_scatter_3_S1A_S1B_finetune_S1C.png
   :width: 45%
.. image:: images/aux_ml2_scatter_4_inference_S1D.png
   :width: 45%

See :doc:`validation` for how these numbers are reproduced with the files of the repository.
