AUX_ML2 product: TotalHS part (proposal for IPF 4.20)
=====================================================

This page compares the December 2026 models with the ``AUX_ML2`` specification, proposes how to
add the input normalization to the product, and gives a draft of the text to change in the
specification.

Reference: *Sentinel-1 IPF Auxiliary Product Specification*, DI-MPC-PB-0241 (S1-RS-MDA-52-7443),
issue 3/17/1 of 30 July 2026, section 9 "Machine learning model for L2 processing".

Current product (IPF 3.80 to 4.10)
----------------------------------

* One product **per mission**: ``S1A_AUX_ML2_V..._G....SAFE``, ``S1B_...``, ``S1C_...``,
  ``S1D_...`` (section 3.2.1). The IPF selects the product of the mission by validity and
  generation dates, so the choice of a model per unit is made by the product, not by a table.
* ``data/ths-models/mmm-wv-heteroskedastic-gYYYYMMDD.h5``: one Keras model for WV1 and WV2
  (inclusion criterion 1, section 9.4).
* ``data/mmm-aux-ml2.json``, ``TotalHS`` block (example of
  ``S1C_AUX_ML2_V20250224T000000_G20261021T093108``, whose model is the 2024 model
  ``05AfterEAP.36``)::

      "TotalHS": {
          "Dir": "ths-models",
          "wv1": "s1c-wv-heteroskedastic-g20240902.h5",
          "wv2": "s1c-wv-heteroskedastic-g20240902.h5",
          "test": {
              "wv1": {"reference": "s1c-wv2-ocn-vv-20231003t122403-20231003t122406-050600-061886-006.nc",
                      "expected_value": {"hs": 11.87, "hs_std": 1.546}},
              "wv2": {...same file...}
          }
      }

* ``support/test/ths-models/test_ipf639.py``: pytest program calling
  ``ipf_get_hs_inference_from_cartesian_xspectra(nc, path_model)`` on the test file.
* The **input normalization is not in the product**: it is hard-coded in the library
  (``constant.py``, ``preprocess.apply_normalisation``) and so in the IPF. Changing it needs a
  new IPF version.

Two other models of the same product already carry their normalization in a file:
``HsWindSea`` (one ``*-scaler-gYYYYMMDD.json`` per model, schema
``support/hswindsea-models.schema.json``) and ``OceanPrecipitationRate`` (one
``*_normalization-gYYYYMMDD.npy`` per model, keys ``h5`` / ``normalization`` in the JSON block).

What the December 2026 models need
----------------------------------

====================================  ======================================================
item                                  December 2026 models
====================================  ======================================================
model per mission                     S1A, S1B: S1A+S1B model; S1C, S1D: model fine-tuned on S1C
one model for WV1 and WV2             yes (as today)
inputs                                6 OCN scalars + 20 **new** CWAVE (``cwaves`` 2026.12.4)
normalization                         unchanged values, but now a file of the product
inference entry point                 ``ipf_get_hs_inference_from_aux_ml2(nc, path_model,
                                      path_normalization)``
python dependency                     ``cwaves >= 2026.12.4`` (python >= 3.11)
====================================  ======================================================

Proposed layout (IPF >= 4.20)
-----------------------------

Only the ``TotalHS`` files change; the other models are kept::

    MMM_AUX_ML2_VYYYYMMDDTHHMMSS_GYYYYMMDDTHHMMSS.SAFE
    ├── manifest.safe
    ├── data
    │   ├── mmm-aux-ml2.json                                   TotalHS block changed
    │   ├── ths-models
    │   │   ├── mmm-wv-heteroskedastic-gyyyymmdd.h5               Machine Learning Model   1
    │   │   └── mmm-wv-heteroskedastic-normalization-gyyyymmdd.json  Machine Learning Model 1  (new)
    │   └── ... (qf-models, hswindsea-models, opr-models unchanged)
    └── support
        ├── s1-aux-ml2.schema.json                             TotalHS part changed
        ├── ths-models.schema.json                             Representation Data      1  (new)
        └── test
            └── ths-models
                ├── mmm-wv1-ocn-vv-*.nc, mmm-wv2-ocn-vv-*.nc   Test data                2
                └── test_ipf*.py                               Test program             1

``TotalHS`` block, with the same keys as ``OceanPrecipitationRate``::

    "TotalHS": {
        "Dir": "ths-models",
        "wv1": {"h5": "s1c-wv-heteroskedastic-g20261130.h5",
                "normalization": "s1c-wv-heteroskedastic-normalization-g20261130.json"},
        "wv2": {"h5": "s1c-wv-heteroskedastic-g20261130.h5",
                "normalization": "s1c-wv-heteroskedastic-normalization-g20261130.json"},
        "test": {
            "wv1": {"reference": "s1c-wv1-ocn-vv-20250801t135932-20250801t135934-003479-006fc5-063.nc",
                    "expected_value": {"hs": 2.918561, "hs_std": 0.396527}},
            "wv2": {"reference": "s1c-wv2-ocn-vv-20250801t013906-20250801t013909-003472-006f8c-018.nc",
                    "expected_value": {"hs": 2.800059, "hs_std": 0.225219}}
        }
    }

Proposed schema of the block (replaces ``properties.Models.properties.TotalHS`` of
``s1-aux-ml2.schema.json``):

.. literalinclude:: ../aux_ml2/s1-aux-ml2.TotalHS.schema.json
   :language: json

The normalization file and its schema ``ths-models.schema.json`` are described in
:doc:`normalisation`. As the ``HsWindSea`` scalers, it lists the inputs in order
(``features_names_order``) with one value per input (``divisor``); it also gives the OCN lag /
cell, the spectrum input and the CWAVE settings, so that a future model with other inputs or
other CWAVE settings can be delivered without changing the processor.

Test files and expected values
------------------------------

The test program ``aux_ml2/test/ths-models/test_ipf_ths_models.py`` has the structure of
``test_ipf639.py``; it reads the files and the expected values in the ``TotalHS`` block and calls
:func:`~s1tools.sarhspredictor.aux_ml2.ipf_get_hs_inference_from_aux_ml2` (tolerance 0.01 m, as
today). Each product gets one WV1 and one WV2 file **of its own mission** (today the S1C product
uses an S1A WV2 file renamed ``s1c-...`` for both beams):

=======  ==============================  ==============================================
product  model                           test files (``aux_ml2/test/ths-models``)
=======  ==============================  ==============================================
S1A      S1A+S1B, from scratch (seed 0)  ``s1a-wv1-...-001.nc``, ``s1a-wv2-...-022.nc``
S1B      S1A+S1B, from scratch (seed 0)  the S1A files (no recent S1B data)
S1C      fine-tuned on S1C (seed 3)      ``s1c-wv1-...-063.nc``, ``s1c-wv2-...-018.nc``
S1D      fine-tuned on S1C (seed 3)      ``s1d-wv1-...-003.nc``, ``s1d-wv2-...-038.nc``
=======  ==============================  ==============================================

The expected values of every test file with both models are stored in
``aux_ml2/test/ths-models/expected_values.json``, indexed by the sha256 of the model (computed with
tensorflow 2.15 and cwaves 2026.12.4).

Building the TotalHS part
-------------------------

:mod:`s1tools.sarhspredictor.aux_ml2_product` writes the ``TotalHS`` part of a product from the
files of the repository. With ``--base-safe``, an existing product is copied and only its
``TotalHS`` files, block and schema are replaced:

.. code-block:: bash

   python -m s1tools.sarhspredictor.aux_ml2_product --mission S1C \
       --base-safe S1C_AUX_ML2_V20250224T000000_G20261021T093108.SAFE \
       --outdir /tmp/S1C_AUX_ML2_new.SAFE
   pytest /tmp/S1C_AUX_ML2_new.SAFE/support/test/ths-models/test_ipf_ths_models.py

Tested on ``S1C_AUX_ML2_V20250224T000000_G20261021T093108`` (downloaded from
https://sar-mpc.eu/adf/aux_ml2/): the new ``s1c-aux-ml2.json`` matches the new schema and the
test program passes. ``manifest.safe`` (new ``dataObject`` entries, a ``repID`` for
``ths-models.schema.json``) and the product name are left to the packaging by the IPF team.

Draft of the specification change
---------------------------------

Change record (issue 3/18)::

    Section 9   Add section 9.1.1.4 (IPF version >= 004.20): the TotalHS model comes with its
                input normalization file in data/ths-models, described by
                support/ths-models.schema.json. The TotalHS block of mmm-aux-ml2.json gives,
                for each beam, the model (h5) and its normalization file (normalization).
                Update sections 9.4 and 9.5 accordingly.

**9.1.1.4 IPF version >= 004.20** — Table 9-4: as Table 9-3, with in ``data/ths-models``::

    │   └── ths-models                                                     Directory               1  N/A
    │       ├── mmm-wv-heteroskedastic-gyyyymmdd.h5                        Machine Learning Model  1  16 MB
    │       └── mmm-wv-heteroskedastic-normalization-gyyyymmdd.json        Machine Learning Model  1  3 kB

and in ``support``::

    ├── ths-models.schema.json                                             Representation Data     1  3 kB

**9.4 Total HS Data File Definition** (proposed text):

    The files contained in the data/ths-models directory correspond to the machine learning model
    for the computation of the "Total" Significant Wave Height (HS) from SAR cross spectra.
    A single file in hdf5 format is provided, used for both WV1 and WV2 beams.
    Starting with IPF 004.20, it comes with an input normalization file in json format. This file
    gives the ordered list of the scalar inputs of the model, the divisor applied to each of them,
    the divisor of the spectrum input, the OCN cross-spectrum lag and cell used, and the settings
    of the CWAVE parameters (library, version, wavelength range, number of Gegenbauer and harmonic
    functions). Its format is described by support/ths-models.schema.json. The block TotalHS of
    mmm-aux-ml2.json gives, for each beam (wv1, wv2), the name of the model (h5) and of its
    normalization file (normalization).

**9.5 Total HS Support Files** (added sentence):

    Starting with IPF 004.20, the test program calls the inference with both the model and the
    normalization file, and one test file per beam acquired by the mission of the product is
    provided (wv1 and wv2).

Points to agree with the IPF team
---------------------------------

* Key names (``h5`` / ``normalization`` as ``OceanPrecipitationRate``) and the file names.
* Name of the test program (``test_ipf*.py``: number of the IPF ticket).
* Validity start date of the new products and generation date in the model names
  (``g20261130`` = training date).
* Python environment of the IPF: ``cwaves`` needs python >= 3.11; the 2024 stack was
  python 3.9 / tensorflow 2.7 / numpy 1.19.5.
