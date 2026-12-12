Usage
=====

December 2026 models (new CWAVE)
--------------------------------

In the IPF, with the files of the ``AUX_ML2`` product of the mission (``TotalHS`` block of
``data/mmm-aux-ml2.json``, see :doc:`aux_ml2_product`):

.. code-block:: python

   from s1tools.sarhspredictor.aux_ml2 import ipf_get_hs_inference_from_aux_ml2

   ds_hs = ipf_get_hs_inference_from_aux_ml2(
       measurement_file_path,
       path_model="data/ths-models/s1c-wv-heteroskedastic-g20261130.h5",
       path_normalization="data/ths-models/s1c-wv-heteroskedastic-normalization-g20261130.json",
   )
   ds_hs["oswTotalHs"], ds_hs["oswTotalHsStdev"]   # dims (oswRaSize, oswAzSize), metres

It replaces ``ipf_get_hs_inference_from_cartesian_xspectra(measurement_file_path, path_model)``
of the 2024 model: same output, one more argument (the normalization file).

With the files of the repository, the unit read from the file name (``s1c-wv2-ocn-...`` →
``S1C``) selects the model and the normalization in ``models/models_per_unit.yaml``:

.. code-block:: python

   from s1tools.sarhspredictor.aux_ml2 import get_hs_inference_per_unit

   ds_hs = get_hs_inference_per_unit(measurement_file_path)

Without paths, the environment variables ``SAR_HS_PREDICTOR_MODELS_PER_UNIT_PATH`` /
``SAR_HS_PREDICTOR_NORMALISATION_PATH`` are used, else the files of the repository.

Step by step (e.g. to integrate the steps in another processor):

.. code-block:: python

   import xarray as xr
   from s1tools.sarhspredictor import aux_ml2

   norm = aux_ml2.load_normalisation_factors(path_normalization)
   with xr.open_dataset(measurement_file_path) as ds_ocn:
       cwave = aux_ml2.compute_new_cwaves(ds_ocn, norm)
       x_hlf, x_spec = aux_ml2.build_model_inputs(ds_ocn, cwave, norm)
   hs, hs_stdev = aux_ml2.predict_hs(path_model, x_hlf, x_spec)[0]

:func:`~s1tools.sarhspredictor.aux_ml2.predict_hs` runs the unchanged inference of the library
(:func:`~s1tools.sarhspredictor.load_hs_wv_keras_model.load_wv_model`,
:class:`~s1tools.sarhspredictor.generator.DataGenerator`, ``model.predict``).

2024 models
-----------

.. code-block:: python

   from s1tools.sarhspredictor.predict_hs_from_wv_ocn_cartesian_xspec import (
       get_hs_inference_from_cartesian_xspectra,
       ipf_get_hs_inference_from_cartesian_xspectra,
   )

   ds_hs = get_hs_inference_from_cartesian_xspectra(measurement_file_path, config_path="config.yaml")
   ds_hs = ipf_get_hs_inference_from_cartesian_xspectra(measurement_file_path, path_model)
