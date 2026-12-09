Installation
============

.. code-block:: bash

   pip install -r requirement.txt
   pip install .

The AUX_ML2 models need the new CWAVE parameters of the ``cwaves`` library
(release ``2026.12.4``, python >= 3.11):

.. code-block:: bash

   pip install ".[cwaves]"     # or: pip install cwaves==2026.12.4

Optional extras: ``test`` (pytest), ``docs`` (Sphinx), ``validation`` (pandas, pyarrow,
matplotlib, for ``validation/validate_aux_ml2_models.py``).

.. note::

   The 2024 models were checked in the IPF environment (python 3.9, tensorflow 2.7,
   numpy 1.19.5). The AUX_ML2 models and the tests of this repository were run with python 3.11
   and tensorflow 2.15; ``cwaves`` requires python >= 3.11.

Models
------

The ``.h5`` models and the configuration files are stored in the repository, outside of the
python package (``models/``, ``sar_features_normalisation_factors/``). With a non-editable
installation, give their paths explicitly, or with the environment variables
``SAR_HS_PREDICTOR_AUX_ML2_PATH`` and ``SAR_HS_PREDICTOR_NORMALISATION_PATH``.
