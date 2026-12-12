Input normalisation
===================

The folder ``sar_features_normalisation_factors/`` holds two files with the same content:

``s1-wv-heteroskedastic-normalization-g20261130.json``
    The file used by the code and proposed for the ``AUX_ML2`` product
    (``data/ths-models/mmm-wv-heteroskedastic-normalization-gYYYYMMDD.json``, see
    :doc:`aux_ml2_product`). Schema: ``aux_ml2/ths-models.schema.json``.

``input_normalisation.yaml``
    The file written by the training team, kept as the source. It also documents the old CWAVE
    of the 2024 models.

Both describe the inputs of the network: their order, the OCN variable each one is read from,
and its normalisation (``x_model = x_ocn / divisor``; ``null`` in the YAML, ``1.0`` in the JSON:
used as read). They are read by :func:`s1tools.sarhspredictor.aux_ml2.load_normalisation_factors`
(format chosen by the file extension) and give the same predictions (tested).

=====  ============================================  =================
index  input                                         normalisation
=====  ============================================  =================
0      ``oswNrcs`` (dB)                              none
1      ``oswNv``                                     none
2      ``oswIncidenceAngle`` (deg)                   / 38
3      ``oswHeading`` (deg)                          / 360
4      ``oswSkew``                                   none
5      ``oswKurt``                                   none
6-25   20 CWAVE, ``(k_gp, phi_hf)`` flattened        none
spec   ``oswCartSpecRe`` (185 × 128)                 / 2000
=====  ============================================  =================

The spectrum input belongs to the architecture but is not connected to the output: it can be
fed with zeros (the validation does so).

The OCN cell is ``oswLag = 2`` (tau2 − tau0), ``oswAzSize = 0``, ``oswRaSize = 0``.

New CWAVE
---------

The AUX_ML2 models take the CWAVE of the ``cwaves`` library, release ``2026.12.4`` (the training
used the commit ``172199b7``, whose ``cwaves`` package is identical to the release):

.. code-block:: python

   from cwaves import compute_cwaves
   from cwaves.client import ocn_cartesian_spectrum

   cwave = compute_cwaves(
       ocn_cartesian_spectrum(ds_ocn, lag=2),   # oswCartSpecRe + 1j*oswCartSpecIm, sinh grid
       cwave_wlmin=25, cwave_wlmax=600, cwave_Nk=4, cwave_Nphi=5, part="modulus",
   )

``ocn_cartesian_spectrum`` uses the physical wavenumbers ``oswKx / oswGroundRngSize`` and
``oswKy / oswAziSize`` (rad/m). The 2024 models use instead the old CWAVE of
:func:`s1tools.sarhspredictor.predict_hs_from_wv_ocn_cartesian_xspec.get_cwaves` (60–625 m).

The JSON file
-------------

.. literalinclude:: ../sar_features_normalisation_factors/s1-wv-heteroskedastic-normalization-g20261130.json
   :language: json

Its schema:

.. literalinclude:: ../aux_ml2/ths-models.schema.json
   :language: json

The YAML file of the training team
----------------------------------

.. literalinclude:: ../sar_features_normalisation_factors/input_normalisation.yaml
   :language: yaml
