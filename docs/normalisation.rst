Input normalisation
===================

``sar_features_normalisation_factors/input_normalisation.yaml`` describes the inputs of the
network: their order, the OCN variable each one is read from, and its normalisation factor
(``x_model = x_ocn / factor``, ``null``: used as read). It is read by
:func:`s1tools.sarhspredictor.aux_ml2.load_normalisation_factors`, the only place to adapt if the
format of the file changes.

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

The file
--------

.. literalinclude:: ../sar_features_normalisation_factors/input_normalisation.yaml
   :language: yaml
