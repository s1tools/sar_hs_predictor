sar_hs_predictor
================

Total significant wave height (Hs) predictor for the Sentinel-1 WV OCN Level-2 product.

The library provides the ``oswTotalHs`` and ``oswTotalHsStdev`` variables of the ESA OCN WV
product (IPF): a heteroskedastic neural network (Quach et al. 2020) predicts the mean and the
standard deviation of Hs from 26 scalar inputs, 6 OCN parameters and 20 CWAVE parameters
computed from the cartesian cross-spectrum ``oswCartSpecRe/Im``.

.. toctree::
   :maxdepth: 2

   installation
   aux_ml2
   aux_ml2_product
   normalisation
   usage
   validation
   api

* GitHub: https://github.com/s1tools/sar_hs_predictor
* CWAVE library: https://github.com/s1tools/CWAVES
