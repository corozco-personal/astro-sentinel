# TESS photometry

[`TESSClient.fetch_lightcurve`](tess_client.py) uses Lightkurve to find calibrated photometry in MAST. The client removes missing values, normalizes flux, and clips extreme values. The general pipeline prepares one light curve per target and shares it with registered modalities.

The [exoplanet training command](../../../exoplanets/ml/train_model.py) also accepts local SPOC FITS light curves.
