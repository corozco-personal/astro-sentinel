# TESS photometry

[`TESSClient.fetch_lightcurve`](tess_client.py) uses Lightkurve to find calibrated photometry in MAST. The client removes missing values, normalizes flux, and clips extreme values. The general pipeline prepares one light curve per target and shares it with registered modalities.

[`MultiSectorStitcher`](multi_sector_stitcher.py) provides a separate path for combining observations across sectors. The [training command](../../validation/README.md) also accepts local SPOC FITS light curves.
