# Photometric detectors

Each detector evaluates a signal or physical check and returns evidence to its scientific pipeline.

| Signal | Modules |
|---|---|
| Lensing and orbital modulation | [Microlensing](microlensing.py), [self-lensing](self_lensing.py), [ellipsoidal modulation](ellipsoidal.py), [Doppler beaming](doppler_beaming.py), and [flickering](accretion_flickering.py) |
| Periodic dimming | [BLS](bls_detector.py) and [transit search and vetting](../exoplanets/detectors.py) |
| Contamination and stellar activity | [Centroid motion](centroid_veto.py) and [harmonics and phase coherence](eccentric_harmonics.py) |
| Brief brightenings | [Brightness peaks, adjacent samples, and morphology](../brightness_excursions/detector.py) |

[Methods and references](../../docs/methods/README.md) · [Scientific pipelines](../domain/README.md)
