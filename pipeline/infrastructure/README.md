# Infrastructure

| Adapter | Responsibility |
|---|---|
| [Catalogs](catalogs/README.md) | Source identification, stellar properties, and candidate verification. |
| [Photometry](photometry/README.md) | Acquisition and preparation of TESS light curves. |
| [Outputs](outputs/README.md) | Reports, finder charts, proposals, and alerts. |

[Application composition](../application/composition.py) wires these adapters into the pipelines.
