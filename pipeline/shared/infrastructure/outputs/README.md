# Reports and alerts

| Component | Output |
|---|---|
| [Report generator](report_generator.py) | JSON report and diagnostic light curve plot. |
| [Proposal generator](proposal_generator.py) | Observation proposal PDF generation. |
| [Unified alert notifier](notifier.py) | Single `AlertNotifier` applying per-modality `AlertContract` (`black_hole`, `exoplanet`) for JSONL logging and Telegram/webhook delivery. |

These adapters consume results from the [scientific pipelines](../../domain/README.md).
