# Astro Sentinel

Astro Sentinel analyzes **TESS** photometry for candidate signatures of **stellar-mass black holes**,
**exoplanets**, and **optical transients (brightness excursions)**. It downloads and cleans each target's
light curve once, runs all three scientific pipelines in parallel, and records physical checks, catalog
matches, and ML/DL diagnostics to support follow-up.

---

## System Architecture & High-Level Flow

The console, web observatory, and historical sync all share [`GeneralPipeline`](pipeline/README.md).
Each target is acquired once and evaluated across the three independent modality packages:

```mermaid
flowchart TD
    A["Start console, web scanner, priority target, or historical sync"] --> B["Select target and resolve TIC identifier"]
    B --> C["General pipeline downloads and cleans TESS photometry"]
    C --> D{"Usable light curve?"}
    C -->|Preparation error| X["Record ERROR"]
    X --> M
    D -->|No| E["Record NO_DATA"]
    D -->|Yes| F["Query catalogs and prepare shared inputs"]
    F --> G["Black hole pipeline"]
    F --> H["Exoplanet pipeline"]
    F --> I["Brightness excursion pipeline"]
    G --> J["Join results and record branch errors"]
    H --> J
    I --> J
    J --> Y{"Console session?"}
    Y -->|Yes| Z["Print validation audit per TIC"]
    Z --> M
    Y -->|No| K["Save status, candidate verdicts and branch flags in SQLite"]
    K --> L["Publish eligible alerts and expose results to dashboard"]
    E --> M["Finish target"]
    L --> M
```

### Documentation & Modality Guides

| Area | Guide |
|---|---|
| **General Pipeline** | [`pipeline/README.md`](pipeline/README.md) · [`pipeline/shared/README.md`](pipeline/shared/README.md) |
| **Black Holes** *(detectors, analysis, `BlackHoleSignatureNet`, metrics)* | [`pipeline/black_holes/README.md`](pipeline/black_holes/README.md) |
| **Exoplanets** *(TLS, vetos, RF+SVM, `DeepTransitNet`, metrics)* | [`pipeline/exoplanets/README.md`](pipeline/exoplanets/README.md) |
| **Brightness Excursions** *(optical transients & peak morphology)* | [`pipeline/brightness_excursions/README.md`](pipeline/brightness_excursions/README.md) |
| **Architecture & Methods** | [`docs/architecture/README.md`](docs/architecture/README.md) · [`docs/architecture.html`](docs/architecture.html) · [`docs/methods/README.md`](docs/methods/README.md) |

---

## Local Installation & Setup

### Prerequisites
- Python **3.11** (3.11.5+ recommended).

### 1. Clone and install dependencies
```bash
git clone https://github.com/corozco-personal/astro-sentinel.git
cd astro-sentinel

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment variables (optional)
```bash
cp .env.example .env
```
Set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env` if you want Telegram alerts.

### 3. Run locally

**Web Observatory (Dashboard + Virtual Sky + Live Pipeline Terminal):**
```bash
.venv/bin/python -u app/server.py
```
Open **`http://127.0.0.1:5055`** in your browser.

**Console mode (single-star or batch audit without Flask):**
```bash
.venv/bin/python -u -m pipeline.console --max-targets 5
```

**Automated tests:**
```bash
.venv/bin/python -m pytest tests/ -v
```

---

## License

MIT License.
