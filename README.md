# BirthGuard AI

A postpartum hemorrhage (PPH) risk prediction system. It combines a Random
Forest model trained on maternal clinical data + vital-signs time series with
a real-time monitoring dashboard, so clinicians get an early risk score and
recommended actions instead of waiting for hemorrhage symptoms to appear.

## What's in here

```
BirthGuard-AI/
├── birthguard.html          # Self-contained hospital-monitor style demo (just open in a browser)
├── frontend/
│   ├── standalone.html      # Another self-contained single-file demo UI
│   ├── index.html           # Modular frontend shell (INCOMPLETE — see note below)
│   └── src/                 # CSS for index.html
├── backend/
│   ├── requirements.txt
│   └── app/
│       ├── main.py          # FastAPI app (endpoints: /, /health, /predict, /model/info, /patients/demo/{type})
│       ├── models.py        # Pydantic request/response schemas
│       └── prediction_engine.py
├── ml/
│   ├── feature_engineering.py   # Builds 67 engineered features per patient
│   ├── train_model.py           # Trains + saves the Random Forest model
│   ├── pph_predictor_model.pkl  # Trained model (already included)
│   ├── feature_scaler.pkl       # Fitted StandardScaler (already included)
│   └── model_metadata.json      # Feature order + training metrics
└── data/
    ├── patients_master.csv          # 5,000 patient records
    └── vital_signs_timeseries.csv   # Vitals time series for 320 of those patients
```

> **Note on `frontend/index.html`**: this file references JS files
> (`src/utils/api.js`, `src/utils/app.js`, etc.) that weren't present in the
> original project export, so it won't run as-is. Use `birthguard.html` or
> `frontend/standalone.html` instead — both are fully self-contained and
> already work. `index.html` is left in the repo in case you want to build
> out the modular version yourself.

## Quickest way to run it (no setup)

Just open **`birthguard.html`** (or `frontend/standalone.html`) directly in
a browser. Both are self-contained HTML/CSS/JS files with their own
simulated demo data and client-side risk logic — no backend or install
required.

```bash
# macOS
open birthguard.html
# Windows
start birthguard.html
# Linux
xdg-open birthguard.html
```

## Running the real ML backend (FastAPI)

The model is already trained and included (`ml/*.pkl`), so you can go
straight to running the API:

```bash
cd backend
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

uvicorn app.main:app --reload --app-dir app --port 8000
```

Then visit:
- `http://localhost:8000/docs` — interactive Swagger UI, try `/predict` directly
- `http://localhost:8000/health` — health check
- `http://localhost:8000/patients/demo/critical` and `/patients/demo/normal` — sample patient payloads

### Retraining the model from scratch

If you ever delete the `.pkl` files or change the feature engineering:

```bash
cd ml
pip install pandas numpy scikit-learn joblib
python3 train_model.py
```

This regenerates `pph_predictor_model.pkl`, `feature_scaler.pkl`, and
`model_metadata.json` in place.

## Notes on bugs fixed while packaging this repo

The original export had a few issues that would have broken it on a fresh
machine — fixed here so it runs out of the box:

1. **Hardcoded absolute paths** (`/home/claude/birthguard-ai/...`) in
   `main.py`, `prediction_engine.py`, and `train_model.py` — replaced with
   paths resolved relative to each file's own location.
2. **`PredictionEngine` never loaded the trained feature order** — at
   inference time it instantiated a fresh `FeatureEngineer()` whose
   `feature_names` list was empty (that list is only populated during
   training), which crashed every `/predict` call. Fixed by loading
   `feature_names` from `model_metadata.json` on init.
3. **Demo patient endpoint could pick a patient with no vitals** — only 320
   of the 5,000 patients in `patients_master.csv` have time-series vitals in
   `vital_signs_timeseries.csv`, but `/patients/demo/normal` picked the
   *first* non-PPH patient regardless, which sometimes had zero vitals rows
   and crashed the prediction. Fixed by filtering to patients who have
   vitals before selecting.
4. **CSS path mismatch** in `frontend/index.html` (referenced
   `src/styles/main.css`, actual file is at `src/main.css`) — corrected.

## Model performance

See `ml/model_metadata.json` for the full report. Trained on this synthetic
dataset, the Random Forest reaches very high separation (near-perfect
AUC) — worth treating with healthy skepticism, since the demo dataset is
synthetic and comparatively small (320 patients with vitals). Retrain on
real clinical data before drawing conclusions about real-world performance.

## Publishing to your own GitHub

```bash
cd BirthGuard-AI
git init
git add .
git commit -m "Initial commit: BirthGuard AI"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```
