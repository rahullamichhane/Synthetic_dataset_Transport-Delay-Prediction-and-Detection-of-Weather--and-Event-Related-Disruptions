# Public Transport Delay Detection — Real Toronto (TTC) Data

Predict whether a **real** Toronto Transit Commission (TTC) delay incident is
*significantly delayed* (`Min Delay ≥ 10` minutes), using **real TTC operational
records** (bus, streetcar, subway, 2024) enriched with **real** daily weather and
**real** public-holiday event features.

> **Data provenance.** This project uses **exclusively real** TTC open-data
> records (https://open.toronto.ca/) plus real weather and real public-holiday
> features. **No synthetic data is used anywhere** — not for training, evaluation,
> or demonstration.

See [`docs/manuscript.md`](docs/manuscript.md) for the consolidated manuscript
(title, abstract, methods, results, references).

## Setup

```bash
<<<<<<< HEAD

=======
cd Public_Transport_Delays
>>>>>>> 6bf095f (Merge remote and local changes)
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the full pipeline

```bash
source .venv/bin/activate
python main.py
```

This downloads the real TTC data (cached under `data/raw/`), trains six
imbalance-aware models plus a majority-class baseline on a **chronological**
split, runs the **ablation** study, and writes tables/figures/models to
`output/`.

## Dashboard

<<<<<<< HEAD
        Activate Virtual Environment
       source .venv/bin/activate

run python
python main.py

=======
```bash
>>>>>>> 6bf095f (Merge remote and local changes)
streamlit run dashboard/app.py
```

## What is evaluated

- **Class imbalance** handled during training only (`class_weight`,
  `scale_pos_weight`, balanced `sample_weight`, minority oversampling).
- **Majority-class baseline** for fair comparison.
- **Metrics:** accuracy plus balanced accuracy, macro F1, specificity, ROC-AUC,
  and precision–recall AUC.
- **Chronological evaluation** (Jan–Aug train, Sep–Dec test) to test forecasting
  of future delays.
- **Ablation:** remove weather / event / time feature groups individually.

## Project layout

```
src/data_real.py     real TTC data download, weather/holiday joins, feature schema
src/preprocessing.py feature groups, ColumnTransformer, chronological split
src/metrics.py       imbalance-aware metrics + curve data
src/models.py        imbalance-aware models + majority baseline
src/ablation.py      leave-one-group-out ablation
src/streaming.py     rolling-window replay of real records
main.py              end-to-end pipeline
dashboard/app.py     Streamlit dashboard
docs/manuscript.md   consolidated manuscript
docs/algorithm.md    algorithm description
docs/flowchart.md    system flowchart
```

## Data sources

- TTC Bus / Streetcar / Subway Delay Data (2024), Toronto Open Data Portal.
- Open-Meteo historical weather archive (Toronto daily weather).
- Ontario public-holiday calendar (deterministic event feature).# Public_Transport_Delays
# Public_Transport_Delays
# Public_Transport_Delays
