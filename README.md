# Battlefield Casualty Triage Optimization Using AI

An academic decision-support prototype that estimates casualty severity from vital signs, explains the estimate, assigns a triage category with clinical rules, and allocates limited medical resources. A medic always makes the final decision.

> **Safety notice:** This is a research prototype and **not a medical device**. It uses simulated sensor data and NEWS2-derived labels. It has had no clinical validation and must not be used for real triage.

## How it works

**Pipeline:** Simulator → API and validation → ML severity score (0–100) with SHAP explanation → NEWS2 rules (RED / YELLOW / GREEN / BLACK) → SQLite store → resource allocator → Flutter dashboard

- **ML estimates:** a Gradient Boosting regressor produces the severity score.
- **Rules decide:** NEWS2 plus a bleeding bonus sets the triage category.
- **The medic decides:** a `needs_review` flag marks cases where the model score and the rule score differ by more than 10 points.

## Project structure

| Folder | Contents |
| --- | --- |
| `backend/` | FastAPI service, schemas and SQLite store |
| `ml/` | Labelling, preprocessing, training, validation, SHAP explanations, evaluation |
| `optimization/` | Greedy resource allocator |
| `sensor_simulator/` | Seeded simulator with fault injection |
| `scripts/` | Demo seeding and live streaming |
| `flutter_app/` | Flutter web medic dashboard |
| `tests/` | 42 automated tests |
| `data/`, `docs/` | Cleaned data, evaluation results, figures and screenshots |

## Setup

```
python -m venv .venv312
.venv312\Scripts\activate
pip install -r requirements.txt
```

## Run

Start the backend and keep it running:

```
python -m uvicorn backend.app.main:app --reload --port 8000
```

API documentation is at http://127.0.0.1:8000/docs

In a second terminal, load demo data or stream simulated readings:

```
python scripts/seed_demo.py
python scripts/stream_demo.py
```

In a third terminal, start the dashboard:

```
cd flutter_app
flutter run -d chrome
```

## Tests and evaluation

```
python -m pytest -v
python ml/evaluate.py
python ml/make_figures.py
```

## Results (simulated data)

| Measure | Value |
| --- | --- |
| Test RMSE / MAE / R² | 4.69 / 3.51 / 0.895 |
| ROC-AUC (high-risk detection) | 0.924 |
| Automated tests | 42 passed |
| Explanation latency (mean) | about 21 ms |
| `POST /vitals` latency (mean) | about 26 ms |
| Allocator time, 200 casualties (mean) | about 0.2 ms |

## Limitations

- Labels are NEWS2-derived proxies on a simulated population, so there is no clinical validation.
- Classes are imbalanced (RED 43%, YELLOW 3%, BLACK 0.4%).
- The ML gain over the plain rule is modest, and sensor noise changes about 12.6% of categories.
- The model was selected on the test set, with no separate validation split or cross-validation.
- The greedy allocator can leave oxygen and blood underused.
- No hardware was used, and offline operation has not been tested.

## Authors

| Name | Role |
| --- | --- |
| Abdul Hadi | Team Lead |
| Maaz Amaravati | Team Member |
| Syed Reehan | Team Member |


[Final review presentation](docs/presentation/Battlefield_Casualty_Triage_Final_Review.pdf)
