# Citi Bike Demand Platform

Bike-share operators lose money two ways: too few bikes at a busy station, or a truck sent to a station that did not need it. This platform turns 60 million public Citi Bike rides into hourly demand predictions that help decide where bikes should go.

It runs the full path on a laptop with Docker Compose: ingest, clean, audit, train, score every hour, and serve the result through an API and a dashboard.

![Line chart: over the test period, wrong predictions cost 4,050 penalty units with the model and 6,740 when repeating last week](docs/images/model-vs-last-week.png)

## Results

Pipeline figures come from a full local run in August 2026. Model figures come from the held-out test period, 1,833 hours from March 16 to May 31, 2026.

| Measure | Result |
|---|---|
| Rides processed | 60,307,939 across 17 months (January 2025 to May 2026) |
| Rides rejected by quality checks and kept in quarantine | 49,172 (0.082%) |
| Months passing the coverage audit | 17 of 17 |
| Best model | LightGBM tuned with Optuna, chosen from six experiments |
| Accuracy over low, normal and high demand | 82%, against 71% for "same hour last week" |
| Cost of wrong predictions | About 40% lower than "same hour last week" (4,050 against 6,740 penalty units) |

**Scope:** the model covers the busiest station (`6140.05`). Penalty units are a stand-in for business cost, not dollars. Savings vary by period: across 13-day stretches of the test period they ranged from 26% to 52%.

**Built with:** Apache Spark, Apache Iceberg, Airflow, PostgreSQL, LightGBM, Optuna, FastAPI, Streamlit and Docker Compose.

## How it works

```mermaid
flowchart LR
  A[Monthly ride files] --> B[Bronze<br/>raw rides + checksum ledger]
  B --> C{Silver<br/>write, audit, publish}
  C -->|pass| D[Gold<br/>station-hour demand]
  C -->|fail| Q[Quarantine]
  D --> E[Model training]
  E --> F[Hourly scoring]
  D --> F
  F --> G[(PostgreSQL)]
  G --> H[FastAPI]
  H --> I[Streamlit dashboard]
```

Choices worth a look:

- **Bad data never reaches reports.** Each month is written to a candidate table and audited before it is published. Rejected rows are kept for review ([jobs/silver_wap.py](jobs/silver_wap.py)).
- **Files are safe to load twice.** A checksum ledger stops a repeated file from being counted again ([jobs/bronze_ingest.py](jobs/bronze_ingest.py)).
- **No peeking at the future.** Splits follow time order and every rolling feature is shifted ([jobs/ml_features.py](jobs/ml_features.py)).
- **The model is tuned for cost, not accuracy.** Missing high demand costs more than over-preparing, so training minimizes that cost ([jobs/ml_experiments.py](jobs/ml_experiments.py)).

## Services

| Service | URL | Login |
|---|---|---|
| Streamlit | http://localhost:8501 | none |
| Airflow | http://localhost:8080 | `admin` / `admin` |
| Jupyter | http://localhost:8888 | token `dev_token` |
| FastAPI docs | http://localhost:8000/docs | none |

## Run from a clean checkout

```bash
bash init.sh
docker compose up -d --build
```

In Airflow, unpause DAGs 1–3. Keep DAG 4 paused until training completes.

Download and convert all 17 official monthly archives (about 10.4 GiB compressed):

```bash
docker compose exec -T jupyter-notebook \
  python /opt/airflow/jobs/download_raw_data.py --start 2025-01 --end 2026-05
```

Publish the monthly manifests and allow Airflow to build Bronze/Silver/Gold:

```bash
bash run_all_months.sh
```

Audit and train:

```bash
docker compose exec -T jupyter-notebook python /opt/airflow/jobs/audit_gold_coverage.py
docker compose exec -T jupyter-notebook python /opt/airflow/jobs/ml_train_pipeline.py
```

Unpause DAG 4, then create historical predictions for May 2026:

```bash
bash backfill_x_days.sh
```

The script triggers the scoring DAG once for each of 312 hours. To score the same range faster in a single Spark session, use [jobs/ml_backfill_score.py](jobs/ml_backfill_score.py).

Scheduled runs shift the clock back three months, so a run in August 2026 predicts May 2026. Hours without actual ride counts are skipped.

Verify:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/stations
```

## Data contract

Official fields retained in Bronze include ride ID/type, start/end timestamps, station names/IDs, coordinates, and member/casual status. Silver rejects missing IDs/timestamps/stations, invalid time order or duration, invalid coordinates/member type, source-month mismatch, and duplicate ride IDs. Audit results are stored in `nyc.audit.wap_audit_results`; rejected rows go to `nyc.quarantine.citibike_trips`.

Gold ML contains only station ID/name, station-hour timestamp, and ride count. Training reconstructs explicit zero-demand hours and uses chronological splits. All rolling features are shifted to prevent target leakage.

## Model and baseline

Demand is classified as Low/Normal/High using q25/q75 thresholds fitted on training data only. Optuna minimizes the asymmetric operational penalty matrix. Features include weekly/daily/hourly lags, rolling statistics, cyclical time, rush-hour indicators, demand velocity, acceleration, and short-versus-long trend gaps.

The business baseline is **the same station and same hour 168 hours earlier**, not the previous hour.

## Shut down

```bash
docker compose down
```

This preserves data and database volumes. `docker compose down -v` deletes database state and should only be used for an intentional full reset.

## Credits

Trip data comes from the official [Citi Bike system data](https://citibikenyc.com/system-data). The project adapts a course architecture built for taxi trips to Citi Bike data. Logins in this repository are defaults for local use only.
