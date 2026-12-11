# The Mirror That Lies 

## Files

```text
app/
  api.py
  demo.py
  launcher.py
  model.py
monitoring/
  drift.py
mlops/
  log_stage_results.py
tests/
  test_api.py
  test_drift.py
.github/workflows/
  ci.yml
Dockerfile
requirements.txt
```

## Required model

Stage 4 reuses the trained Stage 2 generator:

```text
outputs/stage2_dcgan_generator.pt
```

The model is not retrained here.

## Install Stage 4 dependencies

Activate the existing RK2 virtual environment first.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The local CUDA PyTorch installation should already exist from Stage 2.
`requirements.txt` intentionally does not reinstall PyTorch.

## FastAPI

Run:

```powershell
uvicorn app.api:app --reload
```

Open:

```text
http://127.0.0.1:8000/docs
```

Endpoints:

- `GET /health`
- `POST /predict`

Example request:

```json
{
  "age_group": "<35",
  "seed": 42,
  "n_images": 1
}
```

The response always labels the output as synthetic.

## Gradio demo

Run:

```powershell
python -m app.demo
```

Open:

```text
http://127.0.0.1:7860
```

Every output is labeled:

```text
SYNTHETIC IMAGE - NOT A REAL PERSON
```

## Tests

Run:

```powershell
pytest -q
```

The project contains more than five pytest tests.
API tests mock generation so CI does not need the trained model weights.

## Drift simulation

Run:

```powershell
python monitoring/drift.py
```

Output:

```text
outputs/stage4_drift_results.csv
```

Metrics:

- PSI: Population Stability Index.
- KS statistic: maximum difference between two empirical distributions.
- KS p-value below 0.05 is treated here as evidence of distribution shift.

PSI is used as a practical drift signal, not as proof of concept drift.

## MLflow

Log the existing Stage 2–4 results:

```powershell
python mlops/log_stage_results.py
```

Start the local UI:

```powershell
mlflow server --port 5000
```

Then open:

```text
http://127.0.0.1:5000
```

The script logs available FID, fairness, mitigation, and drift results.

## Docker — FastAPI

Before the build, make sure this file exists:

```text
outputs/stage2_dcgan_generator.pt
```

Build:

```powershell
docker build -t mirror-that-lies .
```

Run API:

```powershell
docker run --rm -p 8000:8000 mirror-that-lies
```

## Docker — Gradio

Use the same image:

```powershell
docker run --rm -e APP_MODE=gradio -e PORT=7860 -p 7860:7860 mirror-that-lies
```

The Docker image uses CPU PyTorch for portability.
The normal local Python environment can still use the RTX 3060 through CUDA.

## GitHub Actions

`.github/workflows/ci.yml` runs on push and pull request:

1. install dependencies;
2. run Ruff lint;
3. run pytest;
4. build the Docker image.

The CI workflow creates only a placeholder `.pt` file for the Docker build.
Tests do not claim that placeholder is a trained model.

## Rollback plan

The API model path is controlled by the `MODEL_PATH` environment variable.

Keep the current stable and previous generator weights as separate versioned files, for example:

```text
models/
  dcgan_v1.pt
  dcgan_v2.pt
```

Deploy the current model:

```powershell
$env:MODEL_PATH="models/dcgan_v2.pt"
uvicorn app.api:app
```

If monitoring or tests show a regression:

1. stop the current service;
2. set `MODEL_PATH` to the last stable model;
3. restart the service;
4. check `/health`;
5. run a small `/predict` smoke test;
6. record the rollback reason in MLflow or the Git history.

Example:

```powershell
$env:MODEL_PATH="models/dcgan_v1.pt"
uvicorn app.api:app
```

Do not delete the failed model immediately. Keep it for debugging and comparison.

## Stage 4 evidence for the report

Use:

- API screenshots from `/docs`;
- Gradio screenshot with the synthetic label;
- pytest result;
- GitHub Actions result;
- `stage4_drift_results.csv`;
- MLflow experiment screenshot;
- Docker build/run result.
