
from pathlib import Path
import re

import mlflow
import pandas as pd


OUT = Path("outputs")


def safe_name(text: str) -> str:
    text = str(text).strip().lower()
    return re.sub(r"[^a-z0-9_]+", "_", text).strip("_")


def log_csv_artifact(path: Path):
    if path.exists():
        mlflow.log_artifact(str(path))


def main():
    mlflow.set_experiment("mirror-that-lies")

    with mlflow.start_run(run_name="rk2_stage4_summary"):
        mlflow.log_params(
            {
                "generator": "conditional_dcgan",
                "image_size": 64,
                "latent_dim": 64,
                "dataset": "UTKFace subset",
            }
        )

        fid_path = OUT / "stage2_fid.csv"
        if fid_path.exists():
            fid = pd.read_csv(fid_path)
            for _, row in fid.iterrows():
                model = safe_name(row["model"])
                mlflow.log_metric(
                    f"fid_{model}",
                    float(row["FID"]),
                )
            mlflow.log_artifact(str(fid_path))

        fairness_path = OUT / "stage3_fairness_bootstrap_ci.csv"
        if fairness_path.exists():
            fairness = pd.read_csv(fairness_path)
            for _, row in fairness.iterrows():
                metric = safe_name(row["metric"])
                mlflow.log_metric(
                    f"{metric}_estimate",
                    float(row["estimate"]),
                )
                mlflow.log_metric(
                    f"{metric}_ci_low",
                    float(row["ci_low"]),
                )
                mlflow.log_metric(
                    f"{metric}_ci_high",
                    float(row["ci_high"]),
                )
            mlflow.log_artifact(str(fairness_path))

        for filename in [
            "stage3_majority_amplification.csv",
            "stage3_mitigation_tradeoff.csv",
            "stage4_drift_results.csv",
            "Model_Card_Stage3.md",
        ]:
            log_csv_artifact(OUT / filename)

        print("MLflow run saved.")
        print("Open the UI with: mlflow server --port 5000")


if __name__ == "__main__":
    main()
