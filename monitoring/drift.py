
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def population_stability_index(
    reference,
    current,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    edges = np.quantile(
        reference,
        np.linspace(0, 1, bins + 1),
    )
    edges = np.unique(edges)

    if len(edges) < 3:
        minimum = min(reference.min(), current.min())
        maximum = max(reference.max(), current.max())
        edges = np.linspace(minimum, maximum, bins + 1)

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_pct = ref_counts / max(ref_counts.sum(), 1)
    cur_pct = cur_counts / max(cur_counts.sum(), 1)

    ref_pct = np.clip(ref_pct, eps, None)
    cur_pct = np.clip(cur_pct, eps, None)

    psi = np.sum(
        (cur_pct - ref_pct) *
        np.log(cur_pct / ref_pct)
    )
    return float(psi)


def drift_report(reference, current) -> dict:
    psi = population_stability_index(reference, current)
    ks = ks_2samp(reference, current)

    return {
        "PSI": float(psi),
        "KS_statistic": float(ks.statistic),
        "KS_p_value": float(ks.pvalue),
        "KS_drift_p_lt_0_05": bool(ks.pvalue < 0.05),
    }


def simulate_drift(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    reference = rng.normal(
        loc=0.0,
        scale=1.0,
        size=5000,
    )

    no_shift = rng.normal(
        loc=0.0,
        scale=1.0,
        size=5000,
    )

    shifted = rng.normal(
        loc=0.8,
        scale=1.25,
        size=5000,
    )

    rows = []

    for name, values in [
        ("no_shift", no_shift),
        ("simulated_shift", shifted),
    ]:
        report = drift_report(reference, values)
        report["scenario"] = name
        rows.append(report)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = Path("outputs")
    out.mkdir(exist_ok=True)

    results = simulate_drift()
    path = out / "stage4_drift_results.csv"
    results.to_csv(path, index=False)

    print(results.round(4).to_string(index=False))
    print(f"\nSaved: {path}")
