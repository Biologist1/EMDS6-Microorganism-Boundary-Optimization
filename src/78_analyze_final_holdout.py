from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest

root = Path("outputs/results")

df = pd.read_csv(
    root / "final_holdout_results_105.csv",
    dtype={"class": str}
)

keys = ["class", "image"]

assert len(df) == 315
assert not df.duplicated(
    keys + ["algorithm"]
).any()

status = df.pivot(
    index=keys,
    columns="algorithm",
    values="status"
)

eligible = status.eq("success").all(axis=1)
assert int(eligible.sum()) == 96

metrics = [
    "total_cost",
    "mean_error_px",
    "within_2px_pct"
]

wide = df.pivot(
    index=keys,
    columns="algorithm",
    values=metrics
)

paired = wide.loc[eligible].copy()

paired.columns = [
    f"{metric}_{algorithm.lower()}"
    for metric, algorithm in paired.columns
]

paired = paired.reset_index()

assert len(paired) == 96
assert not paired.isna().any().any()

paired["error_hybrid_minus_dj"] = (
    paired["mean_error_px_hybrid"]
    - paired["mean_error_px_dijkstra"]
)

paired["error_dp_minus_dj"] = (
    paired["mean_error_px_dp"]
    - paired["mean_error_px_dijkstra"]
)

paired["cost_hybrid_minus_dj"] = (
    paired["total_cost_hybrid"]
    - paired["total_cost_dijkstra"]
)

paired["within2_hybrid_minus_dj"] = (
    paired["within_2px_pct_hybrid"]
    - paired["within_2px_pct_dijkstra"]
)

tol = 0.001

assert (
    paired["total_cost_dijkstra"]
    <= paired["total_cost_hybrid"] + tol
).all()

assert (
    paired["total_cost_hybrid"]
    <= paired["total_cost_dp"] + tol
).all()

print("\n=== ADIM 281: BAGIMSIZ TEST ANALIZI ===")
print("Eslestirilmis goruntu:", len(paired))

print("\nAYNI 96 GORUNTUDE MEDYANLAR")

for metric in metrics:
    print(f"\n{metric}")

    for algorithm in ["dp", "dijkstra", "hybrid"]:
        values = paired[
            f"{metric}_{algorithm}"
        ]

        print(
            f"  {algorithm:10s}: "
            f"{values.median():.3f}"
        )

print("\n=== HIBRIT - DIJKSTRA ===")

cost_delta = paired["cost_hybrid_minus_dj"]

print(
    "Ayni maliyet:",
    int((cost_delta.abs() <= tol).sum()),
    "/96"
)

print(
    "Medyan ek maliyet:",
    round(cost_delta.median(), 3)
)

for column, label in [
    ("error_hybrid_minus_dj", "Hibrit - Dijkstra"),
    ("error_dp_minus_dj", "DP - Dijkstra")
]:
    delta = paired[column]

    better = int((delta < -tol).sum())
    worse = int((delta > tol).sum())
    equal = int((delta.abs() <= tol).sum())

    n = better + worse

    pvalue = (
        binomtest(worse, n, 0.5).pvalue
        if n else float("nan")
    )

    print(f"\n{label}")
    print("Daha yakin:", better)
    print("Daha uzak:", worse)
    print("Tolerans icinde:", equal)
    print("Isaret testi p:", f"{pvalue:.8g}")
    print(
        "Ortalama hata farki:",
        round(delta.mean(), 4), "px"
    )
    print(
        "Medyan hata farki:",
        round(delta.median(), 4), "px"
    )

delta = paired["error_hybrid_minus_dj"]

groups = [
    group["error_hybrid_minus_dj"].to_numpy()
    for _, group in paired.groupby("class")
]

assert len(groups) == 21

rng = np.random.default_rng(2026)

means = []
severe_rates = []

for _ in range(5000):
    indices = rng.integers(
        0, len(groups), size=len(groups)
    )

    values = np.concatenate([
        groups[i] for i in indices
    ])

    means.append(values.mean())
    severe_rates.append(
        100*np.mean(values > 5)
    )

print("\n=== SINIF DUZEYINDE BOOTSTRAP ===")
print("Sinif:", len(groups))
print("Tekrar: 5000")

print("\nOrtalama Hibrit ek hatasi:")
print(round(delta.mean(), 4), "px")

print("95% GA:")
print(np.round(
    np.percentile(means, [2.5, 97.5]), 4
))

print("\nHibrit ek hata >5 px:")
print(
    int((delta > 5).sum()),
    "/96"
)

print("Oran: %.3f%%" % (
    100*np.mean(delta > 5)
))

print("95% GA:")
print(np.round(
    np.percentile(
        severe_rates, [2.5, 97.5]
    ), 3
))

out = root / "final_paired_holdout_96.csv"
paired.to_csv(out, index=False)

print("\nKaydedildi:", out)
print("Algoritmalar yeniden calistirilmadi.")
print("Parametreler degistirilmedi.")
print("Bu nihai bagimsiz test analizidir.")
