from pathlib import Path
import numpy as np
import pandas as pd

root = Path("outputs/results")

df = pd.read_csv(
    root / "large_scale_first_pass_683.csv",
    dtype={"class": str}
)

manifest = pd.read_csv(
    root / "emds6_evaluation_manifest_v2.csv",
    dtype={"class": str}
)

keys = ["class", "image"]

df["class"] = df["class"].str.zfill(2)
manifest["class"] = manifest["class"].str.zfill(2)

assert len(df) == 683 * 3
assert not df.duplicated(keys + ["algorithm"]).any()

pool = manifest.loc[
    manifest["evaluation_split"] == "future_candidate_pool",
    keys
]

assert set(map(tuple, df[keys].to_numpy())) == set(
    map(tuple, pool.to_numpy())
)

statuses = df.pivot(
    index=keys,
    columns="algorithm",
    values="status"
)

assert set(statuses.columns) == {
    "DP", "Dijkstra", "Hybrid"
}

complete = statuses.eq("success").all(axis=1)

assert int(complete.sum()) == 602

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

paired = wide.loc[complete].copy()

paired.columns = [
    f"{metric}_{algorithm.lower()}"
    for metric, algorithm in paired.columns
]

paired = paired.reset_index()

for metric in metrics:
    for algorithm in ["dp", "dijkstra", "hybrid"]:
        col = f"{metric}_{algorithm}"
        paired[col] = pd.to_numeric(
            paired[col], errors="raise"
        )
        assert paired[col].notna().all()

tol_cost = 1e-3
tol_error = 1e-3

dp = paired["total_cost_dp"]
dj = paired["total_cost_dijkstra"]
hy = paired["total_cost_hybrid"]

paired["cost_dp_minus_dj"] = dp - dj
paired["cost_hybrid_minus_dj"] = hy - dj

paired["error_hybrid_minus_dj"] = (
    paired["mean_error_px_hybrid"]
    - paired["mean_error_px_dijkstra"]
)

paired["error_dp_minus_dj"] = (
    paired["mean_error_px_dp"]
    - paired["mean_error_px_dijkstra"]
)

violations = (
    (dj > hy + tol_cost)
    | (hy > dp + tol_cost)
)

print("\n=== ADIM 269: 602 ESLESTIRILMIS GORUNTU ===")

print("Tam uc yonlu karsilastirma:", len(paired))

print("\nAYNI 602 GORUNTUDE MEDYANLAR")

for metric in metrics:
    print(f"\n{metric}")
    for algorithm in ["dp", "dijkstra", "hybrid"]:
        values = paired[f"{metric}_{algorithm}"]
        print(
            f"  {algorithm:10s}: "
            f"{values.median():.3f}"
        )

print("\n=== MALIYET KONTROLU ===")

print(
    "Dijkstra <= Hibrit <= DP ihlali:",
    int(violations.sum())
)

print(
    "Hibrit ve Dijkstra ayni maliyet:",
    int(
        (hy-dj).abs().le(tol_cost).sum()
    ), "/602"
)

print(
    "Medyan Hibrit ek maliyeti:",
    round((hy-dj).median(), 3)
)

if violations.any():
    print("\nMALIYET SIRALAMASI IHLALLERI")
    print(
        paired.loc[violations, [
            "class", "image",
            "total_cost_dp",
            "total_cost_dijkstra",
            "total_cost_hybrid"
        ]].head(15).to_string(index=False)
    )

print("\n=== BIYOLOJIK SINIR KARSILASTIRMASI ===")

for label, column in [
    ("Hibrit - Dijkstra", "error_hybrid_minus_dj"),
    ("DP - Dijkstra", "error_dp_minus_dj")
]:
    delta = paired[column]

    print(f"\n{label}")
    print(
        "Dijkstra'dan daha yakin:",
        int((delta < -tol_error).sum())
    )
    print(
        "Dijkstra'dan daha uzak:",
        int((delta > tol_error).sum())
    )
    print(
        "Esit / tolerans icinde:",
        int((delta.abs() <= tol_error).sum())
    )
    print(
        "Medyan hata farki:",
        round(delta.median(), 3), "px"
    )

print("\n=== EN BUYUK HIBRIT SINIR HATALARI ===")

print(
    paired.sort_values(
        "error_hybrid_minus_dj",
        ascending=False
    )[[
        "class", "image",
        "mean_error_px_dijkstra",
        "mean_error_px_hybrid",
        "error_hybrid_minus_dj",
        "cost_hybrid_minus_dj"
    ]].head(10).round(3).to_string(index=False)
)

out = root / "paired_large_scale_602.csv"
paired.to_csv(out, index=False)

print("\nKaydedildi:", out)
print("Algoritmalar yeniden calistirilmadi.")
print("105 bagimsiz test goruntusune dokunulmadi.")
