from pathlib import Path
import hashlib
import json
import pandas as pd

root = Path("outputs/results")

manifest = pd.read_csv(
    root / "emds6_evaluation_manifest_v2.csv",
    dtype={"class": str}
)

pool = pd.read_csv(
    root / "gt_guided_pool_683_v1.csv",
    dtype={"class": str}
)

paired = pd.read_csv(
    root / "paired_large_scale_602.csv",
    dtype={"class": str}
)

bench = pd.read_csv(
    root / "controlled_benchmark_63x3.csv",
    dtype={"class": str}
)

counts = manifest["evaluation_split"].value_counts()

expected = {
    "pilot": 10,
    "development": 21,
    "audited": 21,
    "future_candidate_pool": 683,
    "independent_holdout": 105
}

assert counts.to_dict() == expected
assert len(pool) == 683
assert len(paired) == 602
assert len(bench) == 189

keys = ["class", "image"]

holdout = set(map(
    tuple,
    manifest.loc[
        manifest["evaluation_split"]
        == "independent_holdout",
        keys
    ].to_numpy()
))

used = set(map(tuple, pool[keys].to_numpy()))

assert holdout.isdisjoint(used)

def sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

files = [
    "src/boundary_algorithms.py",
    "src/70_prepare_gt_guided_pool.py",
    "src/71_large_scale_first_pass.py",
    "outputs/results/emds6_evaluation_manifest_v2.csv",
    "outputs/results/gt_guided_pool_683_v1.csv"
]

hashes = {p: sha256(p) for p in files}

protocol = {
    "status": "frozen_before_independent_holdout",
    "date": "2026-11-04",
    "study": "EMDS-6 GT-guided boundary path optimization",
    "data": expected,
    "algorithms": [
        "DP", "Dijkstra", "Hybrid"
    ],
    "cost_function": "fixed_Sobel_1_plus_9_times_1_minus_normalized_gradient",
    "hybrid_corridor_radius_px": 8,
    "endpoint_protocol": "symmetric_floor_width_v1",
    "ground_truth_use": (
        "GT-guided A/B and ROI selection; "
        "GT boundary used for evaluation"
    ),
    "dp_feasibility": "dx > 0 and abs(dy) <= dx",
    "primary_quality_metric": (
        "mean nearest GT boundary distance "
        "in pixels, averaged along path"
    ),
    "additional_metrics": [
        "percentage of path pixels within 2 px",
        "total Sobel path cost",
        "algorithm feasibility",
        "severe additional boundary error > 5 px"
    ],
    "paired_comparison": (
        "DP, Dijkstra, Hybrid on common "
        "geometrically eligible images"
    ),
    "numerical_error_tolerance_px": 0.001,
    "numerical_cost_tolerance": 0.001,
    "statistics": {
        "paired_sign_test": "exclude numerical ties",
        "bootstrap": "resample 21 classes",
        "bootstrap_repetitions": 5000,
        "bootstrap_seed": 2026,
        "confidence_interval": "percentile 95%"
    },
    "limitations": [
        "Not an automatic mask-free boundary detector",
        "GT used to choose endpoints and ROI",
        "No algorithm tuning on independent holdout",
        "Tracemalloc is not total system RAM"
    ],
    "source_sha256": hashes
}

out = root / "pre_holdout_protocol_278.json"

serialized = json.dumps(
    protocol,
    indent=2,
    ensure_ascii=False
) + "\n"

if out.exists():
    assert out.read_text(
        encoding="utf-8"
    ) == serialized, (
        "Onceden kayitli protokol farkli! "
        "Uzerine yazilmadi."
    )
else:
    out.write_text(
        serialized, encoding="utf-8"
    )

print("\n=== ADIM 278: PROTOKOL KILIDI ===")
print("Veri bolumleri: DOGRULANDI")
print("Havuz: 683")
print("Eslestirilmis analiz: 602")
print("Benchmark: 189 kayit")
print("Bagimsiz test: 105")
print("Holdout ile havuz cakismasi: 0")
print("Algoritma surumleri: SHA256 kaydedildi")
print("Protokol:", out)
print("Protokol SHA256:", sha256(out))
print("Algoritmalar calistirilmadi.")
print("105 test goruntusunun icerigi acilmadi.")
