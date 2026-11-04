from pathlib import Path
import sys
import gc
import time
import tracemalloc

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from boundary_algorithms import (
    build_cost_map,
    solve_dp,
    solve_dijkstra,
    solve_hybrid
)

root = Path("data/extracted/EMDS-6")

configs = pd.read_csv(
    "outputs/results/gt_guided_ab_audited_21.csv",
    dtype={"class": str}
)

REPEATS_TIME = 20
REPEATS_MEMORY = 5

rows = []

print("\n=== REFERANS DESTEKLI PERFORMANS DENEYI ===")

for _, r in configs.iterrows():
    cls = r["class"].zfill(2)

    if not bool(r["dp_feasible"]):
        print(f"Sinif {cls}: geometrik olarak ayrildi")
        continue

    image = cv2.imread(str(
        root / "EMDS5-Original"
        / cls / r["image"]
    ))
    assert image is not None

    cost = build_cost_map(image)

    A = (int(r["ax"]), int(r["ay"]))
    B = (int(r["bx"]), int(r["by"]))
    ymin = int(r["ymin"])
    ymax = int(r["ymax"])

    args = (cost, A, B, ymin, ymax)

    methods = {
        "DP": lambda: solve_dp(*args),
        "Dijkstra": lambda: solve_dijkstra(*args),
        "Hybrid": lambda: solve_hybrid(
            *args, radius=8
        )
    }

    for name, function in methods.items():

        # Isinma calismasi: olcume dahil degil
        warmup = function()
        del warmup
        gc.collect()

        times = []

        for _ in range(REPEATS_TIME):
            start = time.perf_counter()
            output = function()
            elapsed = time.perf_counter() - start

            times.append(elapsed * 1000)
            del output

        peaks = []

        for _ in range(REPEATS_MEMORY):
            gc.collect()

            tracemalloc.start()
            baseline, _ = tracemalloc.get_traced_memory()

            output = function()

            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            peaks.append(
                max(0, peak - baseline) / 1024
            )

            del output

        rows.append({
            "class": cls,
            "image": r["image"],
            "algorithm": name,
            "roi_pixels": (
                (B[0] - A[0] + 1)
                * (ymax - ymin + 1)
            ),
            "time_repeats": REPEATS_TIME,
            "median_ms": float(np.median(times)),
            "mean_ms": float(np.mean(times)),
            "p95_ms": float(np.percentile(times, 95)),
            "memory_repeats": REPEATS_MEMORY,
            "median_extra_peak_kib": float(
                np.median(peaks)
            ),
            "mean_extra_peak_kib": float(
                np.mean(peaks)
            )
        })

        print(
            f"Sinif {cls} | {name:<8} | "
            f"{np.median(times):.2f} ms | "
            f"{np.median(peaks):.2f} KiB"
        )

result = pd.DataFrame(rows)

out = Path(
    "outputs/results/gt_guided_benchmark_20x3.csv"
)
out.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(out, index=False)

print("\n=== ALGORITMA PERFORMANS MEDYANLARI ===")

summary = result.groupby("algorithm")[
    ["median_ms", "median_extra_peak_kib"]
].median()

print(summary.round(2).to_string())

print("\nIslenen goruntu:", result["class"].nunique())
print("Toplam algoritma kaydi:", len(result))

print("\nKaydedildi:", out)
print("Yol algoritmalari degistirilmedi.")
print("A/B ve ROI koordinatlari degistirilmedi.")
print("105 bagimsiz test goruntusune dokunulmadi.")
