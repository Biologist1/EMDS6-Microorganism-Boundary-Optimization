from pathlib import Path
import sys
import os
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

base = Path("data/extracted/EMDS-6")
root = Path("outputs/results")

sample = pd.read_csv(
    root / "benchmark_sample_63_v1.csv",
    dtype={"class": str}
)

manifest = pd.read_csv(
    root / "emds6_evaluation_manifest_v2.csv",
    dtype={"class": str}
)

keys = ["class", "image"]

assert len(sample) == 63
assert sample["class"].nunique() == 21
assert not sample.duplicated(keys).any()
assert sample["dp_feasible"].astype(
    str
).str.lower().eq("true").all()

check = sample[keys].merge(
    manifest[keys + ["evaluation_split"]],
    on=keys,
    validate="one_to_one"
)

assert check[
    "evaluation_split"
].eq("future_candidate_pool").all()

REPEATS_TIME = 20
REPEATS_MEMORY = 5

out = root / "controlled_benchmark_63x3.csv"

columns = [
    "class", "image", "roi_group", "roi_pixels",
    "algorithm", "time_repeats", "median_ms",
    "mean_ms", "p95_ms", "memory_repeats",
    "median_extra_peak_kib",
    "mean_extra_peak_kib"
]

if out.exists():
    rows = pd.read_csv(
        out, dtype={"class": str}
    ).to_dict("records")
else:
    rows = []

completed = {
    (str(r["class"]).zfill(2),
     r["image"], r["algorithm"])
    for r in rows
}

sample_ids = set(map(
    tuple, sample[keys].to_numpy()
))

assert all(
    (cls, name) in sample_ids
    for cls, name, _ in completed
)

def save():
    temp = out.with_suffix(".tmp")
    pd.DataFrame(
        rows, columns=columns
    ).to_csv(temp, index=False)
    os.replace(temp, out)

sample = sample.sort_values(
    ["roi_pixels", "class", "image"]
)

print("\n=== ADIM 274: KONTROLLU BENCHMARK ===")
print("Toplam goruntu: 63")
print("Algoritma kaydi hedefi: 189")
print("Sure tekrari: 20")
print("Bellek tekrari: 5")
print("Onceki tamamlanan kayit:", len(completed))
print(flush=True)

for _, r in sample.iterrows():
    cls = r["class"].zfill(2)
    name = r["image"]

    missing = [
        a for a in ["DP", "Dijkstra", "Hybrid"]
        if (cls, name, a) not in completed
    ]

    if not missing:
        continue

    image = cv2.imread(str(
        base / "EMDS5-Original" / cls / name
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

    for algorithm in missing:
        print(
            f"Basliyor: sinif {cls} | "
            f"{r['roi_group']} | "
            f"ROI {int(r['roi_pixels'])} | "
            f"{algorithm}",
            flush=True
        )

        fn = methods[algorithm]

        warmup = fn()
        del warmup
        gc.collect()

        times = []

        for _ in range(REPEATS_TIME):
            start = time.perf_counter()
            result = fn()
            elapsed = (
                time.perf_counter() - start
            ) * 1000

            times.append(elapsed)
            del result

        peaks = []

        for _ in range(REPEATS_MEMORY):
            gc.collect()

            tracemalloc.start()

            try:
                baseline, _ = (
                    tracemalloc.get_traced_memory()
                )

                result = fn()

                _, peak = (
                    tracemalloc.get_traced_memory()
                )

                peaks.append(
                    max(0, peak-baseline) / 1024
                )

                del result
            finally:
                tracemalloc.stop()

        rows.append({
            "class": cls,
            "image": name,
            "roi_group": r["roi_group"],
            "roi_pixels": int(r["roi_pixels"]),
            "algorithm": algorithm,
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

        completed.add((cls, name, algorithm))
        save()

        print(
            f"Tamamlandi: {algorithm} | "
            f"{np.median(times):.2f} ms | "
            f"{np.median(peaks):.2f} KiB | "
            f"{len(completed)}/189",
            flush=True
        )

result = pd.read_csv(
    out, dtype={"class": str}
)

assert len(result) == 189
assert not result.duplicated(
    keys + ["algorithm"]
).any()

print("\n=== BENCHMARK SONUCLARI ===")

print("\nALGORITMA MEDYANLARI")
print(
    result.groupby("algorithm")[
        ["median_ms", "median_extra_peak_kib"]
    ].median().round(2).to_string()
)

print("\nROI GRUBUNA GORE MEDYAN SURE")
print(
    result.pivot_table(
        index="roi_group",
        columns="algorithm",
        values="median_ms",
        aggfunc="median"
    ).round(2).to_string()
)

print("\nROI GRUBUNA GORE MEDYAN BELLEK")
print(
    result.pivot_table(
        index="roi_group",
        columns="algorithm",
        values="median_extra_peak_kib",
        aggfunc="median"
    ).round(2).to_string()
)

print("\nKaydedildi:", out)
print("Olcum: CPU tabanli yol cozumu.")
print("Bellek: Python izlemeli ek tepe tahsis.")
print("Goruntu okuma ve Sobel hazirlama haric.")
print("Algoritmalar degistirilmedi.")
print("105 bagimsiz test goruntusune dokunulmadi.")
