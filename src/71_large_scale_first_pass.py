from pathlib import Path
import sys
import time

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
outdir = Path("outputs/results")

configs = pd.read_csv(
    outdir / "gt_guided_pool_683_v1.csv",
    dtype={"class": str}
)

manifest = pd.read_csv(
    outdir / "emds6_evaluation_manifest_v2.csv",
    dtype={"class": str}
)

pool_ids = set(map(
    tuple,
    manifest.loc[
        manifest["evaluation_split"] == "future_candidate_pool",
        ["class", "image"]
    ].to_numpy()
))

config_ids = set(map(
    tuple, configs[["class", "image"]].to_numpy()
))

assert len(configs) == 683
assert config_ids == pool_ids
assert (configs["status"] == "ok").all()

output = outdir / "large_scale_first_pass_683.csv"

rows = []
completed = set()

if output.exists():
    previous = pd.read_csv(
        output, dtype={"class": str}
    )
    rows = previous.to_dict("records")

    for (cls, image), group in previous.groupby(
        ["class", "image"]
    ):
        if set(group["algorithm"]) == {
            "DP", "Dijkstra", "Hybrid"
        }:
            completed.add((cls, image))

    print("Onceki kayittan devam:", len(completed))

def save():
    pd.DataFrame(rows).to_csv(output, index=False)

for i, r in configs.iterrows():
    cls = r["class"].zfill(2)
    name = r["image"]
    key = (cls, name)

    if key in completed:
        continue

    img = cv2.imread(str(
        base / "EMDS5-Original" / cls / name
    ))

    mask = cv2.imread(str(
        base / "EMDS5-Ground Truth"
        / cls / (Path(name).stem + "-GTM.png")
    ), cv2.IMREAD_GRAYSCALE)

    assert img is not None and mask is not None
    assert img.shape[:2] == mask.shape

    cost = build_cost_map(img)

    fg = (mask > 127).astype(np.uint8)

    boundary = (fg == 1) & (
        cv2.erode(
            fg, np.ones((3, 3), np.uint8)
        ) == 0
    )

    assert boundary.any()

    distance = cv2.distanceTransform(
        (~boundary).astype(np.uint8),
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE
    )

    A = (int(r["ax"]), int(r["ay"]))
    B = (int(r["bx"]), int(r["by"]))

    ymin = int(r["ymin"])
    ymax = int(r["ymax"])

    assert 0 <= ymin <= A[1] <= ymax < img.shape[0]
    assert 0 <= ymin <= B[1] <= ymax < img.shape[0]

    feasible = str(
        r["dp_feasible"]
    ).lower() in ("true", "1")

    args = (cost, A, B, ymin, ymax)

    methods = [
        ("DP", lambda: solve_dp(*args)),
        ("Dijkstra", lambda: solve_dijkstra(*args)),
        ("Hybrid", lambda: solve_hybrid(
            *args, radius=8
        ))
    ]

    sample_rows = []

    for algorithm, solve in methods:
        record = {
            "class": cls,
            "image": name,
            "algorithm": algorithm,
            "dp_feasible": feasible,
            "status": "success"
        }

        if not feasible and algorithm != "Dijkstra":
            record["status"] = "geometric_ineligible"
            sample_rows.append(record)
            continue

        try:
            start = time.perf_counter()
            outcome = solve()
            elapsed = (
                time.perf_counter() - start
            ) * 1000

            path = np.asarray(
                outcome[0], dtype=int
            )

            total_cost = float(outcome[1])

            assert len(path) >= 2
            assert tuple(path[0]) == A
            assert tuple(path[-1]) == B

            x, y = path[:, 0], path[:, 1]

            assert np.all(
                (x >= 0) & (x < img.shape[1])
            )
            assert np.all(
                (y >= ymin) & (y <= ymax)
            )

            steps = np.diff(path, axis=0)
            assert np.all(
                np.max(np.abs(steps), axis=1) == 1
            )

            dist = distance[y, x]

            record.update({
                "path_pixels": len(path),
                "total_cost": total_cost,
                "mean_error_px": float(dist.mean()),
                "within_2px_pct": float(
                    100 * np.mean(dist <= 2)
                ),
                "single_run_ms": elapsed
            })

        except Exception as exc:
            record["status"] = "error"
            record["error_message"] = (
                f"{type(exc).__name__}: {exc}"
            )[:300]

        sample_rows.append(record)

    rows.extend(sample_rows)

    if (i+1) % 25 == 0:
        save()
        print(
            f"Islenen: {i+1}/683",
            flush=True
        )

save()

result = pd.read_csv(
    output, dtype={"class": str}
)

print("\n=== ADIM 268: ILK GECIS SONUCLARI ===")

print("\nDURUM DAGILIMI")
print(pd.crosstab(
    result["algorithm"],
    result["status"]
).to_string())

success = result[
    result["status"] == "success"
]

print("\nALGORITMA MEDYANLARI")
print(
    success.groupby("algorithm")[[
        "total_cost",
        "mean_error_px",
        "within_2px_pct",
        "single_run_ms"
    ]].median().round(2).to_string()
)

print("\nUC ALGORITMANIN DA BASARILI OLDUGU GORUNTULER")

paired = result.pivot_table(
    index=["class", "image"],
    columns="algorithm",
    values="status",
    aggfunc="first"
)

paired_count = int(
    (paired == "success").all(axis=1).sum()
)

print("Tam uc yonlu karsilastirma:", paired_count)

print("\nKaydedildi:", output)
print("Tek calistirma sureleri resmi benchmark degildir.")
print("105 bagimsiz test goruntusune dokunulmadi.")
