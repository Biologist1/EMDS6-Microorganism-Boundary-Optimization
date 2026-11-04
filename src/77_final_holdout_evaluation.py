from pathlib import Path
import hashlib
import json
import os
import sys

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

protocol = json.loads(
    (root / "pre_holdout_protocol_278.json")
    .read_text(encoding="utf-8")
)

assert protocol["status"] == (
    "frozen_before_independent_holdout"
)

for filename, expected in protocol[
    "source_sha256"
].items():
    actual = hashlib.sha256(
        Path(filename).read_bytes()
    ).hexdigest()
    assert actual == expected, (
        f"Kilitli dosya degismis: {filename}"
    )

config = pd.read_csv(
    root / "gt_guided_holdout_105_v1.csv",
    dtype={"class": str}
)

manifest = pd.read_csv(
    root / "emds6_evaluation_manifest_v2.csv",
    dtype={"class": str}
)

keys = ["class", "image"]

expected_ids = set(map(
    tuple,
    manifest.loc[
        manifest["evaluation_split"]
        == "independent_holdout",
        keys
    ].to_numpy()
))

assert len(config) == 105
assert not config.duplicated(keys).any()
assert (config["status"] == "ok").all()
assert set(map(
    tuple, config[keys].to_numpy()
)) == expected_ids

assert (
    config["protocol"] ==
    protocol["endpoint_protocol"]
).all()

eligible = (
    config["dp_feasible"].astype(str)
    .str.lower().eq("true")
)

assert int(eligible.sum()) == 96

output = root / "final_holdout_results_105.csv"

columns = [
    "class", "image", "algorithm",
    "dp_feasible", "status",
    "path_pixels", "total_cost",
    "mean_error_px", "within_2px_pct"
]

if output.exists():
    previous = pd.read_csv(
        output, dtype={"class": str}
    )
    assert not previous.duplicated(
        keys + ["algorithm"]
    ).any()
    assert set(map(
        tuple, previous[keys].to_numpy()
    )).issubset(expected_ids)
    rows = previous.to_dict("records")
else:
    rows = []

completed = set()

if rows:
    saved = pd.DataFrame(rows)

    for identity, group in saved.groupby(keys):
        assert set(group["algorithm"]) == {
            "DP", "Dijkstra", "Hybrid"
        }, "Eksik algoritma kaydi bulundu!"

        assert set(group["status"]).issubset({
            "success", "geometric_ineligible"
        }), "Onceki dosyada hata kaydi bulundu!"

        completed.add(identity)

def save():
    temp = output.with_suffix(".tmp")
    pd.DataFrame(
        rows, columns=columns
    ).to_csv(temp, index=False)
    os.replace(temp, output)

print("\n=== ADIM 280: BAGIMSIZ SON TEST ===")
print("Toplam goruntu:", len(config))
print("DP-Hibrit uygun:", int(eligible.sum()))
print("Geometrik uygunsuz:", int((~eligible).sum()))
print("Onceki tamamlanan:", len(completed))
print(flush=True)

for _, r in config.iterrows():
    cls = r["class"].zfill(2)
    name = r["image"]
    identity = (cls, name)

    if identity in completed:
        continue

    image = cv2.imread(str(
        base / "EMDS5-Original" / cls / name
    ))

    mask = cv2.imread(str(
        base / "EMDS5-Ground Truth"
        / cls / (Path(name).stem + "-GTM.png")
    ), cv2.IMREAD_GRAYSCALE)

    assert image is not None
    assert mask is not None
    assert image.shape[:2] == mask.shape

    cost = build_cost_map(image)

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

    feasible = str(
        r["dp_feasible"]
    ).lower() in ("true", "1")

    assert (
        feasible ==
        (B[0] > A[0]
         and abs(B[1]-A[1]) <= B[0]-A[0])
    )

    args = (cost, A, B, ymin, ymax)

    methods = [
        ("DP", lambda: solve_dp(*args)),
        ("Dijkstra", lambda: solve_dijkstra(*args)),
        ("Hybrid", lambda: solve_hybrid(
            *args, radius=8
        ))
    ]

    current = []

    for algorithm, fn in methods:
        record = {
            "class": cls,
            "image": name,
            "algorithm": algorithm,
            "dp_feasible": feasible
        }

        if not feasible and algorithm != "Dijkstra":
            record["status"] = "geometric_ineligible"
            current.append(record)
            continue

        outcome = fn()

        path = np.asarray(
            outcome[0], dtype=int
        )
        total_cost = float(outcome[1])

        assert len(path) >= 2
        assert tuple(path[0]) == A
        assert tuple(path[-1]) == B

        x = path[:, 0]
        y = path[:, 1]

        assert np.all(
            (x >= 0) & (x < image.shape[1])
        )
        assert np.all(
            (y >= ymin) & (y <= ymax)
        )

        steps = np.diff(path, axis=0)

        assert np.all(
            np.max(np.abs(steps), axis=1) == 1
        )

        d = distance[y, x]

        record.update({
            "status": "success",
            "path_pixels": len(path),
            "total_cost": total_cost,
            "mean_error_px": float(d.mean()),
            "within_2px_pct": float(
                100*np.mean(d <= 2)
            )
        })

        current.append(record)

    rows.extend(current)
    completed.add(identity)
    save()

    if len(completed) % 5 == 0:
        print(
            f"Tamamlanan: {len(completed)}/105",
            flush=True
        )

result = pd.read_csv(
    output, dtype={"class": str}
)

assert len(result) == 315
assert not result.duplicated(
    keys + ["algorithm"]
).any()

print("\n=== BAGIMSIZ TEST SONUCLARI ===")

print("\nDURUM DAGILIMI")
print(
    pd.crosstab(
        result["algorithm"],
        result["status"]
    ).to_string()
)

success = result[
    result["status"] == "success"
]

print("\nBASARILI COZUMLERIN MEDYANLARI")
print(
    success.groupby("algorithm")[[
        "total_cost",
        "mean_error_px",
        "within_2px_pct"
    ]].median().round(3).to_string()
)

print("\nBASARILI YOL COZUMU:", len(success))
print("Kaydedildi:", output)
print("Algoritma ve parametreler degistirilmedi.")
print("Bu analiz GT destekli sinir optimizasyonudur.")
