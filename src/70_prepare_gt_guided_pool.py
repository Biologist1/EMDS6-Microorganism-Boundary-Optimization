from pathlib import Path
import cv2
import numpy as np
import pandas as pd

root = Path("data/extracted/EMDS-6")
outdir = Path("outputs/results")

manifest = pd.read_csv(
    outdir / "emds6_evaluation_manifest_v2.csv",
    dtype=str
)

pool = manifest.loc[
    manifest["evaluation_split"]
    == "future_candidate_pool"
].copy()

assert len(pool) == 683
assert pool["image"].is_unique

rows = []

for _, r in pool.iterrows():
    cls = r["class"].zfill(2)
    name = r["image"]

    path = (
        root / "EMDS5-Ground Truth"
        / cls / (Path(name).stem + "-GTM.png")
    )

    record = {
        "class": cls,
        "image": name,
        "status": "ok",
        "protocol": "symmetric_floor_width_v1"
    }

    mask = cv2.imread(
        str(path), cv2.IMREAD_GRAYSCALE
    )

    if mask is None:
        record["status"] = "unreadable_mask"
        rows.append(record)
        continue

    height, width = mask.shape
    fg = (mask > 127).astype(np.uint8)

    n, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            fg, connectivity=8
        )
    )

    record["annotated_components"] = n - 1

    if n <= 1:
        record["status"] = "no_foreground"
        rows.append(record)
        continue

    largest = 1 + int(np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    ))

    ys, xs = np.where(labels == largest)

    xmin = int(xs.min())
    xmax = int(xs.max())

    # Sabit protokol: kapsayici genisligin %25'i
    quarter = int((xmax - xmin + 1) * 0.25)

    ax = xmin + quarter
    bx = xmax - quarter

    top = np.full(width, height, dtype=int)
    np.minimum.at(top, xs, ys)

    section = top[ax:bx+1]

    if (
        ax >= bx
        or section.size == 0
        or np.any(section >= height)
    ):
        record["status"] = "invalid_top_profile"
        rows.append(record)
        continue

    ay = int(top[ax])
    by = int(top[bx])

    margin = max(
        8, round(height * 0.05)
    )

    ymin = max(
        0, int(section.min()) - margin
    )

    ymax = min(
        height - 1,
        int(section.max()) + margin
    )

    dx = bx - ax
    dy = abs(by - ay)

    record.update({
        "ax": ax,
        "ay": ay,
        "bx": bx,
        "by": by,
        "ymin": ymin,
        "ymax": ymax,
        "dx": dx,
        "dy": dy,
        "dp_feasible": dx > 0 and dy <= dx
    })

    rows.append(record)

result = pd.DataFrame(rows)

assert len(result) == 683
assert not result.duplicated(
    ["class", "image"]
).any()

out = outdir / "gt_guided_pool_683_v1.csv"
result.to_csv(out, index=False)

print("\n=== ADIM 267: 683 GORUNTU HAZIRLIK ===")

print("\nKAYIT SAYISI:", len(result))

print("\nDURUM DAGILIMI")
print(
    result["status"].value_counts().to_string()
)

valid = result[
    result["status"] == "ok"
]

print("\nBASARILI KOORDINAT URETIMI:", len(valid))

feasible = (
    valid["dp_feasible"].astype(bool)
)

print("DP GEOMETRIK OLARAK UYGUN:", int(feasible.sum()))
print("DP GEOMETRIK OLARAK UYGUN DEGIL:",
      int((~feasible).sum()))

print("\nSINIF BAZINDA UYGUNLUK")
print(
    valid.groupby("class")["dp_feasible"]
    .agg(["count", "sum"])
    .to_string()
)

print("\nKAYDEDILDI:", out)
print("Protokol: symmetric_floor_width_v1")
print("Algoritmalar calistirilmadi.")
print("105 bagimsiz test goruntusune dokunulmadi.")
