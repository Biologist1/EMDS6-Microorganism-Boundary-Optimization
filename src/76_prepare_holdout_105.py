from pathlib import Path
import hashlib
import json

import cv2
import numpy as np
import pandas as pd

root = Path("outputs/results")
base = Path("data/extracted/EMDS-6")

protocol = json.loads(
    (root / "pre_holdout_protocol_278.json")
    .read_text(encoding="utf-8")
)

assert protocol["status"] == (
    "frozen_before_independent_holdout"
)

# Kilitlenen kaynak dosyalar degismis mi?
for name, expected in protocol["source_sha256"].items():
    actual = hashlib.sha256(
        Path(name).read_bytes()
    ).hexdigest()

    assert actual == expected, (
        f"Kilitli dosya degismis: {name}"
    )

manifest = pd.read_csv(
    root / "emds6_evaluation_manifest_v2.csv",
    dtype={"class": str}
)

def prepare(source):
    rows = []

    for _, r in source.iterrows():
        cls = r["class"].zfill(2)
        name = r["image"]

        path = (
            base / "EMDS5-Ground Truth"
            / cls
            / (Path(name).stem + "-GTM.png")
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

        quarter = int(
            (xmax - xmin + 1) * 0.25
        )

        ax = xmin + quarter
        bx = xmax - quarter

        top = np.full(
            width, height, dtype=int
        )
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

    return pd.DataFrame(rows)

keys = ["class", "image"]

# ONCE ESKI 683 GORUNTUYU DOGRULA
pool = manifest[
    manifest["evaluation_split"]
    == "future_candidate_pool"
]

recreated = prepare(pool)

recorded = pd.read_csv(
    root / "gt_guided_pool_683_v1.csv",
    dtype={"class": str}
)

def ordered(df):
    return (
        df.sort_values(keys)
        .reset_index(drop=True)
        .reindex(sorted(df.columns), axis=1)
    )

pd.testing.assert_frame_equal(
    ordered(recreated),
    ordered(recorded),
    check_dtype=False
)

print("\n=== ADIM 279 ===")
print("683 eski konfigurasyon: TAM ESLESME")
print("Kilitli kaynak dosyalar: DOGRULANDI")

# SADECE DOGRULAMADAN SONRA HOLDOUT
holdout = manifest[
    manifest["evaluation_split"]
    == "independent_holdout"
]

assert len(holdout) == 105

result = prepare(holdout)

assert len(result) == 105
assert not result.duplicated(keys).any()

assert set(map(tuple, result[keys].to_numpy())).isdisjoint(
    set(map(tuple, pool[keys].to_numpy()))
)

out = root / "gt_guided_holdout_105_v1.csv"

if out.exists():
    previous = pd.read_csv(
        out, dtype={"class": str}
    )
    pd.testing.assert_frame_equal(
        ordered(previous),
        ordered(result),
        check_dtype=False
    )
    print("Mevcut test dosyasi dogrulandi.")
else:
    result.to_csv(out, index=False)

print("\nBAGIMSIZ TEST HAZIRLIGI")
print("Toplam goruntu:", len(result))

print("\nDURUM DAGILIMI")
print(result["status"].value_counts())

valid = result[result["status"] == "ok"]

feasible = valid["dp_feasible"].astype(
    str
).str.lower().eq("true")

print("\nKoordinat uretildi:", len(valid))
print("DP geometrik olarak uygun:", int(feasible.sum()))
print("DP geometrik olarak uygun degil:",
      int((~feasible).sum()))

print("\nKaydedildi:", out)
print("Algoritmalar calistirilmadi.")
print("Protokol degistirilmedi.")
print("Referans maskeler yalnizca A/B-ROI icin okundu.")
