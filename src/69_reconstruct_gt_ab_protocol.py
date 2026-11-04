from pathlib import Path
import cv2
import numpy as np
import pandas as pd

root = Path("data/extracted/EMDS-6")
outdir = Path("outputs/results")

df = pd.read_csv(
    outdir / "gt_guided_ab_audited_21.csv",
    dtype={"class": str}
)

rows = []

for _, r in df.iterrows():
    cls = r["class"].zfill(2)
    name = r["image"]

    mask_path = (
        root / "EMDS5-Ground Truth"
        / cls / (Path(name).stem + "-GTM.png")
    )

    mask = cv2.imread(
        str(mask_path), cv2.IMREAD_GRAYSCALE
    )
    assert mask is not None, mask_path

    fg = (mask > 127).astype(np.uint8)

    n, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            fg, connectivity=8
        )
    )

    assert n > 1, f"Sinif {cls}: bilesen yok"

    largest = 1 + np.argmax(
        stats[1:, cv2.CC_STAT_AREA]
    )

    ys, xs = np.where(labels == largest)

    xmin, xmax = int(xs.min()), int(xs.max())

    ax = int(round(xmin + 0.25*(xmax-xmin)))
    bx = int(round(xmin + 0.75*(xmax-xmin)))

    profile = {}

    for x in range(ax, bx+1):
        col = ys[xs == x]
        if len(col):
            profile[x] = int(col.min())

    if ax not in profile or bx not in profile:
        rows.append({
            "class": cls,
            "status": "missing_endpoint_column"
        })
        continue

    ay = profile[ax]
    by = profile[bx]

    margin = max(
        8, round(mask.shape[0]*0.05)
    )

    ymin = max(
        0, min(profile.values())-margin
    )
    ymax = min(
        mask.shape[0]-1,
        max(profile.values())+margin
    )

    predicted = [ax, ay, bx, by, ymin, ymax]
    recorded = [
        int(r[k]) for k in
        ["ax", "ay", "bx", "by", "ymin", "ymax"]
    ]

    delta = np.array(predicted)-np.array(recorded)

    rows.append({
        "class": cls,
        "status": "exact" if np.all(delta == 0)
                  else "different",
        "ax_diff": int(delta[0]),
        "ay_diff": int(delta[1]),
        "bx_diff": int(delta[2]),
        "by_diff": int(delta[3]),
        "ymin_diff": int(delta[4]),
        "ymax_diff": int(delta[5]),
        "recorded_feasible": str(r["dp_feasible"]),
        "reconstructed_feasible": (
            bx > ax and abs(by-ay) <= bx-ax
        )
    })

result = pd.DataFrame(rows)

print("\n=== GT DESTEKLI PROTOKOL YENIDEN URETIMI ===")

print(result.to_string(index=False))

print("\n=== OZET ===")
print(
    "Tam eslesen:",
    int((result["status"] == "exact").sum()),
    "/", len(df)
)

print(
    "Farkli:",
    int((result["status"] == "different").sum())
)

print(
    "Eksik sutun:",
    int((
        result["status"] == "missing_endpoint_column"
    ).sum())
)

out = (
    outdir / "gt_ab_reconstruction_audit_21.csv"
)
result.to_csv(out, index=False)

print("\nKaydedildi:", out)
print("Bu bir aday protokoldur; henuz onaylanmadi.")
print("Mevcut koordinatlar degistirilmedi.")
print("683 havuz ve 105 test goruntusu acilmadi.")
