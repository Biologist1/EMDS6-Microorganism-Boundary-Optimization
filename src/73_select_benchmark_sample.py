from pathlib import Path
import numpy as np
import pandas as pd

root = Path("outputs/results")

paired = pd.read_csv(
    root / "paired_large_scale_602.csv",
    dtype={"class": str}
)

config = pd.read_csv(
    root / "gt_guided_pool_683_v1.csv",
    dtype={"class": str}
)

manifest = pd.read_csv(
    root / "emds6_evaluation_manifest_v2.csv",
    dtype={"class": str}
)

keys = ["class", "image"]

df = paired[keys].merge(
    config,
    on=keys,
    validate="one_to_one"
)

assert len(df) == 602

df["roi_pixels"] = (
    (df["bx"] - df["ax"] + 1)
    * (df["ymax"] - df["ymin"] + 1)
)

rng = np.random.default_rng(20261104)

rows = []

for cls, group in df.groupby("class"):
    group = group.sort_values(
        ["roi_pixels", "image"]
    ).reset_index(drop=True)

    assert len(group) >= 3

    group["roi_stratum"] = (
        3 * np.arange(len(group)) // len(group)
    )

    for stratum in [0, 1, 2]:
        part = group[
            group["roi_stratum"] == stratum
        ]

        chosen = part.iloc[
            int(rng.integers(len(part)))
        ].copy()

        chosen["roi_group"] = [
            "small", "medium", "large"
        ][stratum]

        rows.append(chosen)

sample = pd.DataFrame(rows)

assert len(sample) == 63
assert not sample.duplicated(keys).any()

check = sample.merge(
    manifest[keys + ["evaluation_split"]],
    on=keys,
    validate="one_to_one"
)

assert (
    check["evaluation_split"]
    == "future_candidate_pool"
).all()

out = root / "benchmark_sample_63_v1.csv"
sample.to_csv(out, index=False)

print("\n=== ADIM 273: BENCHMARK ORNEKLEMI ===")

print("Toplam goruntu:", len(sample))
print("Sinif sayisi:", sample["class"].nunique())

print("\nROI GRUPLARI")
print(sample["roi_group"].value_counts())

print("\nROI BUYUKLUKLERI")
print(
    sample.groupby("roi_group")["roi_pixels"]
    .agg(["min", "median", "max"])
    .round(0).to_string()
)

print("\nILK 9 SECILEN GORUNTU")
print(
    sample[[
        "class", "image",
        "roi_group", "roi_pixels"
    ]].head(9).to_string(index=False)
)

print("\nKaydedildi:", out)
print("Rastgele tohum: 20261104")
print("Algoritmalar calistirilmadi.")
print("105 bagimsiz test goruntusune dokunulmadi.")
