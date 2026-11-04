from pathlib import Path
import hashlib
import pandas as pd

root = Path("outputs/results")

old_path = root / "emds6_evaluation_manifest.csv"
new_path = root / "emds6_evaluation_manifest_v2.csv"

old = pd.read_csv(old_path, dtype=str)
new = pd.read_csv(new_path, dtype=str)

for df in (old, new):
    df["class"] = df["class"].str.zfill(2)
    df["image"] = df["image"].str.strip()

keys = ["class", "image"]

assert len(old) == len(new) == 840
assert not old.duplicated(keys).any()
assert not new.duplicated(keys).any()

old_ids = set(map(tuple, old[keys].to_numpy()))
new_ids = set(map(tuple, new[keys].to_numpy()))

assert old_ids == new_ids, (
    "Manifestlerde goruntu kimlikleri farkli!"
)

merged = new.merge(
    old[keys + ["research_group"]],
    on=keys,
    suffixes=("_new", "_old"),
    validate="one_to_one"
)

assert (
    merged["research_group_new"]
    == merged["research_group_old"]
).all(), "Arastirma gruplari degismis!"

expected = {
    "pilot": {"pilot"},
    "development": {"development"},
    "audited": {"audited"},
    "not_yet_examined": {
        "future_candidate_pool",
        "independent_holdout"
    }
}

valid = new.apply(
    lambda r: r["evaluation_split"]
    in expected.get(r["research_group"], set()),
    axis=1
)

assert valid.all(), (
    "Arastirma ve degerlendirme gruplari tutarsiz!"
)

counts = new["evaluation_split"].value_counts()

required = {
    "pilot": 10,
    "development": 21,
    "audited": 21,
    "future_candidate_pool": 683,
    "independent_holdout": 105
}

assert counts.to_dict() == required, (
    "Beklenen bolumleme sayilari tutmuyor!"
)

print("\n=== GRUP TUTARLILIGI ===")

print(pd.crosstab(
    new["research_group"],
    new["evaluation_split"]
).to_string())

print("\n=== BAGIMSIZ TEST SINIF DAGILIMI ===")

holdout = new[
    new["evaluation_split"] == "independent_holdout"
]

print(
    holdout.groupby("class")
    .size().to_string()
)

print("\n=== ONCEKI DENETIM GORUNTULERI ===")

audited_path = (
    root / "gt_guided_ab_audited_21.csv"
)

audited = pd.read_csv(
    audited_path, dtype=str
)

audited["class"] = audited["class"].str.zfill(2)

audited_ids = set(map(
    tuple, audited[keys].to_numpy()
))

manifest_audited_ids = set(map(
    tuple,
    new.loc[
        new["evaluation_split"] == "audited",
        keys
    ].to_numpy()
))

assert audited_ids == manifest_audited_ids, (
    "Denetim dosyasi ve manifest uyusmuyor!"
)

holdout_ids = set(map(
    tuple, holdout[keys].to_numpy()
))

assert not (audited_ids & holdout_ids)

print("Denetlenen goruntu:", len(audited_ids))
print("Manifest eslesmesi: TAM")
print("Bagimsiz testle cakisma: 0")

sha = hashlib.sha256(
    new_path.read_bytes()
).hexdigest()

report = [
    "EMDS-6 BOLUMLEME DOGRULAMA",
    "840 goruntu kimligi eslesti.",
    "Eski ve yeni arastirma gruplari tutarli.",
    "Bes degerlendirme grubunun sayilari dogru.",
    "21 denetim goruntusu manifestle eslesti.",
    "Denetim ve bagimsiz test cakismasi: 0",
    f"Manifest SHA256: {sha}"
]

out = root / "split_validation_261.txt"
out.write_text("\n".join(report), encoding="utf-8")

print("\n=== SONUC ===")
print("\n".join(report))
print("Kaydedildi:", out)
print("Goruntu icerikleri acilmadi.")
print("Algoritmalar degistirilmedi.")
