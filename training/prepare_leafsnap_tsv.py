import os, csv, random, shutil, json
from pathlib import Path
from collections import defaultdict

RAW_DIR = Path("../data/leafsnap_raw")
TSV_FILE = RAW_DIR / "leafsnap-dataset-images.txt"  # tab-separated file
OUT_DIR = Path("../data/leafsnap_prepared")

# Choose which column to use for images: "segmented_path" (recommended first) or "image_path"
USE_COLUMN = "segmented_path"

SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42

def norm_class(s: str) -> str:
    return s.strip().lower().replace(" ", "_")

def main():
    random.seed(SEED)
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    for k in SPLITS:
        (OUT_DIR / k).mkdir(parents=True, exist_ok=True)

    per_class = defaultdict(list)

    with open(TSV_FILE, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rel_path = row[USE_COLUMN].strip()
            species  = row["species"].strip()
            if not rel_path or not species:
                continue
            img_path = RAW_DIR / rel_path
            if img_path.exists():
                per_class[norm_class(species)].append(img_path)

    print(f"Found {len(per_class)} species with images.")
    for label, files in per_class.items():
        random.shuffle(files)
        n = len(files)
        if n < 5:
            print(f"[WARN] {label} has few images ({n}).")
        n_tr = int(n*SPLITS["train"]); n_vl = int(n*SPLITS["val"])
        splits = {
            "train": files[:n_tr],
            "val":   files[n_tr:n_tr+n_vl],
            "test":  files[n_tr+n_vl:]
        }
        for split, paths in splits.items():
            dst = OUT_DIR / split / label
            dst.mkdir(parents=True, exist_ok=True)
            for p in paths:
                shutil.copy2(p, dst / p.name)

    classes = sorted(per_class.keys())
    with open(OUT_DIR / "class_index.json", "w") as f:
        json.dump(classes, f, indent=2)
    print("Prepared dataset at:", OUT_DIR.resolve())

if __name__ == "__main__":
    main()