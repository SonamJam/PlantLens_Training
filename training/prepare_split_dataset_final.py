# training/prepare_new_dataset.py
import os, random, shutil, json
from pathlib import Path
from PIL import Image

SOURCE_DIR = Path("../data/plantlens_dataset")   # one subfolder per class
OUT_DIR    = Path("../data/plantlens_dataset_prepared")

SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
MIN_PER_CLASS = 5
ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def norm_class(s: str) -> str:
    return s.strip().lower().replace(" ", "_")

def is_image_ok(p: Path) -> bool:
    try:
        with Image.open(p) as im: im.verify()
        with Image.open(p) as im: im.convert("RGB")
        return True
    except Exception:
        return False

def main():
    random.seed(SEED)
    if not SOURCE_DIR.exists():
        raise SystemExit(f"[ERROR] SOURCE_DIR not found: {SOURCE_DIR.resolve()}")

    # gather images per class (immediate subdirs only)
    per_class = {}
    for cls_dir in sorted([d for d in SOURCE_DIR.iterdir() if d.is_dir()]):
        label = norm_class(cls_dir.name)
        imgs = []
        for p in cls_dir.iterdir():
            if p.is_file() and p.suffix.lower() in ALLOWED_EXT and is_image_ok(p):
                imgs.append(p)
        if len(imgs) >= MIN_PER_CLASS:
            per_class[label] = sorted(imgs)
        else:
            print(f"[WARN] skipping '{label}' (only {len(imgs)} images < {MIN_PER_CLASS})")

    print(f"Found {len(per_class)} classes.")

    # reset outdir
    if OUT_DIR.exists(): shutil.rmtree(OUT_DIR)
    for k in SPLITS: (OUT_DIR / k).mkdir(parents=True, exist_ok=True)

    stats = []
    for label, files in per_class.items():
        random.shuffle(files)
        n = len(files)
        n_tr = int(n * SPLITS["train"])
        n_vl = int(n * SPLITS["val"])
        splits = {
            "train": files[:n_tr],
            "val":   files[n_tr:n_tr+n_vl],
            "test":  files[n_tr+n_vl:],
        }
        for split, paths in splits.items():
            dst = OUT_DIR / split / label
            dst.mkdir(parents=True, exist_ok=True)
            for p in paths:
                shutil.copy2(p, dst / p.name)

        stats.append({
            "label": label,
            "train": len(splits["train"]),
            "val":   len(splits["val"]),
            "test":  len(splits["test"]),
            "total": n,
        })

    # save alphabetic class order reference
    classes_alpha = sorted(per_class.keys())
    (OUT_DIR / "meta").mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "meta" / "class_index.json", "w") as f:
        json.dump({"classes": classes_alpha}, f, indent=2)
    with open(OUT_DIR / "meta" / "split_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("Prepared dataset at:", OUT_DIR.resolve())

if __name__ == "__main__":
    main()