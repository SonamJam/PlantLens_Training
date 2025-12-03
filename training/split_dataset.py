#!/usr/bin/env python3
"""
Automatic Dataset Splitter
Takes a folder of images organized by class and splits into train/val/test

Input structure:
  raw_data/
    ├── class1/
    │   ├── img1.jpg
    │   └── img2.jpg
    └── class2/
        └── img3.jpg

Output structure:
  prepared_data/
    ├── train/
    │   ├── class1/
    │   └── class2/
    ├── val/
    │   ├── class1/
    │   └── class2/
    └── test/
        ├── class1/
        └── class2/
"""

import os
import shutil
import random
from pathlib import Path
from collections import defaultdict

# ============================================================================
# CONFIGURATION
# ============================================================================

# Input: Your raw data folder (all classes in one place)
SOURCE_DIR = "../data/mendeley_dataset"

# Output: Split dataset
OUTPUT_DIR = "../data/mendeley_prepared"

# Split ratios (must sum to 1.0)
TRAIN_RATIO = 0.70  # 70% for training
VAL_RATIO = 0.15    # 15% for validation
TEST_RATIO = 0.15   # 15% for testing

# Minimum images per class (classes with fewer will be skipped)
MIN_IMAGES_PER_CLASS = 10

# Random seed for reproducibility
SEED = 42

# Supported image formats
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff'}

# ============================================================================
# MAIN SCRIPT
# ============================================================================

def get_image_files(directory):
    """Get all image files in directory"""
    path = Path(directory)
    files = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(path.glob(f"*{ext}"))
        files.extend(path.glob(f"*{ext.upper()}"))
    return files


def split_dataset():
    """Split dataset into train/val/test"""
    
    random.seed(SEED)
    
    source = Path(SOURCE_DIR)
    output = Path(OUTPUT_DIR)
    
    print("=" * 80)
    print("AUTOMATIC DATASET SPLITTER")
    print("=" * 80)
    print(f"\nSource: {source.resolve()}")
    print(f"Output: {output.resolve()}")
    print(f"\nSplit: Train {TRAIN_RATIO:.0%} / Val {VAL_RATIO:.0%} / Test {TEST_RATIO:.0%}")
    
    # Check source exists
    if not source.exists():
        print(f"\n❌ ERROR: Source directory not found: {source}")
        print("\nExpected structure:")
        print("  mendeley_raw/")
        print("    ├── class1/")
        print("    │   ├── img1.jpg")
        print("    │   └── img2.jpg")
        print("    └── class2/")
        print("        └── img3.jpg")
        return
    
    # Create output directories
    for split in ['train', 'val', 'test']:
        (output / split).mkdir(parents=True, exist_ok=True)
    
    # Process each class
    print("\n" + "-" * 80)
    print("PROCESSING CLASSES")
    print("-" * 80)
    
    stats = defaultdict(lambda: {'train': 0, 'val': 0, 'test': 0})
    skipped_classes = []
    
    # Get all class directories
    class_dirs = [d for d in source.iterdir() if d.is_dir()]
    
    if len(class_dirs) == 0:
        print(f"\n❌ ERROR: No class directories found in {source}")
        print("\nMake sure your data is organized as:")
        print("  source_dir/")
        print("    ├── class1/ (folder)")
        print("    └── class2/ (folder)")
        return
    
    print(f"\nFound {len(class_dirs)} classes\n")
    
    for class_dir in sorted(class_dirs):
        class_name = class_dir.name
        
        # Get all images
        images = get_image_files(class_dir)
        
        if len(images) < MIN_IMAGES_PER_CLASS:
            print(f"⚠️  {class_name:30s} - SKIPPED (only {len(images)} images, need {MIN_IMAGES_PER_CLASS}+)")
            skipped_classes.append(class_name)
            continue
        
        # Shuffle images
        images = list(images)
        random.shuffle(images)
        
        # Calculate split indices
        n_total = len(images)
        n_train = int(n_total * TRAIN_RATIO)
        n_val = int(n_total * VAL_RATIO)
        # Remaining goes to test to ensure we use all images
        
        # Split
        train_imgs = images[:n_train]
        val_imgs = images[n_train:n_train + n_val]
        test_imgs = images[n_train + n_val:]
        
        # Copy files
        for split_name, split_imgs in [('train', train_imgs), 
                                        ('val', val_imgs), 
                                        ('test', test_imgs)]:
            split_dir = output / split_name / class_name
            split_dir.mkdir(parents=True, exist_ok=True)
            
            for img in split_imgs:
                dest = split_dir / img.name
                shutil.copy2(img, dest)
                stats[class_name][split_name] += 1
        
        print(f"✓ {class_name:30s} - {len(images):4d} images → "
              f"Train: {len(train_imgs):4d}, Val: {len(val_imgs):4d}, Test: {len(test_imgs):4d}")
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    
    total_train = sum(s['train'] for s in stats.values())
    total_val = sum(s['val'] for s in stats.values())
    total_test = sum(s['test'] for s in stats.values())
    total_all = total_train + total_val + total_test
    
    print(f"\nClasses processed: {len(stats)}")
    if skipped_classes:
        print(f"Classes skipped: {len(skipped_classes)}")
        print(f"  (too few images: {', '.join(skipped_classes[:5])}...)")
    
    print(f"\nTotal images: {total_all:,}")
    print(f"  Train: {total_train:6,} ({total_train/total_all*100:.1f}%)")
    print(f"  Val:   {total_val:6,} ({total_val/total_all*100:.1f}%)")
    print(f"  Test:  {total_test:6,} ({total_test/total_all*100:.1f}%)")
    
    print(f"\nOutput saved to: {output.resolve()}")
    print("\nDirectory structure:")
    print(f"  {output.name}/")
    print(f"    ├── train/ ({total_train:,} images in {len(stats)} classes)")
    print(f"    ├── val/   ({total_val:,} images in {len(stats)} classes)")
    print(f"    └── test/  ({total_test:,} images in {len(stats)} classes)")
    
    print("\n" + "=" * 80)
    print("✅ DATASET READY FOR TRAINING!")
    print("=" * 80)
    print("\nNext step: Run training script")
    print("  python train_mendeley.py")
    print("=" * 80)


def verify_split():
    """Verify the split dataset"""
    
    output = Path(OUTPUT_DIR)
    
    if not output.exists():
        print(f"Dataset not found: {output}")
        return
    
    print("\n" + "=" * 80)
    print("DATASET VERIFICATION")
    print("=" * 80)
    
    for split in ['train', 'val', 'test']:
        split_path = output / split
        if not split_path.exists():
            print(f"\n❌ Missing: {split}/")
            continue
        
        classes = [d for d in split_path.iterdir() if d.is_dir()]
        total_images = sum(len(list(c.glob('*'))) for c in classes)
        
        print(f"\n{split.upper()}:")
        print(f"  Classes: {len(classes)}")
        print(f"  Images: {total_images:,}")
        
        # Show sample classes
        if classes:
            print(f"  Sample classes: {', '.join([c.name for c in classes[:3]])}...")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--verify":
        verify_split()
    else:
        # Check if ratios sum to 1.0
        total_ratio = TRAIN_RATIO + VAL_RATIO + TEST_RATIO
        if abs(total_ratio - 1.0) > 0.01:
            print(f"❌ ERROR: Ratios must sum to 1.0 (currently {total_ratio})")
            exit(1)
        
        split_dataset()
        verify_split()