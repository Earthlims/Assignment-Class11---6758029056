"""
Data cleaning script for the pizza/not_pizza dataset.

Run ONCE before training. It will:
  1. Skip corrupted/unreadable images
  2. Remove exact duplicate images (same perceptual hash)
  3. Remove near-duplicate images (hamming distance <= 4)
  4. Flag images smaller than 100x100
  5. Copy remaining train images to dataset/pizza_data_clean/train/
  6. Copy test set UNCHANGED to dataset/pizza_data_clean/test/ (best practice: never clean test)
  7. Write a report to tmp/cleaning_report.txt

Usage (on GPU server inside docker):
    python /opt/project/src/data_cleaning.py
"""

import os
import shutil
from pathlib import Path
from PIL import Image
import imagehash

SRC_DIR = '/opt/project/dataset/pizza_data'
DST_DIR = '/opt/project/dataset/pizza_data_clean'
REPORT_PATH = '/opt/project/tmp/cleaning_report.txt'

HAMMING_THRESHOLD = 4  # 0 = identical, higher = more permissive. 4 is a common near-dup cutoff
MIN_SIZE = 100  # images smaller than this get flagged


def clean_split(split_name, report_lines):
    src_split = os.path.join(SRC_DIR, split_name)
    dst_split = os.path.join(DST_DIR, split_name)

    removed_corrupt = 0
    removed_dup = 0
    flagged_small = 0
    kept = 0

    for class_name in sorted(os.listdir(src_split)):
        src_class = os.path.join(src_split, class_name)
        dst_class = os.path.join(dst_split, class_name)
        if not os.path.isdir(src_class):
            continue
        os.makedirs(dst_class, exist_ok=True)

        seen_hashes = []
        for fname in sorted(os.listdir(src_class)):
            src_file = os.path.join(src_class, fname)
            if not os.path.isfile(src_file):
                continue

            try:
                img = Image.open(src_file)
                img.verify()
                img = Image.open(src_file).convert('RGB')
            except Exception as e:
                report_lines.append(f'[CORRUPT] {split_name}/{class_name}/{fname} -> {e}')
                removed_corrupt += 1
                continue

            w, h = img.size
            if w < MIN_SIZE or h < MIN_SIZE:
                report_lines.append(f'[SMALL {w}x{h}] {split_name}/{class_name}/{fname} (flagged, kept)')
                flagged_small += 1

            phash = imagehash.phash(img)
            is_dup = False
            for existing in seen_hashes:
                if phash - existing <= HAMMING_THRESHOLD:
                    is_dup = True
                    break

            if is_dup:
                report_lines.append(f'[DUPLICATE] {split_name}/{class_name}/{fname}')
                removed_dup += 1
                continue

            seen_hashes.append(phash)
            shutil.copy2(src_file, os.path.join(dst_class, fname))
            kept += 1

    return removed_corrupt, removed_dup, flagged_small, kept


def main():
    Path(DST_DIR).mkdir(parents=True, exist_ok=True)
    Path(os.path.dirname(REPORT_PATH)).mkdir(parents=True, exist_ok=True)

    report = []
    report.append('=' * 60)
    report.append('DATA CLEANING REPORT')
    report.append('=' * 60)

    total_corrupt = total_dup = total_small = total_kept = 0

    for split in ['train', 'test']:
        report.append(f'\n--- {split.upper()} SPLIT ---')
        if split == 'test':
            # Best practice: do NOT modify test set. Just copy as-is.
            src_split = os.path.join(SRC_DIR, split)
            dst_split = os.path.join(DST_DIR, split)
            if os.path.exists(dst_split):
                shutil.rmtree(dst_split)
            shutil.copytree(src_split, dst_split)
            report.append(f'Test set copied unchanged (no cleaning applied to test data).')
            continue

        c, d, s, k = clean_split(split, report)
        total_corrupt += c
        total_dup += d
        total_small += s
        total_kept += k
        report.append(f'\nSummary for {split}: corrupt={c}, duplicates={d}, small(flagged)={s}, kept={k}')

    report.append('\n' + '=' * 60)
    report.append('TOTAL (train only):')
    report.append(f'  Corrupt removed:    {total_corrupt}')
    report.append(f'  Duplicates removed: {total_dup}')
    report.append(f'  Small (flagged):    {total_small}')
    report.append(f'  Images kept:        {total_kept}')
    report.append('=' * 60)

    with open(REPORT_PATH, 'w') as f:
        f.write('\n'.join(report))

    print('\n'.join(report[-8:]))
    print(f'\nFull report: {REPORT_PATH}')
    print(f'Cleaned dataset: {DST_DIR}')


if __name__ == '__main__':
    main()
