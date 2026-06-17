import os
import glob
import pandas as pd
import numpy as np
import cv2

# Define paths
data_dir = "E:/ALI/kaggle_3m"
csv_path = os.path.join(data_dir, "data.csv")

# 1. Read CSV
print("--- Reading CSV ---")
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    print(df.head())
    print("CSV Shape:", df.shape)
    print("Neoplasm Grade distribution:")
    print(df['neoplasm_histologic_grade'].value_counts(dropna=False))
else:
    print("data.csv not found at", csv_path)

# 2. Count images and masks
print("\n--- Scanning Image Files ---")
tif_files = glob.glob(os.path.join(data_dir, "TCGA_*/*.tif"))
images = [f for f in tif_files if "mask" not in f]
masks = [f for f in tif_files if "mask" in f]

print(f"Total TIF files found: {len(tif_files)}")
print(f"Total Images: {len(images)}")
print(f"Total Masks: {len(masks)}")

# 3. Analyze mask presence
print("\n--- Mask Analysis ---")
mask_positive_count = 0
mask_sizes = []
for i, m_path in enumerate(masks):
    mask = cv2.imread(m_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        continue
    mask_sum = np.sum(mask)
    if mask_sum > 0:
        mask_positive_count += 1
    if i < 5:
        print(f"Mask {os.path.basename(m_path)} - Sum: {mask_sum}, Unique values: {np.unique(mask)}")

print(f"Slices with tumor (non-zero mask): {mask_positive_count} / {len(masks)} ({mask_positive_count/len(masks)*100:.2f}%)")
print(f"Slices without tumor (zero mask): {len(masks) - mask_positive_count} / {len(masks)} ({(len(masks) - mask_positive_count)/len(masks)*100:.2f}%)")
