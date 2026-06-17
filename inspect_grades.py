import os
import glob
import pandas as pd
import numpy as np
import cv2

data_dir = "E:/ALI/kaggle_3m"
csv_path = os.path.join(data_dir, "data.csv")
df = pd.read_csv(csv_path)

# Map patient to grade
patient_to_grade = dict(zip(df['Patient'], df['neoplasm_histologic_grade']))

tif_files = glob.glob(os.path.join(data_dir, "TCGA_*/*.tif"))
images = [f for f in tif_files if "mask" not in f]

grade_counts = {1.0: 0, 2.0: 0, 'NaN': 0}
tumor_grade_counts = {1.0: 0, 2.0: 0, 'NaN': 0}

total_slices = 0
tumor_slices = 0

for img_path in images:
    mask_path = img_path.replace(".tif", "_mask.tif")
    if not os.path.exists(mask_path):
        continue
    
    # Get patient ID
    # Path is like E:/ALI/kaggle_3m\TCGA_CS_4941_19960909\TCGA_CS_4941_19960909_1.tif
    parts = os.path.basename(img_path).split('_')
    patient_id = f"{parts[0]}_{parts[1]}_{parts[2]}"
    
    grade = patient_to_grade.get(patient_id, np.nan)
    if pd.isna(grade):
        grade_key = 'NaN'
    else:
        grade_key = float(grade)
        
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    has_tumor = np.sum(mask) > 0
    
    total_slices += 1
    grade_counts[grade_key] += 1
    
    if has_tumor:
        tumor_slices += 1
        tumor_grade_counts[grade_key] += 1

print(f"Total slices processed: {total_slices}")
print("Grade distribution for all slices:")
print(grade_counts)
print(f"Tumor slices (non-empty mask): {tumor_slices}")
print("Grade distribution for tumor slices:")
print(tumor_grade_counts)
