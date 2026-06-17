import cv2
import glob
import numpy as np
import os

data_dir = "E:/ALI/kaggle_3m"
tif_files = glob.glob(os.path.join(data_dir, "TCGA_*/*.tif"))
images = [f for f in tif_files if "mask" not in f]

tumor_img_path = None
for img_path in images:
    mask_path = img_path.replace(".tif", "_mask.tif")
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is not None and mask.sum() > 5000:
        tumor_img_path = img_path
        break

if tumor_img_path:
    print("Found tumor image:", tumor_img_path)
    img = cv2.imread(tumor_img_path, cv2.IMREAD_COLOR)
    # cv2 loads as BGR
    # B = Channel 0, G = Channel 1, R = Channel 2
    mask = cv2.imread(tumor_img_path.replace(".tif", "_mask.tif"), cv2.IMREAD_GRAYSCALE)
    tumor_pixels = img[mask > 127]
    normal_pixels = img[(mask <= 127) & (img.sum(axis=2) > 50)]
    
    print("Tumor mean BGR:", tumor_pixels.mean(axis=0))
    print("Normal brain mean BGR:", normal_pixels.mean(axis=0))
    
    # Check if there is any pure green highlight
    # (e.g. G is very high while B and R are very low)
    print("Checking for green highlight in tumor area...")
    print("Tumor max BGR:", tumor_pixels.max(axis=0))
    print("Tumor min BGR:", tumor_pixels.min(axis=0))
else:
    print("No tumor image found.")
