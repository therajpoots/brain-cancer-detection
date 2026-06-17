import os
import glob
import argparse
import pandas as pd
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.formula.api import ols

from tqdm import tqdm

# Try to import xai and generate_report
try:
    from xai import GradCAMPlusPlus, overlay_heatmap
    from generate_report import get_deepseek_clinical_report, build_pdf_report
except ImportError:
    # Fallbacks will be defined if imports fail
    pass

# Set seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# ==========================================
# 1. Dataset & Data Loading
# ==========================================

class BrainMRIDataset(Dataset):
    def __init__(self, images_paths, preload=True):
        self.images_paths = images_paths
        self.preload = preload
        if self.preload:
            print(f"Preloading {len(images_paths)} images and masks into RAM...")
            self.images = []
            self.masks = []
            self.labels = []
            self.pids = []
            for img_path in tqdm(images_paths, desc="Preloading Dataset"):
                mask_path = img_path.replace(".tif", "_mask.tif")
                
                # Read image (3 channels)
                image = cv2.imread(img_path, cv2.IMREAD_COLOR)
                if image is None:
                    raise FileNotFoundError(f"Image not found at {img_path}")
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # Read mask (1 channel)
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise FileNotFoundError(f"Mask not found at {mask_path}")
                    
                # Resize to 128x128
                image = cv2.resize(image, (128, 128))
                mask = cv2.resize(mask, (128, 128))
                
                # Normalize
                image = image.astype(np.float32) / 255.0
                mask = (mask > 127).astype(np.float32)
                
                # Convert to PyTorch tensors
                image_tensor = torch.tensor(image).permute(2, 0, 1) # (3, 128, 128)
                mask_tensor = torch.tensor(mask).unsqueeze(0)       # (1, 128, 128)
                has_tumor = 1.0 if mask_tensor.sum() > 0 else 0.0
                patient_id = os.path.basename(os.path.dirname(img_path))
                
                self.images.append(image_tensor)
                self.masks.append(mask_tensor)
                self.labels.append(torch.tensor(has_tumor, dtype=torch.float32))
                self.pids.append(patient_id)
        
    def __len__(self):
        return len(self.images_paths)
        
    def __getitem__(self, idx):
        if self.preload:
            return self.images[idx], self.masks[idx], self.labels[idx], self.pids[idx]
            
        img_path = self.images_paths[idx]
        mask_path = img_path.replace(".tif", "_mask.tif")
        
        # Read image (3 channels)
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Image not found at {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Read mask (1 channel)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Mask not found at {mask_path}")
            
        # Resize to 128x128
        image = cv2.resize(image, (128, 128))
        mask = cv2.resize(mask, (128, 128))
        
        # Normalize
        image = image.astype(np.float32) / 255.0
        mask = (mask > 127).astype(np.float32)
        
        # Convert to PyTorch tensors
        image_tensor = torch.tensor(image).permute(2, 0, 1) # (3, 128, 128)
        mask_tensor = torch.tensor(mask).unsqueeze(0)       # (1, 128, 128)
        
        # Classification Label: 1 if tumor is present, else 0
        has_tumor = 1.0 if mask_tensor.sum() > 0 else 0.0
        
        # Get patient folder name
        patient_id = os.path.basename(os.path.dirname(img_path))
        
        return image_tensor, mask_tensor, torch.tensor(has_tumor, dtype=torch.float32), patient_id


def get_patient_splits(data_dir, train_ratio=0.75, val_ratio=0.125, test_ratio=0.125):
    patient_dirs = glob.glob(os.path.join(data_dir, "TCGA_*"))
    patient_ids = [os.path.basename(d) for d in patient_dirs if os.path.isdir(d)]
    
    np.random.shuffle(patient_ids)
    
    n_patients = len(patient_ids)
    n_train = int(train_ratio * n_patients)
    n_val = int(val_ratio * n_patients)
    
    train_patients = set(patient_ids[:n_train])
    val_patients = set(patient_ids[n_train:n_train+n_val])
    test_patients = set(patient_ids[n_train+n_val:])
    
    return train_patients, val_patients, test_patients


def load_dataset(data_dir, quick_mode=False):
    tif_files = glob.glob(os.path.join(data_dir, "TCGA_*/*.tif"))
    images_paths = sorted([f for f in tif_files if "mask" not in f])
    
    train_patients, val_patients, test_patients = get_patient_splits(data_dir)
    
    train_paths, val_paths, test_paths = [], [], []
    
    for path in images_paths:
        pid = os.path.basename(os.path.dirname(path))
        if pid in train_patients:
            train_paths.append(path)
        elif pid in val_patients:
            val_paths.append(path)
        elif pid in test_patients:
            test_paths.append(path)
            
    if quick_mode:
        # Use a small balanced subset for quick execution (50 images per split)
        np.random.shuffle(train_paths)
        np.random.shuffle(val_paths)
        np.random.shuffle(test_paths)
        train_paths = train_paths[:60]
        val_paths = val_paths[:20]
        test_paths = test_paths[:20]
        
    print(f"Data Split - Train: {len(train_paths)}, Val: {len(val_paths)}, Test: {len(test_paths)}")
    
    return (BrainMRIDataset(train_paths), 
            BrainMRIDataset(val_paths), 
            BrainMRIDataset(test_paths))

# ==========================================
# 2. Model Architectures
# ==========================================

# --- Attention U-Net ---

class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        if g1.shape[2:] != x1.shape[2:]:
            g1 = F.interpolate(g1, size=x1.shape[2:], mode='bilinear', align_corners=False)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(ConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)


class AttentionUNet(nn.Module):
    def __init__(self, in_ch=3, out_ch=1):
        super(AttentionUNet, self).__init__()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.conv1 = ConvBlock(in_ch, 16)
        self.conv2 = ConvBlock(16, 32)
        self.conv3 = ConvBlock(32, 64)
        self.conv4 = ConvBlock(64, 128)
        self.conv5 = ConvBlock(128, 256)
        
        self.up5 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.att5 = AttentionGate(F_g=128, F_l=128, F_int=64)
        self.up_conv5 = ConvBlock(256, 128)
        
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.att4 = AttentionGate(F_g=64, F_l=64, F_int=32)
        self.up_conv4 = ConvBlock(128, 64)
        
        self.up3 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.att3 = AttentionGate(F_g=32, F_l=32, F_int=16)
        self.up_conv3 = ConvBlock(64, 32)
        
        self.up2 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.att2 = AttentionGate(F_g=16, F_l=16, F_int=8)
        self.up_conv2 = ConvBlock(32, 16)
        
        self.out = nn.Conv2d(16, out_ch, kernel_size=1)
        
    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.maxpool(x1)
        x2 = self.conv2(x2)
        x3 = self.maxpool(x2)
        x3 = self.conv3(x3)
        x4 = self.maxpool(x3)
        x4 = self.conv4(x4)
        x5 = self.maxpool(x4)
        x5 = self.conv5(x5)
        
        d5 = self.up5(x5)
        x4_att = self.att5(g=d5, x=x4)
        d5 = torch.cat((x4_att, d5), dim=1)
        d5 = self.up_conv5(d5)
        
        d4 = self.up4(d5)
        x3_att = self.att4(g=d4, x=x3)
        d4 = torch.cat((x3_att, d4), dim=1)
        d4 = self.up_conv4(d4)
        
        d3 = self.up3(d4)
        x2_att = self.att3(g=d3, x=x2)
        d3 = torch.cat((x2_att, d3), dim=1)
        d3 = self.up_conv3(d3)
        
        d2 = self.up2(d3)
        x1_att = self.att2(g=d2, x=x1)
        d2 = torch.cat((x1_att, d2), dim=1)
        d2 = self.up_conv2(d2)
        
        return torch.sigmoid(self.out(d2))

# --- Custom CNN with CBAM (Self-Attention) ---

class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=8):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x))


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=8, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        out = x * self.ca(x)
        return out * self.sa(out)


class SelfAttentionCNN(nn.Module):
    def __init__(self, in_ch=3, out_ch=1):
        super(SelfAttentionCNN, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.cbam = CBAM(32)
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        
        self.fc = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, out_ch)
        )
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.cbam(x)
        x = self.conv3(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# ==========================================
# 3. Loss Functions & Training Loops
# ==========================================

class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.2, epsilon=1e-6):
        super(BCEDiceLoss, self).__init__()
        self.bce_weight = bce_weight
        self.epsilon = epsilon
        
    def forward(self, pred, target):
        # Standard BCE loss over all pixels
        bce = F.binary_cross_entropy(pred, target, reduction='mean')
        
        # Vectorized per-slice Dice loss
        # Flatten spatial dimensions: (B, C, H, W) -> (B, C * H * W)
        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)
        
        intersection = (pred_flat * target_flat).sum(dim=1)
        denom = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        
        dice = (2.0 * intersection + self.epsilon) / (denom + self.epsilon)
        dice_loss = (1.0 - dice).mean()
        
        return self.bce_weight * bce + (1.0 - self.bce_weight) * dice_loss


def train_unet(model, train_loader, val_loader, epochs, device):
    import gc
    criterion = BCEDiceLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
    best_val_dice = 0.0
    history = {'train_loss': [], 'val_loss': [], 'val_dice': []}
    
    print("--- Training Attention U-Net ---")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [U-Net Train]")
        for images, masks, _, _ in pbar:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [U-Net Val]", leave=False)
        with torch.no_grad():
            for images, masks, _, _ in pbar_val:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item() * images.size(0)
                
                # Compute element-wise Dice scores correctly handling healthy slices (empty target)
                pred = (outputs > 0.5).float()
                dice_scores = []
                for p, m in zip(pred, masks):
                    p_sum = p.sum().item()
                    m_sum = m.sum().item()
                    if m_sum == 0 and p_sum == 0:
                        dice_scores.append(1.0)
                    elif m_sum == 0 and p_sum > 0:
                        dice_scores.append(0.0)
                    else:
                        inter = (p * m).sum().item()
                        dice_scores.append(2.0 * inter / (p_sum + m_sum + 1e-7))
                val_dice += np.mean(dice_scores) * images.size(0)
                pbar_val.set_postfix({'loss': f"{loss.item():.4f}", 'dice': f"{np.mean(dice_scores):.4f}"})
                
        val_loss /= len(val_loader.dataset)
        val_dice /= len(val_loader.dataset)
        
        # Step the scheduler based on validation Dice
        scheduler.step(val_dice)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_dice'].append(val_dice)
        
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Dice: {val_dice:.4f}")
        
        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(model.state_dict(), "unet_best.pth")
            
        # Clear GPU cache to avoid memory fragmentation or paging slowdowns
        torch.cuda.empty_cache()
        gc.collect()
            
    # Load best weights safely using weights_only=True
    model.load_state_dict(torch.load("unet_best.pth", weights_only=True))
    return history


def train_classifier(model, train_loader, val_loader, epochs, device, model_name="Classifier"):
    import gc
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    best_val_acc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'val_acc': []}
    
    print(f"--- Training {model_name} ---")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [{model_name} Train]")
        for images, _, labels, _ in pbar:
            images, labels = images.to(device), labels.to(device).unsqueeze(1)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        train_loss /= len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0
        pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [{model_name} Val]", leave=False)
        with torch.no_grad():
            for images, _, labels, _ in pbar_val:
                images, labels = images.to(device), labels.to(device).unsqueeze(1)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                
                preds = (torch.sigmoid(outputs) > 0.5).float()
                val_correct += (preds == labels).sum().item()
                pbar_val.set_postfix({'loss': f"{loss.item():.4f}"})
                
        val_loss /= len(val_loader.dataset)
        val_acc = val_correct / len(val_loader.dataset)
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), f"{model_name.lower().replace(' ', '_')}_best.pth")
            
        # Clear GPU cache to avoid memory fragmentation
        torch.cuda.empty_cache()
        gc.collect()
            
    model.load_state_dict(torch.load(f"{model_name.lower().replace(' ', '_')}_best.pth", weights_only=True))
    return history

# ==========================================
# 4. Statistical Analysis
# ==========================================

def run_mcnemars_test(y_true, y_pred_a, y_pred_b):
    """
    Perform McNemar's statistical test for comparing two paired classifiers.
    y_true, y_pred_a, y_pred_b are binary (0 or 1).
    Contingency table format:
                    System B Correct    System B Incorrect
    Sys A Correct         a (yes/yes)         b (yes/no)
    Sys A Incorrect       c (no/yes)          d (no/no)
    """
    correct_a = (y_pred_a == y_true)
    correct_b = (y_pred_b == y_true)
    
    b = np.sum(correct_a & ~correct_b) # Correct in A, Incorrect in B
    c = np.sum(~correct_a & correct_b) # Incorrect in A, Correct in B
    
    # McNemar's chi-squared test statistic (with Yates' continuity correction)
    if b + c > 0:
        stat = (abs(b - c) - 1)**2 / (b + c)
        # p-value using chi2 distribution with 1 degree of freedom
        from scipy.stats import chi2
        p_val = chi2.sf(stat, 1)
    else:
        stat = 0.0
        p_val = 1.0
        
    return stat, p_val, b, c


def bootstrap_ci(y_true, y_pred, n_bootstraps=1000, alpha=0.05):
    """Compute 95% Confidence Intervals for Accuracy using bootstrapping."""
    scores = []
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    n_samples = len(y_true)
    
    for _ in range(n_bootstraps):
        indices = np.random.choice(n_samples, n_samples, replace=True)
        if len(np.unique(y_true[indices])) < 2:
            continue
        scores.append(accuracy_score(y_true[indices], y_pred[indices]))
        
    scores = np.sort(scores)
    lower = scores[int((alpha/2) * len(scores))]
    upper = scores[int((1 - alpha/2) * len(scores))]
    return lower, upper


def run_anova_analysis(test_loader, y_pred_a, y_pred_b, data_csv_path):
    """
    Run two-way ANOVA to verify if age or neoplasm grade interact with the classifiers' accuracy.
    """
    df_clinical = pd.read_csv(data_csv_path)
    # Map patient to grade and gender
    patient_to_grade = dict(zip(df_clinical['Patient'], df_clinical['neoplasm_histologic_grade']))
    patient_to_gender = dict(zip(df_clinical['Patient'], df_clinical['gender']))
    
    records = []
    
    # Extract patient IDs from dataset paths in the same order as dataloader
    # Dataloader is un-shuffled for testing, so order matches predictions
    idx = 0
    for _, _, y_true_batch, pids in test_loader:
        for val, pid in zip(y_true_batch, pids):
            # Clean patient ID to match data.csv format (TCGA_CS_4941)
            parts = pid.split('_')
            clean_pid = f"{parts[0]}_{parts[1]}_{parts[2]}"
            
            grade = patient_to_grade.get(clean_pid, np.nan)
            gender = patient_to_gender.get(clean_pid, np.nan)
            
            # Record System A prediction accuracy
            records.append({
                'System': 'A (Raw Full Slice)',
                'Patient': clean_pid,
                'Grade': 'Grade II' if grade == 1.0 else ('Grade III' if grade == 2.0 else np.nan),
                'Gender': 'Female' if gender == 1.0 else ('Male' if gender == 2.0 else np.nan),
                'Correct': int(y_pred_a[idx] == val.item())
            })
            
            # Record System B prediction accuracy
            records.append({
                'System': 'B (Tumor Cutout)',
                'Patient': clean_pid,
                'Grade': 'Grade II' if grade == 1.0 else ('Grade III' if grade == 2.0 else np.nan),
                'Gender': 'Female' if gender == 1.0 else ('Male' if gender == 2.0 else np.nan),
                'Correct': int(y_pred_b[idx] == val.item())
            })
            idx += 1
            
    df_anova = pd.DataFrame(records).dropna()
    
    if len(df_anova) > 10:
        # Fit ANOVA model: Correct ~ C(System) + C(Grade) + C(Gender)
        model = ols('Correct ~ C(System) + C(Grade) + C(Gender)', data=df_anova).fit()
        anova_table = sm.stats.anova_lm(model, typ=2)
        print("\n--- Two-Way ANOVA Results ---")
        print(anova_table)
        
        system_p = anova_table.loc['C(System)', 'PR(>F)']
        grade_p = anova_table.loc['C(Grade)', 'PR(>F)']
        gender_p = anova_table.loc['C(Gender)', 'PR(>F)']
        return system_p, grade_p, gender_p, df_anova
        
    return 1.0, 1.0, 1.0, df_anova

# ==========================================
# 5. Nature-Style Plotting
# ==========================================

def configure_plots_style():
    """Apply elegant, publication-grade Nature styles to matplotlib."""
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['Helvetica', 'Arial', 'DejaVu Sans']
    plt.rcParams['font.size'] = 8
    plt.rcParams['axes.labelsize'] = 9
    plt.rcParams['axes.titlesize'] = 10
    plt.rcParams['legend.fontsize'] = 8
    plt.rcParams['xtick.labelsize'] = 8
    plt.rcParams['ytick.labelsize'] = 8
    plt.rcParams['figure.titlesize'] = 11
    
    # Nature palette (Sage green, soft teal, muted gold, slate blue)
    plt.rcParams['axes.prop_cycle'] = plt.cycler(color=['#2C5E43', '#3182CE', '#D69E2E', '#805AD5', '#E53E3E'])


def plot_unet_results(unet_history, save_dir="plots"):
    plt.figure(figsize=(6.5, 3), dpi=300)
    
    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(unet_history['train_loss'], label='Train Loss', linewidth=1.2)
    plt.plot(unet_history['val_loss'], label='Val Loss', linewidth=1.2, linestyle='--')
    plt.xlabel('Epoch')
    plt.ylabel('BCE-Dice Loss')
    plt.title('U-Net Loss History')
    plt.legend(frameon=False)
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    
    # Dice plot
    plt.subplot(1, 2, 2)
    plt.plot(unet_history['val_dice'], label='Val Dice', color='#3182CE', linewidth=1.2)
    plt.xlabel('Epoch')
    plt.ylabel('Dice Coefficient')
    plt.title('U-Net Validation Dice')
    plt.legend(frameon=False)
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "unet_training_history.png"), bbox_inches='tight')
    plt.close()


def plot_classifiers_comparison(history_a, history_b, save_dir="plots"):
    plt.figure(figsize=(6.5, 3), dpi=300)
    
    # Loss plot
    plt.subplot(1, 2, 1)
    plt.plot(history_a['train_loss'], label='Sys A Train', color='#E53E3E', linewidth=1.2)
    plt.plot(history_b['train_loss'], label='Sys B Train', color='#2C5E43', linewidth=1.2)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Classifiers Loss History')
    plt.legend(frameon=False)
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    
    # Accuracy plot
    plt.subplot(1, 2, 2)
    plt.plot(history_a['val_acc'], label='Sys A Val', color='#E53E3E', linewidth=1.2, linestyle='--')
    plt.plot(history_b['val_acc'], label='Sys B Val', color='#2C5E43', linewidth=1.2)
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Classifiers Validation Accuracy')
    plt.legend(frameon=False)
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "classifiers_training_history.png"), bbox_inches='tight')
    plt.close()


def plot_confusion_matrices(y_true, y_pred_a, y_pred_b, save_dir="plots"):
    cm_a = confusion_matrix(y_true, y_pred_a)
    cm_b = confusion_matrix(y_true, y_pred_b)
    
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.8), dpi=300)
    
    # System A Confusion Matrix
    im0 = axes[0].imshow(cm_a, interpolation='nearest', cmap=plt.cm.Greens)
    axes[0].set_title('System A (Raw Image)')
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(['No Cancer', 'Cancer'])
    axes[0].set_yticklabels(['No Cancer', 'Cancer'])
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('True')
    
    # Annotate values
    for i in range(2):
        for j in range(2):
            axes[0].text(j, i, str(cm_a[i, j]), ha="center", va="center", 
                         color="white" if cm_a[i, j] > cm_a.max()/2 else "black")
            
    # System B Confusion Matrix
    im1 = axes[1].imshow(cm_b, interpolation='nearest', cmap=plt.cm.Greens)
    axes[1].set_title('System B (Tumor Cutout)')
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(['No Cancer', 'Cancer'])
    axes[1].set_yticklabels(['No Cancer', 'Cancer'])
    axes[1].set_xlabel('Predicted')
    
    # Annotate values
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, str(cm_b[i, j]), ha="center", va="center", 
                         color="white" if cm_b[i, j] > cm_b.max()/2 else "black")
            
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "classifiers_confusion_matrices.png"), bbox_inches='tight')
    plt.close()


def plot_anova_findings(df_anova, save_dir="plots"):
    if df_anova.empty:
        return
        
    plt.figure(figsize=(6.5, 3), dpi=300)
    
    # Grouped Bar Plot: System vs Grade on Accuracy
    grouped = df_anova.groupby(['System', 'Grade'])['Correct'].mean().unstack()
    
    grouped.plot(kind='bar', color=['#9BBEA4', '#2C5E43'], ax=plt.gca(), width=0.6)
    plt.xlabel('Classification System')
    plt.ylabel('Mean Accuracy')
    plt.title('Classification Accuracy across Neoplasm Grade')
    plt.xticks(rotation=0)
    plt.ylim(0, 1.15)
    plt.legend(frameon=False, loc='upper right')
    plt.gca().spines['top'].set_visible(False)
    plt.gca().spines['right'].set_visible(False)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "anova_grade_interaction.png"), bbox_inches='tight')
    plt.close()

# ==========================================
# 6. Main Execution Pipeline
# ==========================================

def visual_quality_gate(unet, test_dataset, device):
    import random
    unet.eval()
    
    # Filter test set for slices that contain tumors
    tumor_indices = []
    for idx in range(len(test_dataset)):
        _, gt_mask, _, _ = test_dataset[idx]
        if gt_mask.sum() > 0:
            tumor_indices.append(idx)
            
    if len(tumor_indices) < 3:
        # Fallback to any random indices if not enough tumor slices are available
        selected_indices = random.sample(range(len(test_dataset)), min(3, len(test_dataset)))
    else:
        selected_indices = random.sample(tumor_indices, 3)
        
    fig, axes = plt.subplots(len(selected_indices), 4, figsize=(10, 2.5 * len(selected_indices)), dpi=120)
    plt.suptitle("Quality Gate: Segmentation Visual Check (Test Set)", fontsize=13, fontweight='bold', color='#2C5E43')
    
    # In case there is only 1 sample, wrap axes in 2D array format
    if len(selected_indices) == 1:
        axes = np.expand_dims(axes, axis=0)
        
    for i, idx in enumerate(selected_indices):
        img_tensor, mask_tensor, _, _ = test_dataset[idx]
        
        # Predict mask
        with torch.no_grad():
            inputs = img_tensor.unsqueeze(0).to(device)
            pred_mask = unet(inputs).squeeze(0).cpu()
            pred_mask_binary = (pred_mask > 0.5).float()
            
        img = img_tensor.permute(1, 2, 0).numpy()
        gt_m = mask_tensor.squeeze(0).numpy()
        pred_m = pred_mask_binary.squeeze(0).numpy()
        
        # Mask original image with predicted binary mask
        mask_3ch = pred_mask_binary.permute(1, 2, 0).repeat(1, 1, 3).numpy()
        cutout = img * mask_3ch
        
        # Plotting
        # Original Image
        axes[i, 0].imshow(img)
        axes[i, 0].set_title(f"Sample {i+1}: Original FLAIR")
        axes[i, 0].axis('off')
        
        # Ground Truth Mask
        axes[i, 1].imshow(gt_m, cmap='gray')
        axes[i, 1].set_title("Ground Truth Mask")
        axes[i, 1].axis('off')
        
        # Predicted Mask
        axes[i, 2].imshow(pred_m, cmap='gray')
        axes[i, 2].set_title("Predicted Mask (U-Net)")
        axes[i, 2].axis('off')
        
        # Tumor Cutout
        axes[i, 3].imshow(cutout)
        axes[i, 3].set_title("Isolated Tumor Cutout")
        axes[i, 3].axis('off')
        
    plt.tight_layout()
    plt.savefig("plots/visual_quality_gate.png", bbox_inches='tight')
    
    if os.environ.get("NON_INTERACTIVE") == "1":
        print("\n[Visual Quality Gate] Non-interactive mode detected. Automatically approving model and saving plot to plots/visual_quality_gate.png")
        plt.close()
        return True
        
    print("\n[Visual Quality Gate] Displaying test set segmentations in a popup plot window...")
    print(">>> Close the plot window to release control back to the terminal, and type your decision.")
    plt.show()
    
    # Prompt the user in the console
    while True:
        response = input("\nDoes the segmentation look correct? Proceed to train classifiers and deploy webapp? (y/n): ").strip().lower()
        if response in ['y', 'yes']:
            print("Model approved! Continuing pipeline execution...")
            return True
        elif response in ['n', 'no']:
            print("Model rejected. Terminating training pipeline.")
            import sys
            sys.exit("Execution aborted by user at visual quality gate check.")
        else:
            print("Invalid input. Please enter 'y' or 'n'.")


def main():
    parser = argparse.ArgumentParser(description="LGG-MRI Cancer Detection Training & XAI Pipeline")
    parser.add_argument("--quick", action="store_true", help="Run in fast quick testing mode (2 epochs, 50 images)")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using execution device: {device}")
    
    # Create plot directories
    os.makedirs("plots", exist_ok=True)
    configure_plots_style()
    
    data_dir = "E:/ALI/kaggle_3m"
    
    # Load Datasets
    train_dataset, val_dataset, test_dataset = load_dataset(data_dir, quick_mode=args.quick)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    epochs = 2 if args.quick else args.epochs
    
    # ------------------------------------------
    # Step 1: Train Attention U-Net
    # ------------------------------------------
    unet = AttentionUNet().to(device)
    unet_history = train_unet(unet, train_loader, val_loader, epochs=epochs, device=device)
    plot_unet_results(unet_history, save_dir="plots")
    
    # ------------------------------------------
    # Visual Quality Gate Check
    # ------------------------------------------
    visual_quality_gate(unet, test_dataset, device)
    
    # ------------------------------------------
    # Step 2: Generate Segmented Cutouts
    # ------------------------------------------
    # For System B, the input to Classifier B is the Segmented Cutout.
    # To optimize pipeline memory during training, we create a dynamic cutout loader
    # where images are multiplied by U-Net's predicted masks in memory.
    
    class SegmentedCutoutDataset(Dataset):
        def __init__(self, base_dataset, unet_model, device_model):
            self.base_dataset = base_dataset
            self.unet = unet_model
            self.device = device_model
            
            # Store predicted masks to save computation
            self.unet.eval()
            self.cutout_images = []
            self.labels = []
            self.pids = []
            
            print("Generating segmented tumor cutouts for Classifier B...")
            with torch.no_grad():
                for idx in tqdm(range(len(base_dataset)), desc="Generating Cutouts"):
                    img_tensor, mask_tensor, label, pid = base_dataset[idx]
                    
                    # Run U-Net prediction
                    inputs = img_tensor.unsqueeze(0).to(self.device)
                    pred_mask = self.unet(inputs).squeeze(0).cpu()
                    pred_mask_binary = (pred_mask > 0.5).float()
                    
                    # Apply mask as a hard spatial filter
                    cutout = img_tensor * pred_mask_binary
                    
                    self.cutout_images.append(cutout)
                    self.labels.append(label)
                    self.pids.append(pid)
            
            # Free CUDA cache
            torch.cuda.empty_cache()
                    
        def __len__(self):
            return len(self.base_dataset)
            
        def __getitem__(self, idx):
            return self.cutout_images[idx], self.base_dataset[idx][1], self.labels[idx], self.pids[idx]
            
    train_cutout_dataset = SegmentedCutoutDataset(train_dataset, unet, device)
    val_cutout_dataset = SegmentedCutoutDataset(val_dataset, unet, device)
    test_cutout_dataset = SegmentedCutoutDataset(test_dataset, unet, device)
    
    train_cutout_loader = DataLoader(train_cutout_dataset, batch_size=args.batch_size, shuffle=True)
    val_cutout_loader = DataLoader(val_cutout_dataset, batch_size=args.batch_size, shuffle=False)
    test_cutout_loader = DataLoader(test_cutout_dataset, batch_size=args.batch_size, shuffle=False)
    
    # ------------------------------------------
    # Step 3: Train Classifier A (Raw Full Slice)
    # ------------------------------------------
    classifier_a = SelfAttentionCNN().to(device)
    history_a = train_classifier(classifier_a, train_loader, val_loader, epochs=epochs, device=device, model_name="Classifier A")
    
    # ------------------------------------------
    # Step 4: Train Classifier B (Tumor Cutout)
    # ------------------------------------------
    classifier_b = SelfAttentionCNN().to(device)
    history_b = train_classifier(classifier_b, train_cutout_loader, val_cutout_loader, epochs=epochs, device=device, model_name="Classifier B")
    
    plot_classifiers_comparison(history_a, history_b, save_dir="plots")
    
    # ------------------------------------------
    # Step 5: End-to-End Evaluation & Statistical Testing
    # ------------------------------------------
    print("\n--- Running Final Evaluation on Test Set ---")
    classifier_a.eval()
    classifier_b.eval()
    unet.eval()
    
    y_true_list = []
    y_pred_a_list = []
    y_pred_b_list = []
    
    # Track Dice of U-Net
    test_dice_list = []
    test_iou_list = []
    
    with torch.no_grad():
        for i in range(len(test_dataset)):
            img_tensor, mask_tensor, label, _ = test_dataset[i]
            y_true_list.append(label.item())
            
            # Predict System A
            inp_a = img_tensor.unsqueeze(0).to(device)
            out_a = classifier_a(inp_a)
            prob_a = torch.sigmoid(out_a).item()
            y_pred_a_list.append(1.0 if prob_a > 0.5 else 0.0)
            
            # Predict U-Net and apply cutout for System B
            pred_mask = unet(inp_a).squeeze(0).cpu()
            pred_mask_binary = (pred_mask > 0.5).float()
            
            # Compute segmentation metrics (correctly handling empty masks)
            inter = (pred_mask_binary * mask_tensor).sum().item()
            union = pred_mask_binary.sum().item() + mask_tensor.sum().item() - inter
            
            p_sum = pred_mask_binary.sum().item()
            m_sum = mask_tensor.sum().item()
            
            if m_sum == 0 and p_sum == 0:
                dice = 1.0
                iou = 1.0
            elif m_sum == 0 and p_sum > 0:
                dice = 0.0
                iou = 0.0
            else:
                dice = (2.0 * inter) / (p_sum + m_sum + 1e-7)
                iou = inter / (union + 1e-7)
                
            test_dice_list.append(dice)
            test_iou_list.append(iou)
            
            # Predict System B
            cutout_b = (img_tensor * pred_mask_binary).unsqueeze(0).to(device)
            out_b = classifier_b(cutout_b)
            prob_b = torch.sigmoid(out_b).item()
            y_pred_b_list.append(1.0 if prob_b > 0.5 else 0.0)
            
    # NumPy Conversion
    y_true = np.array(y_true_list)
    y_pred_a = np.array(y_pred_a_list)
    y_pred_b = np.array(y_pred_b_list)
    
    # Metrics computations
    acc_a = accuracy_score(y_true, y_pred_a)
    sens_a = recall_score(y_true, y_pred_a)
    spec_a = recall_score(y_true, y_pred_a, pos_label=0) # Specificity is recall of negative class
    f1_a = f1_score(y_true, y_pred_a)
    auc_a = roc_auc_score(y_true, y_pred_a)
    
    acc_b = accuracy_score(y_true, y_pred_b)
    sens_b = recall_score(y_true, y_pred_b)
    spec_b = recall_score(y_true, y_pred_b, pos_label=0)
    f1_b = f1_score(y_true, y_pred_b)
    auc_b = roc_auc_score(y_true, y_pred_b)
    
    mean_dice = np.mean(test_dice_list)
    mean_iou = np.mean(test_iou_list)
    
    # Statistical Tests
    m_stat, m_pval, b, c = run_mcnemars_test(y_true, y_pred_a, y_pred_b)
    ci_a_low, ci_a_high = bootstrap_ci(y_true, y_pred_a)
    ci_b_low, ci_b_high = bootstrap_ci(y_true, y_pred_b)
    
    csv_path = os.path.join(data_dir, "data.csv")
    sys_p, grade_p, gender_p, df_anova = run_anova_analysis(test_loader, y_pred_a, y_pred_b, csv_path)
    
    plot_confusion_matrices(y_true, y_pred_a, y_pred_b, save_dir="plots")
    plot_anova_findings(df_anova, save_dir="plots")
    
    print("\n==========================================")
    print("FINAL SUMMARY REPORT")
    print("==========================================")
    print(f"U-Net Mean Dice: {mean_dice:.4f} | IoU: {mean_iou:.4f}")
    print(f"System A Accuracy: {acc_a:.4f} (95% CI: [{ci_a_low:.4f}, {ci_a_high:.4f}])")
    print(f"System B Accuracy: {acc_b:.4f} (95% CI: [{ci_b_low:.4f}, {ci_b_high:.4f}])")
    print(f"McNemar's p-value: {m_pval:.6f} (Contingency: B/Incorrect={b}, C/Correct={c})")
    print(f"ANOVA p-values | System: {sys_p:.4f} | Grade: {grade_p:.4f} | Gender: {gender_p:.4f}")
    
    # Compile Metrics Dictionary
    metrics_data = {
        'unet_dice': mean_dice,
        'unet_iou': mean_iou,
        'sys_a_accuracy': acc_a,
        'sys_a_sensitivity': sens_a,
        'sys_a_specificity': spec_a,
        'sys_a_f1': f1_a,
        'sys_a_auc': auc_a,
        'sys_b_accuracy': acc_b,
        'sys_b_sensitivity': sens_b,
        'sys_b_specificity': spec_b,
        'sys_b_f1': f1_b,
        'sys_b_auc': auc_b,
        'mcnemar_p': m_pval,
        'stat_significant': 'Yes' if m_pval < 0.05 else 'No',
        'anova_gender_p': gender_p,
        'anova_grade_p': grade_p
    }
    
    # Generate Plots paths
    plot_paths = {
        'U-Net Training Progress': 'plots/unet_training_history.png',
        'Classifiers Acc & Loss Progress': 'plots/classifiers_training_history.png',
        'Confusion Matrices': 'plots/classifiers_confusion_matrices.png',
        'ANOVA Grade Interactions': 'plots/anova_grade_interaction.png'
    }
    
    # ------------------------------------------
    # Step 6: Generate DeepSeek PDF Clinical Report
    # ------------------------------------------
    print("\nCalling DeepSeek API to construct clinical research report...")
    api_key = os.getenv("DEEPSEEK_API_KEY")
    try:
        report_text = get_deepseek_clinical_report(metrics_data, api_key)
        pdf_path = "E:/ALI/LGG_Clinical_Audit_Report.pdf"
        build_pdf_report(report_text, metrics_data, plot_paths, pdf_path)
    except Exception as e:
        print(f"Skipped PDF Report compile due to LLM endpoint issue: {e}")


if __name__ == "__main__":
    main()
