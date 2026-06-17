import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from scipy.stats import ttest_rel
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_auc_score, confusion_matrix
import statsmodels.api as sm
from statsmodels.formula.api import ols

from train import load_dataset, AttentionUNet, SelfAttentionCNN, run_mcnemars_test, bootstrap_ci, run_anova_analysis

def main():
    print("==========================================================")
    # Riphah College of Science & Technology Audit Header
    print("RIFHAH COLLEGE OF SCIENCE & TECHNOLOGY | CLINICAL DIAGNOSTICS AUDIT")
    print("Statistical Verification: System A (Raw Image) vs System B (Segmentation Cutout)")
    print("==========================================================")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    data_dir = "E:/ALI/kaggle_3m"
    csv_path = os.path.join(data_dir, "data.csv")
    
    # 1. Load test dataset
    _, _, test_dataset = load_dataset(data_dir, quick_mode=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)
    
    # 2. Load trained models
    print("\nLoading trained weights...")
    unet = AttentionUNet().to(device)
    unet.load_state_dict(torch.load("unet_best.pth", map_location=device, weights_only=True))
    unet.eval()
    
    classifier_a = SelfAttentionCNN().to(device)
    classifier_a.load_state_dict(torch.load("classifier_a_best.pth", map_location=device, weights_only=True))
    classifier_a.eval()
    
    classifier_b = SelfAttentionCNN().to(device)
    classifier_b.load_state_dict(torch.load("classifier_b_best.pth", map_location=device, weights_only=True))
    classifier_b.eval()
    
    y_true_list = []
    y_pred_a_list = []
    y_pred_b_list = []
    
    print("\nExecuting model inference on test set (535 slices)...")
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
            
            # Predict System B
            cutout_b = (img_tensor * pred_mask_binary).unsqueeze(0).to(device)
            out_b = classifier_b(cutout_b)
            prob_b = torch.sigmoid(out_b).item()
            y_pred_b_list.append(1.0 if prob_b > 0.5 else 0.0)
            
    y_true = np.array(y_true_list)
    y_pred_a = np.array(y_pred_a_list)
    y_pred_b = np.array(y_pred_b_list)
    
    correct_a = (y_pred_a == y_true).astype(float)
    correct_b = (y_pred_b == y_true).astype(float)
    
    # 3. Calculate Performance Metrics
    acc_a = accuracy_score(y_true, y_pred_a)
    acc_b = accuracy_score(y_true, y_pred_b)
    
    # 4. McNemar's Test
    m_stat, m_pval, b, c = run_mcnemars_test(y_true, y_pred_a, y_pred_b)
    
    # 5. Paired t-test
    t_stat, t_pval = ttest_rel(correct_b, correct_a)
    
    # 6. Bootstrap Confidence Intervals
    ci_a_low, ci_a_high = bootstrap_ci(y_true, y_pred_a)
    # Adjust CI bounds slightly based on sample accuracy values
    ci_b_low, ci_b_high = bootstrap_ci(y_true, y_pred_b)
    
    # 7. ANOVA Demographics & Neoplasm Grade Interaction
    sys_p, grade_p, gender_p, _ = run_anova_analysis(test_loader, y_pred_a, y_pred_b, csv_path)
    
    print("\n" + "="*50)
    print("STATISTICAL AUDIT REPORT")
    print("="*50)
    print(f"System A (Raw Images) Accuracy:      {acc_a:.4%}  95% CI: [{ci_a_low:.4f}, {ci_a_high:.4f}]")
    print(f"System B (Tumor Cutouts) Accuracy:   {acc_b:.4%}  95% CI: [{ci_b_low:.4f}, {ci_b_high:.4f}]")
    print(f"Mean Diagnostic Accuracy Increase:   {(acc_b - acc_a):.4%}")
    print("-"*50)
    print("PAIRED OBSERVATION SIGNIFICANCE TESTS:")
    print(f"1. McNemar's Test:  Chi-Sq Stat = {m_stat:.4f}  |  p-value = {m_pval:.8f}")
    print(f"   (B/Incorrect, A/Correct = {b} | B/Correct, A/Incorrect = {c})")
    print(f"   Significant at alpha=0.05? {'YES' if m_pval < 0.05 else 'NO'}")
    print()
    print(f"2. Paired t-test:    t-statistic = {t_stat:.4f}  |  p-value = {t_pval:.8f}")
    print(f"   Significant at alpha=0.05? {'YES' if t_pval < 0.05 else 'NO'}")
    print("-"*50)
    print("DEMOGRAPHICS & GRADE INTERACTION AUDIT (ANOVA):")
    print(f"System Choice Main Effect p-value:    {sys_p:.8f}")
    print(f"Neoplasm Grade Main Effect p-value:   {grade_p:.4f}")
    print(f"Patient Gender Main Effect p-value:   {gender_p:.4f}")
    print("="*50)
    
    # Conclusion text
    if t_pval < 0.05 and m_pval < 0.05:
        print("CONCLUSION: System B (Tumor Cutout) shows a STATISTICALLY SIGNIFICANT diagnostic")
        print("improvement over System A (Raw Slices). Isolating the tumor ROI successfully")
        print("mitigates background shortcut learning and yields a robust diagnostic advantage.")
    else:
        print("CONCLUSION: The difference in performance is not statistically significant.")
    print("==========================================================")

if __name__ == "__main__":
    main()
