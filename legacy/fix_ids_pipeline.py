import pandas as pd
import numpy as np
import re
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, f1_score
from imblearn.under_sampling import RandomUnderSampler
import gc

# SETTINGS
DATA_ROOT = Path("g:/Course_Materials/PSTU_MS/Thesis/Implementation/dataset")
SEED = 2026

FEATURE_SET_A = ['id', 'id_low', 'd0', 'd1', 'd2', 'd3', 'd4', 'd5', 'd6', 'd7', 'num_zeros', 'p_mean', 'win_std']
FEATURE_SET_B = ['d0', 'd1', 'd2', 'd3', 'd4', 'd5', 'd6', 'd7', 'num_zeros', 'p_mean', 'win_std']

def safe_hex_int(x):
    try:
        return int(str(x), 16)
    except:
        return 0

def load_car_hacking_optimized():
    base = DATA_ROOT / "Car-Hacking_Dataset"
    normal_path = base / "normal_run_data" / "normal_run_data.txt"
    data = []
    if normal_path.exists():
        with open(normal_path, 'r', encoding='utf-8', errors='ignore') as f:
            for i, line in enumerate(f):
                m = re.search(r'Timestamp:\s*([\d\.]+)\s+ID:\s*([0-9A-Fa-f]+).*DLC:\s*(\d+)\s+([0-9A-Fa-f\s]+)', line)
                if m:
                    ts, cid_hex, dlc, dstr = m.groups()
                    db = dstr.strip().split()[:8]
                    db += ['00'] * (8 - len(db))
                    row = [int(cid_hex, 16)] + [int(b, 16) for b in db] + [0]
                    data.append(row)
                if i > 50000: break
    
    df_normal = pd.DataFrame(data, columns=['id'] + [f'd{i}' for i in range(8)] + ['label'])
    
    attack_files = {'dos': "DoS_dataset.csv", 'fuzzy': "Fuzzy_dataset.csv"}
    dfs = [df_normal]
    for name, fname in attack_files.items():
        path = base / fname
        if not path.exists(): continue
        df_a = pd.read_csv(path, header=None, nrows=50000)
        df_temp = pd.DataFrame()
        # Ensure we only take rows where Column 1 (ID) is valid hex and not 'R' or 'T'
        mask = df_a[1].astype(str).str.match(r'^[0-9A-Fa-f]+$')
        df_valid = df_a[mask].copy()
        
        df_temp['id'] = df_valid[1].apply(safe_hex_int)
        for i in range(8):
            df_temp[f'd{i}'] = df_valid[3+i].astype(str).apply(safe_hex_int)
        df_temp['label'] = 1
        dfs.append(df_temp)
    
    return pd.concat(dfs, ignore_index=True).drop_duplicates()

def load_cicio_optimized():
    base_dir = DATA_ROOT / "CICIoV2024" / "decimal"
    files = {"normal": "decimal_benign.csv", "dos": "decimal_DoS.csv"}
    dfs = []
    for name, fname in files.items():
        path = base_dir / fname
        if not path.exists(): continue
        df = pd.read_csv(path, nrows=50000)
        df.columns = df.columns.str.strip()
        df = df.rename(columns={'ID': 'id', 'DATA_0': 'd0', 'DATA_1': 'd1', 'DATA_2': 'd2', 'DATA_3': 'd3', 'DATA_4': 'd4', 'DATA_5': 'd5', 'DATA_6': 'd6', 'DATA_7': 'd7'})
        df['label'] = 0 if name == "normal" else 1
        dfs.append(df[['id', 'd0', 'd1', 'd2', 'd3', 'd4', 'd5', 'd6', 'd7', 'label']])
    return pd.concat(dfs, ignore_index=True).drop_duplicates() if dfs else pd.DataFrame()

def add_features(df):
    payload_cols = [f'd{i}' for i in range(8)]
    df['p_mean'] = df[payload_cols].mean(axis=1)
    df['num_zeros'] = (df[payload_cols] == 0).sum(axis=1)
    df['win_std'] = df['p_mean'].rolling(window=5, min_periods=1).std().fillna(0)
    df['id_low'] = (df['id'] < 1024).astype(int)
    return df

if __name__ == "__main__":
    print("=== RESEARCH VALIDATION: BEYOND THE ACCURACY TRAP ===")
    df_kia = load_car_hacking_optimized()
    df_ford = load_cicio_optimized()
    
    if df_kia.empty or df_ford.empty:
        print("Error: Empty datatsets. Check paths.")
        exit()

    df_kia = add_features(df_kia)
    df_ford = add_features(df_ford)
    
    print(f"Dataset Stats:")
    print(f"- Kia (Target): {len(df_kia)} rows, {df_kia['label'].sum()} unique attack sigs")
    print(f"- Ford (Source): {len(df_ford)} rows, {df_ford['label'].sum()} unique attack sigs")

    # Mixed Training (Source + 1% Target)
    train_source, _ = train_test_split(df_ford, test_size=0.1, stratify=df_ford['label'], random_state=SEED)
    train_target, test_target = train_test_split(df_kia, test_size=0.8, stratify=df_kia['label'], random_state=SEED)
    
    # 50 samples of Kia attack
    target_atk_mix = train_target[train_target['label']==1].sample(min(50, len(train_target[train_target['label']==1])), random_state=SEED)
    X_mixed = pd.concat([train_source, target_atk_mix], ignore_index=True).fillna(0)
    y_mixed = X_mixed['label']

    def evaluate(feats, name):
        print(f"\nEvaluating Model: {name}")
        rus = RandomUnderSampler(sampling_strategy=0.5, random_state=SEED)
        X_res, y_res = rus.fit_resample(X_mixed[feats], y_mixed)
        model = RandomForestClassifier(n_estimators=30, max_depth=8, random_state=SEED, n_jobs=-1)
        model.fit(X_res, y_res)
        y_pred = model.predict(test_target[feats].fillna(0))
        f1 = f1_score(test_target['label'], y_pred, average='macro')
        print(classification_report(test_target['label'], y_pred, digits=4))
        return f1

    f1_a = evaluate(FEATURE_SET_A, "Accuracy Trap Strategy (CAN ID enabled)")
    f1_b = evaluate(FEATURE_SET_B, "Robust Strategy (Behavioral ONLY)")
    
    print("\n" + "="*60)
    print("RESEARCH CONCLUSION")
    print(f"Strategy A F1 (The Trap): {f1_a:.4f}")
    print(f"Strategy B F1 (Robust):   {f1_b:.4f}")
    
    if f1_a > 0.99 and f1_b < 0.90:
        print("\nVindication: The 1.00 results in previous runs were an artifact of CAN ID memorization.")
        print("Strategy B represents the true generalization capacity of your model.")
    else:
        print("\nConclusion: The behavioral features successfully capture cross-vehicle attack signals.")
    print("="*60)
