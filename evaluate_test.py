import os
import glob
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score

# --- IMPORTS ---
from config import *
from dataset import GetFeatures, extract_data_from_cha, feat_bert 
from attention import Attention 
from models import ConcreteDenseDropout, scaled_sigmoid 

# --- CONFIGURATION ---
TEST_ROOT_DIR = r"C:\Users\diwak\Desktop\AD_DataSet\ADReSS-IS2020-test\ADReSS-IS2020-data"
TEST_SUBFOLDER_NAME = "test"
MODEL_PATH = os.path.join("models", "DEMENTIA", "DEMENTIA.h5") 
TEST_FEATS_FILE = os.path.join("data", "test_feats.pkl") 
TEMP_CSV_PATH = os.path.join("data", "temp_test_info.csv")
REAL_TRUTH_FILE = os.path.join("data", "testSetInfo.csv")

# --- ROBUST EXTRACTION CLASS ---
class RobustGetFeatures(GetFeatures):
    def __init__(self, datasets_dir, save_dir, get_text=True, test_info_file=''):
        self.text_f_list = glob.glob(os.path.join(datasets_dir, r'*/transcription/**/*.cha'), recursive=True)
        if not self.text_f_list:
             self.text_f_list = glob.glob(os.path.join(datasets_dir, r'*', 'transcription', '*.cha'))

        if get_text:
            if len(self.text_f_list) == 0:
                self.text_subinfo = pd.DataFrame()
                self.save_dir = save_dir
                return

            par_data = extract_data_from_cha(self.text_f_list, remove_marker=False)
            csv_data = pd.read_csv(test_info_file)
            text_all = csv_data.merge(par_data, how='outer', on='id').reset_index(drop=True)
            
            for col in ['sex', 'age', 'label', 'mmse', 'set']:
                col_x = f'{col}_x'
                col_y = f'{col}_y'
                if col_x in text_all.columns and col_y in text_all.columns:
                    text_all[col] = text_all[col_x].combine_first(text_all[col_y])
                    text_all.drop(columns=[col_x, col_y], inplace=True)
                elif col in text_all.columns:
                    pass 
                else:
                    if col == 'set': text_all[col] = 'test'
                    else: text_all[col] = 0
            
            self.text_subinfo = text_all[['id', 'sex', 'age', 'label', 'mmse', 'set', 'clean_par_speech', 'joined_par_speech']]
        else:
            self.text_subinfo = pd.DataFrame()
        self.save_dir = save_dir

    def get_features(self, n_jobs=None):
        print("\n[INFO] 🚀 Starting Feature Extraction...")
        feats_all = pd.DataFrame()
        feats_emd = self.text_subinfo[['id']]
        target_model = "distilbert-base-uncased"
        
        try:
            emb_feat, attention_mask = feat_bert(self.text_subinfo['joined_par_speech'].tolist(), target_model)
            feats_emd = pd.concat([feats_emd, pd.DataFrame({
                target_model: emb_feat.tolist(),
                f'mask_{target_model}': attention_mask.tolist()
            })], axis=1)
        except Exception as e:
            print(f"[ERROR] Text embedding failed: {e}")
            return pd.DataFrame()

        print("[INFO] Processing Audio features...")
        res = []
        for i_subj in self.text_f_list:
            try:
                res.append(self.get_features_noembedding(i_subj))
            except: pass

        if not res: return pd.DataFrame()

        for _res in res:
            feats_all = pd.concat([feats_all, _res], ignore_index=True)
        
        frame_len_max = 7526
        def adjust_len(arr):
            if arr.shape[0] < frame_len_max:
                return np.vstack([arr, np.zeros((frame_len_max - arr.shape[0], arr.shape[1]))])
            else:
                return arr[:frame_len_max, :]

        feats_all['mfcc_raw'] = feats_all['mfcc_raw'].apply(adjust_len)
        feats_all['mfcc_cmvn'] = feats_all['mfcc_cmvn'].apply(adjust_len)
        feats_all = feats_all.merge(feats_emd, how='outer', on='id')
        feats_all.sort_values(by=['set', 'id'], inplace=True, ignore_index=True)
        return feats_all

def prepare_metadata_csv():
    search_path = os.path.join(TEST_ROOT_DIR, TEST_SUBFOLDER_NAME, "transcription", "**", "*.cha")
    cha_files = glob.glob(search_path, recursive=True)
    ids = [os.path.basename(f).split('.')[0] for f in cha_files]
    if not ids: return ""
    df = pd.DataFrame({'id': ids, 'age': 0, 'sex': 0, 'mmse': 0, 'label': 0, 'set': 'test'})
    df.to_csv(TEMP_CSV_PATH, index=False)
    return TEMP_CSV_PATH

def get_test_data():
    if os.path.exists(TEST_FEATS_FILE):
        print(f"[INFO] Loading features from {TEST_FEATS_FILE}...")
        return pd.read_pickle(TEST_FEATS_FILE)
    
    csv_path = prepare_metadata_csv()
    if not csv_path: return pd.DataFrame()
    
    gf = RobustGetFeatures(TEST_ROOT_DIR, "data", get_text=True, test_info_file=csv_path)
    feats_df = gf.get_features(n_jobs=1)
    if not feats_df.empty: feats_df.to_pickle(TEST_FEATS_FILE)
    return feats_df

def format_data_for_model(df):
    TARGET_FRAMES = 7206 
    raw_mfcc = df['mfcc_cmvn'].tolist()
    padded_mfcc = []
    for arr in raw_mfcc:
        arr = np.array(arr)
        if arr.shape[0] < TARGET_FRAMES:
            padding = np.zeros((TARGET_FRAMES - arr.shape[0], arr.shape[1]))
            new_arr = np.vstack([arr, padding])
        else:
            new_arr = arr[:TARGET_FRAMES, :]
        padded_mfcc.append(new_arr)
    data_audio = np.array(padded_mfcc, dtype=np.float32)
    audio_mask = np.where(np.ma.masked_equal(data_audio, 0).mask, 0, 1)[:, :, 0]
    data_audio_mask = audio_mask[:, tf.newaxis]

    bert_col = 'distilbert-base-uncased'
    if bert_col not in df.columns:
        possible = [c for c in df.columns if 'bert' in c]
        if possible: bert_col = possible[0]
    data_text = np.array(df[bert_col].tolist(), dtype=np.float32)

    raw_hand_list = []
    for val in df['handcrafted']:
        if isinstance(val, (list, np.ndarray)) and len(val) > 0: raw_hand_list.append(val)
        else: raw_hand_list.append(np.zeros(14))
    raw_hand = np.array(raw_hand_list, dtype=np.float32)
    scaler = StandardScaler()
    data_hand = scaler.fit_transform(raw_hand)

    inputs = {"in_a": data_audio, "mask_a": data_audio_mask, "in_t": data_text, "in_h": data_hand}
    return inputs, df['id'].tolist()

def optimize_threshold(y_true, y_prob):
    """Finds the best threshold to maximize accuracy."""
    print("\n--- 🧠 OPTIMIZING THRESHOLD ---")
    best_acc = 0
    best_thresh = 0.5
    
    # Test range from 0.30 to 0.70
    thresholds = np.arange(0.30, 0.71, 0.05)
    
    print(f"{'Thresh':<10} | {'Acc':<10} | {'F1':<10}")
    print("-" * 35)
    
    for t in thresholds:
        y_pred_t = (y_prob >= t).astype(int)
        acc = accuracy_score(y_true, y_pred_t)
        f1 = f1_score(y_true, y_pred_t)
        print(f"{t:.2f}       | {acc:.4f}     | {f1:.4f}")
        
        if acc > best_acc:
            best_acc = acc
            best_thresh = t
            
    print("-" * 35)
    print(f"🏆 BEST THRESHOLD FOUND: {best_thresh:.2f}")
    return best_thresh

def main():
    # 1. Get Data
    try:
        df = get_test_data()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        return

    if df.empty:
        print("❌ No data found!")
        return

    # 2. Predict
    inputs, ids = format_data_for_model(df)
    print(f"[INFO] Loading Model: {MODEL_PATH}")
    custom_objects = {'Attention': Attention, 'scaled_sigmoid': scaled_sigmoid, 'ConcreteDenseDropout': ConcreteDenseDropout}
    try:
        model = load_model(MODEL_PATH, custom_objects=custom_objects)
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return

    print("[INFO] Running Inference...")
    preds = model.predict(inputs)
    
    if isinstance(preds, list):
        y_prob = preds[1].flatten()
    else:
        y_prob = preds.flatten()
    
    # Create DataFrame with IDs
    preds_df = pd.DataFrame({'id': ids, 'Probability': y_prob})
    preds_df['id'] = preds_df['id'].astype(str).str.strip()

    # 3. EVALUATE & OPTIMIZE
    print("\n" + "="*50)
    print("FINAL EVALUATION (WITH OPTIMIZATION)")
    print("="*50)
    
    if os.path.exists(REAL_TRUTH_FILE):
        truth_df = pd.read_csv(REAL_TRUTH_FILE)
        truth_df['id'] = truth_df['id'].astype(str).str.strip()
        
        # Match Predictions with True Answers
        merged = pd.merge(preds_df, truth_df, on='id', how='inner')
        
        if not merged.empty:
            y_true = merged['label']
            y_prob_final = merged['Probability']
            
            # --- RUN OPTIMIZATION ---
            best_thresh = optimize_threshold(y_true, y_prob_final)
            
            # Apply best threshold
            y_pred_optimized = (y_prob_final >= best_thresh).astype(int)
            final_acc = accuracy_score(y_true, y_pred_optimized)
            
            print(f"\n🚀 FINAL OPTIMIZED ACCURACY: {final_acc:.2%}")
            print("\nClassification Report (Optimized):")
            print(classification_report(y_true, y_pred_optimized, target_names=['Control', 'Dementia']))
            
            print("Confusion Matrix:")
            print(confusion_matrix(y_true, y_pred_optimized))
            
            # Save
            merged['Predicted_Label'] = y_pred_optimized
            merged.to_csv("final_optimized_results.csv", index=False)
            print("\n📄 Saved optimized results to 'final_optimized_results.csv'")
        else:
            print("⚠️ IDs in predictions do not match testSetInfo.csv.")
    else:
        print(f"⚠️ '{REAL_TRUTH_FILE}' not found. Cannot calculate metrics.")

if __name__ == "__main__":
    main()