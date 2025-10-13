import os
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import load_model
import librosa
import parselmouth
from speechpy.processing import cmvn
from sklearn.preprocessing import StandardScaler
from transformers import TFDistilBertModel, DistilBertTokenizer
import warnings
import regex as re

# Suppress warnings for a cleaner output
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.get_logger().setLevel('ERROR')

# Custom objects needed to load the trained model
from models import Attention, scaled_sigmoid
from concretedropout.tensorflow import ConcreteDenseDropout

# --- IMPORTANT: CONFIGURE YOUR FILES HERE ---
# 1. Point this to your new audio file you want to test
NEW_AUDIO_FILE = r'C:\Users\diwak\Desktop\AD_DataSet\ADReSS-IS2020-test\ADReSS-IS2020-data\test\Full_wave_enhanced_audio\S194.wav'
NEW_TEXT_FILE = r'C:\Users\diwak\Desktop\AD_DataSet\ADReSS-IS2020-test\ADReSS-IS2020-data\test\transcription\S194.cha'
MODEL_FILE = r'models/DEMENTIA/DEMENTIA.h5'
# --- END OF CONFIGURATION ---


# We need to reuse the exact feature extraction functions from dataset.py
# I've copied the necessary ones here to make this script self-contained.

def extract_text_from_cha(cha_file):
    """Simplified function to get just the participant's speech."""
    with open(cha_file, encoding='UTF-8') as f:
        lines = f.readlines()
    par_speech_lines = []
    is_par_speech = False
    full_speech = ""
    for line in lines:
        if line.startswith('*PAR:'):
            full_speech = line.strip().replace('*PAR:\t', '')
            is_par_speech = True
        elif is_par_speech and not (line.startswith('%') or line.startswith('@') or line.startswith('*')):
            full_speech += " " + line.strip()
        elif is_par_speech and (line.startswith('%') or line.startswith('@') or line.startswith('*')):
            par_speech_lines.append(full_speech)
            is_par_speech = False
    if is_par_speech:
         par_speech_lines.append(full_speech)
    
    joined_speech = ' '.join(par_speech_lines)
    # Clean the text just like in dataset.py
    cleaned_speech = re.sub(r'\[.*?\]', '', joined_speech) # remove artifacts like [*]
    cleaned_speech = re.sub(r'\(\S*?\)', '', cleaned_speech) # remove artifacts like (..)
    return cleaned_speech

def feat_mfcc(input_f_audio):
    """Calculates MFCC features from an audio file."""
    y, sr = librosa.load(input_f_audio, sr=None)
    sound = parselmouth.Sound(y, sampling_frequency=sr)
    mfcc_obj = sound.to_mfcc(number_of_coefficients=12)
    mfcc_f = mfcc_obj.to_array().T
    mfcc_f_cmvn = cmvn(mfcc_f, variance_normalization=True)
    mfcc_delta1_cmvn = librosa.feature.delta(mfcc_f_cmvn)
    mfcc_delta2_cmvn = librosa.feature.delta(mfcc_f_cmvn, order=2)
    mfcc_cmvn = np.hstack((mfcc_f_cmvn, mfcc_delta1_cmvn, mfcc_delta2_cmvn))
    return mfcc_cmvn.astype(np.float32)

def feat_bert(input_text):
    """Calculates DistilBERT features from text."""
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    model = TFDistilBertModel.from_pretrained('distilbert-base-uncased')
    encoded_input = tokenizer([input_text], max_length=512, padding='max_length', truncation=True, return_tensors='tf')
    last_hidden_states = model(encoded_input)[0]
    features = last_hidden_states[:, 1:-1, :].numpy()
    return features.astype(np.float32)

# We need a placeholder for the handcrafted features. Since they are complex
# and rely on many other functions, we will use a dummy array of the correct shape.
def feat_handcrafted_dummy():
    """Generates a dummy array for the 14 handcrafted features."""
    return np.zeros(14, dtype=np.float32)

def preprocess_data(audio_file, text_file):
    """Processes new data to match the model's expected format."""
    # 1. Extract features
    text = extract_text_from_cha(text_file)
    mfcc_features = feat_mfcc(audio_file)
    bert_features = feat_bert(text)
    handcrafted_features = feat_handcrafted_dummy()

    # 2. Preprocess features to match training conditions
    # Pad/Truncate MFCCs
    frame_len_max = 7206 # This value is from dataset.py
    if mfcc_features.shape[0] < frame_len_max:
        mfcc_padded = np.vstack([mfcc_features, np.zeros((frame_len_max - mfcc_features.shape[0], mfcc_features.shape[1]), dtype=np.float32)])
    else:
        mfcc_padded = mfcc_features[:frame_len_max, :]

    # Scale handcrafted features using the *original training data's* scaler
    training_data = pd.read_pickle('data/feats.pkl')
    # Filter out any NaN rows that might exist in the handcrafted column
    valid_handcrafted_data = training_data.dropna(subset=['handcrafted'])
    ss_hand = StandardScaler()
    ss_hand.fit(np.array(valid_handcrafted_data['handcrafted'].tolist()))
    handcrafted_scaled = ss_hand.transform(handcrafted_features.reshape(1, -1))

    # 3. Reshape for the model (add a 'batch' dimension of 1)
    mfcc_final = np.expand_dims(mfcc_padded, axis=0)
    bert_final = bert_features # Already has batch dimension from tokenizer
    handcrafted_final = handcrafted_scaled # Already has batch dimension from reshape

    # Create the input dictionary for the model
    model_inputs = {
        "in_a": mfcc_final,
        "mask_a": np.ones((1, 1, frame_len_max), dtype=np.float32), # Simplified mask for a single prediction
        "in_t": bert_final,
        "in_h": handcrafted_final
    }
    return model_inputs

# Main execution
if __name__ == "__main__":
    print("--- Loading Trained Model ---")
    model = load_model(MODEL_FILE, custom_objects={'Attention': Attention, 'scaled_sigmoid': scaled_sigmoid, 'ConcreteDenseDropout': ConcreteDenseDropout})
    print("Model loaded successfully.")
    
    print("\n--- Processing New Data File ---")
    new_data_inputs = preprocess_data(NEW_AUDIO_FILE, NEW_TEXT_FILE)
    print("Data processed successfully.")
    
    print("\n--- Making Prediction ---")
    prediction = model.predict(new_data_inputs)
    
    # The model has two outputs: MMSE score (regression) and AD probability (classification)
    mmse_prediction = prediction[0][0][0]
    ad_probability = prediction[1][0][0]
    
    print("\n" + "="*20 + " RESULT " + "="*20)
    print(f"  Predicted MMSE Score: {mmse_prediction:.2f}")
    if ad_probability > 0.5:
        print(f"  Prediction: Alzheimer's Disease (Probability: {ad_probability*100:.2f}%)")
    else:
        print(f"  Prediction: Healthy Control (Probability: {(1 - ad_probability)*100:.2f}%)")
    print("="*48)