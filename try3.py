# import pickle
# import numpy as np
# import librosa
# from tensorflow.keras.models import load_model

# # ------------------ Step 1: Load Audio and Extract MFCC ------------------

# def extract_mfcc(audio_path, sr=16000, n_mfcc=13):
#     y, _ = librosa.load(audio_path, sr=sr)
#     mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
#     return mfccs.T  # Shape: (time_steps, 13)

# # ------------------ Step 2: Apply GMM Denoising ------------------

# def apply_gmm_denoising(mfccs, gmm_model):
#     # In real case, you'd use GMM to denoise or filter features
#     return mfccs  # Returning untouched MFCCs here, can modify based on GMM model

# # ------------------ Step 3: Enhance MFCC using CNN ------------------

# def enhance_features_with_cnn(mfccs, cnn_model):
#     if mfccs.ndim == 1:
#         raise ValueError("MFCC shape is invalid. It must be 2D (time_steps, features).")
#     mfccs = np.expand_dims(mfccs, axis=0)  # (1, time_steps, 13)
#     enhanced = cnn_model.predict(mfccs)
#     return enhanced[0]  # Remove batch dimension

# # ------------------ Step 4: Decode CNN Output to Text ------------------

# def decode_cnn_output(cnn_output, cnn_labels):
#     # Assuming CNN outputs are probabilities/logits for each label, 
#     # use argmax to predict the most likely class/label
#     predicted_labels = [cnn_labels[np.argmax(frame)] for frame in cnn_output]
#     return ''.join(predicted_labels)

# # ------------------ Step 5: Load Trained Models ------------------

# def load_trained_models(model_path):
#     with open(model_path, 'rb') as f:
#         models = pickle.load(f)
#     return models['gmm_model'], models['cnn_model'], models['cnn_labels']

# # ------------------ Step 6: Full Pipeline ------------------

# def run_pipeline(audio_path, model_path):
#     gmm_model, cnn_model, cnn_labels = load_trained_models(model_path)
#     mfcc = extract_mfcc(audio_path)
#     denoised = apply_gmm_denoising(mfcc, gmm_model)
#     enhanced = enhance_features_with_cnn(denoised, cnn_model)
    
#     # Decode CNN output into text
#     recognized_text = decode_cnn_output(enhanced, cnn_labels)
    
#     return recognized_text

# # ------------------ Main ------------------

# if __name__ == "__main__":
#     audio_path = "D:/final_yr_proj/grocery_audio_dataset/jeera.wav"  # Your test audio path
#     model_path = "trained_models.pkl"  # Path to your trained models
#     recognized_text = run_pipeline(audio_path, model_path)
    
#     print("Recognized Text:", recognized_text)

import pickle
import numpy as np
import librosa
import sounddevice as sd
from scipy.io.wavfile import write
from tensorflow.keras.models import load_model

# ------------------ Record Audio from Microphone ------------------

def record_audio(duration=3, fs=16000, filename="temp_input.wav"):
    print("Recording...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='int16')
    sd.wait()
    write(filename, fs, audio)
    print("Recording complete.")
    return filename

# ------------------ Step 1: Load Audio and Extract MFCC ------------------

def extract_mfcc(audio_path, sr=16000, n_mfcc=13):
    y, _ = librosa.load(audio_path, sr=sr)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return mfccs.T  # Shape: (time_steps, 13)

# ------------------ Step 2: Apply GMM Denoising ------------------

def apply_gmm_denoising(mfccs, gmm_model):
    return mfccs  # Or apply GMM-based cleaning here

# ------------------ Step 3: Enhance MFCC using CNN ------------------

def enhance_features_with_cnn(mfccs, cnn_model):
    mfccs = np.expand_dims(mfccs, axis=0)  # (1, time_steps, 13)
    enhanced = cnn_model.predict(mfccs, verbose=0)
    return enhanced[0]

# ------------------ Step 4: Decode CNN Output to Text ------------------

def decode_cnn_output(cnn_output, cnn_labels):
    predicted_labels = [cnn_labels[np.argmax(frame)] for frame in cnn_output]
    return ''.join(predicted_labels)

# ------------------ Step 5: Load Trained Models ------------------

def load_trained_models(model_path):
    with open(model_path, 'rb') as f:
        models = pickle.load(f)
    return models['gmm_model'], models['cnn_model'], models['cnn_labels']

# ------------------ Step 6: Full Pipeline ------------------

def run_pipeline(audio_path, model_path):
    gmm_model, cnn_model, cnn_labels = load_trained_models(model_path)
    mfcc = extract_mfcc(audio_path)
    denoised = apply_gmm_denoising(mfcc, gmm_model)
    enhanced = enhance_features_with_cnn(denoised, cnn_model)
    recognized_text = decode_cnn_output(enhanced, cnn_labels)
    return recognized_text

# ------------------ Main ------------------

if __name__ == "__main__":
    model_path = "trained_models.pkl"
    temp_audio = record_audio(duration=3)  # Record 3 seconds from mic
    recognized_text = run_pipeline(temp_audio, model_path)
    print("Recognized Text:", recognized_text)
