import librosa
import numpy as np

def extract_features_from_array(y, sr, n_mfcc=40):
    try:
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        mfccs_mean = np.mean(mfccs.T, axis=0)
        return mfccs_mean
    except Exception as e:
        print("Error extracting features from array:", e)
        return None

def extract_features(file_path, n_mfcc=40):
    try:
        y, sr = librosa.load(file_path, res_type='kaiser_fast', sr=None)
        return extract_features_from_array(y, sr, n_mfcc)
    except Exception as e:
        print(f"Error encountered while parsing file: {file_path}")
        print(e)
        return None