import numpy as np
import pickle
import sounddevice as sd
import scipy.io.wavfile as wav
import tempfile
import librosa
import os
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from tensorflow.keras.models import load_model
from utils.features import extract_features
from utils.features import extract_features_from_array

# Configurations
MODEL_PATH = "model/ser_model.h5"
ENCODER_PATH = "model/label_encoder.pkl"
SAMPLE_RATE = 22050
DURATION = 3  # seconds to record for real-time

def load_system():
    """Loads the trained model and label encoder."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        raise FileNotFoundError("Model or Encoder not found. Please run train.py first.")
        
    model = load_model(MODEL_PATH)
    with open(ENCODER_PATH, 'rb') as f:
        encoder = pickle.load(f)
    return model, encoder

def analyze_long_audio(file_path, model, encoder, chunk_duration=3.0):
    """
    Splits a long audio file into chunks and predicts emotion for each chunk.
    
    Args:
        file_path (str): Path to the long audio file.
        chunk_duration (float): Length of each chunk in seconds.
    """
    print(f"[INFO] Loading long audio file: {file_path}")
    y, sr = librosa.load(file_path, sr=None)
    
    # Calculate how many array elements make up one chunk
    chunk_samples = int(chunk_duration * sr)
    total_samples = len(y)
    
    timeline = []
    print(f"[INFO] Analyzing {total_samples/sr:.1f} seconds of audio in {chunk_duration}s chunks...")

    # Iterate through the array in steps of 'chunk_samples'
    for i in range(0, total_samples, chunk_samples):
        chunk = y[i:i+chunk_samples]
        
        # Skip the very last chunk if it's less than 1 second long
        if len(chunk) < sr: 
            continue
            
        features = extract_features_from_array(chunk, sr)
        
        if features is not None:
            features = np.expand_dims(features, axis=0)
            predictions = model.predict(features, verbose=0)
            predicted_class = np.argmax(predictions, axis=1)
            
            emotion = encoder.inverse_transform(predicted_class)[0]
            confidence = np.max(predictions) * 100
            
            start_time = i / sr
            end_time = (i + len(chunk)) / sr
            
            timeline.append({
                "start": start_time,
                "end": end_time,
                "emotion": emotion,
                "confidence": confidence
            })
            
            # Print in real-time as it processes
            print(f"[{start_time:05.1f}s - {end_time:05.1f}s] : {emotion.upper()} ({confidence:.1f}%)")
            
    return timeline


def plot_emotion_timeline(timeline):
    if not timeline:
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    
    unique_emotions = list(set(item['emotion'] for item in timeline))
    y_mapping = {emp: i for i, emp in enumerate(unique_emotions)}
    
    colors = list(mcolors.TABLEAU_COLORS.values())
    
    for item in timeline:
        y = y_mapping[item['emotion']]
        c = colors[y % len(colors)]
        alpha_val = max(0.2, item['confidence'] / 100.0)
        
        ax.hlines(y=y, xmin=item['start'], xmax=item['end'], 
                  linewidth=15, color=c, alpha=alpha_val)
    
    ax.set_yticks(range(len(unique_emotions)))
    ax.set_yticklabels(unique_emotions)
    ax.set_xlabel('Time (Seconds)')
    ax.set_title('Audio Emotion Timeline')
    ax.grid(axis='x', linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig('model/emotion_timeline.png')
    plt.show()

def predict_emotion(audio_file_path, model, encoder):
    """Predicts emotion from an audio file."""
    features = extract_features(audio_file_path)
    if features is None:
        return "Error extracting features"
        
    # Reshape for model input (1, 40)
    features = np.expand_dims(features, axis=0)
    
    # Predict
    predictions = model.predict(features, verbose=0)
    predicted_class = np.argmax(predictions, axis=1)
    
    # Decode label
    emotion = encoder.inverse_transform(predicted_class)[0]
    confidence = np.max(predictions) * 100
    
    return emotion, confidence

def predict_realtime(model, encoder):
    """Records audio from the microphone and predicts emotion."""
    print(f"\n[INFO] Recording for {DURATION} seconds... Speak now!")
    
    # Record audio
    recording = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='int16')
    sd.wait() # Wait until recording is finished
    print("[INFO] Recording finished. Processing...")
    
    # Save temporarily to use the same extraction pipeline
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, 'temp_recording.wav')
    wav.write(temp_path, SAMPLE_RATE, recording)
    
    # Predict
    emotion, confidence = predict_emotion(temp_path, model, encoder)
    
    # Clean up
    if os.path.exists(temp_path):
        os.remove(temp_path)
        
    return emotion, confidence

if __name__ == "__main__":
    print("[INFO] Loading system components...")
    model, encoder = load_system()
    
    while True:
        print("\n=== Speech Emotion Recognition ===")
        print("1. Predict from audio file")
        print("2. Predict from microphone (Real-time)")
        print("3. Exit")
        print("4. Predict from long audio file and plot graph")
        choice = input("Enter choice (1/2/3/4): ")
        
        if choice == '1':
            file_path = input("Enter the path to the audio file (.wav): ")
            if os.path.exists(file_path):
                emotion, conf = predict_emotion(file_path, model, encoder)
                print(f"\n=> Predicted Emotion: {emotion.upper()} (Confidence: {conf:.2f}%)")
            else:
                print("[ERROR] File not found.")
                
        elif choice == '2':
            emotion, conf = predict_realtime(model, encoder)
            print(f"\n=> Predicted Emotion: {emotion.upper()} (Confidence: {conf:.2f}%)")
            
        elif choice == '3':
            print("Exiting...")
            break
        elif choice == '4':
            file_path = input("Enter the path to the LONG audio file (.wav): ")
            if os.path.exists(file_path):
                # Analyze in 3-second blocks
                timeline_results = analyze_long_audio(file_path, model, encoder, chunk_duration=3.0)
                plot_emotion_timeline(timeline_results)
            else:
                print("[ERROR] File not found.")
        else:
            print("Invalid choice. Try again.")