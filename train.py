import os
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Activation
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

from utils.features import extract_features

# Configurations
DATASET_PATH = "dataset/"
MODEL_SAVE_PATH = "model/ser_model.h5"
ENCODER_SAVE_PATH = "model/label_encoder.pkl"

def load_data(dataset_path):
    """Iterates through dataset folders and extracts features."""
    X, y = [], []
    
    # Assumes dataset_path contains subfolders named by emotion
    for emotion_dir in os.listdir(dataset_path):
        emotion_path = os.path.join(dataset_path, emotion_dir)
        
        if not os.path.isdir(emotion_path):
            continue
            
        for file in os.listdir(emotion_path):
            if file.endswith('.wav'):
                file_path = os.path.join(emotion_path, file)
                features = extract_features(file_path)
                
                if features is not None:
                    X.append(features)
                    y.append(emotion_dir) # Folder name is the label
                    
    return np.array(X), np.array(y)

def build_model(input_shape, num_classes):
    """Builds the Deep Learning Model architecture."""
    model = Sequential([
        Dense(256, input_shape=(input_shape,), activation='relu'),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def plot_history(history):
    """Plots training/validation accuracy and loss."""
    fig, axs = plt.subplots(1, 2, figsize=(15, 5))
    
    # Accuracy plot
    axs[0].plot(history.history['accuracy'], label='Train Accuracy')
    axs[0].plot(history.history['val_accuracy'], label='Val Accuracy')
    axs[0].set_title('Model Accuracy')
    axs[0].set_ylabel('Accuracy')
    axs[0].set_xlabel('Epoch')
    axs[0].legend(loc='lower right')
    
    # Loss plot
    axs[1].plot(history.history['loss'], label='Train Loss')
    axs[1].plot(history.history['val_loss'], label='Val Loss')
    axs[1].set_title('Model Loss')
    axs[1].set_ylabel('Loss')
    axs[1].set_xlabel('Epoch')
    axs[1].legend(loc='upper right')
    
    plt.tight_layout()
    plt.savefig('model/training_history.png')
    plt.show()

def main():
    print("[INFO] Loading data and extracting features...")
    X, y = load_data(DATASET_PATH)
    
    if len(X) == 0:
        print("[ERROR] No data found. Please check your dataset path.")
        return

    print(f"[INFO] Extracted {len(X)} samples.")

    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    y_categorical = to_categorical(y_encoded)
    
    # Save the label encoder
    os.makedirs('model', exist_ok=True)
    with open(ENCODER_SAVE_PATH, 'wb') as f:
        pickle.dump(le, f)

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y_categorical, test_size=0.2, random_state=42)

    # Build and Train Model
    print("[INFO] Building and training model...")
    model = build_model(input_shape=X_train.shape[1], num_classes=y_categorical.shape[1])
    
    history = model.fit(X_train, y_train, 
                        batch_size=32, 
                        epochs=50, 
                        validation_split=0.2, 
                        verbose=1)
    
    # Save Model
    model.save(MODEL_SAVE_PATH)
    print(f"[INFO] Model saved to {MODEL_SAVE_PATH}")

    # Evaluation
    print("[INFO] Evaluating model...")
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)
    y_true_classes = np.argmax(y_test, axis=1)

    print("\n[INFO] Classification Report:")
    print(classification_report(y_true_classes, y_pred_classes, target_names=le.classes_))

    # Confusion Matrix Visualization
    cm = confusion_matrix(y_true_classes, y_pred_classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('model/confusion_matrix.png')
    plt.show()

    # Plot Training Metrics
    plot_history(history)

if __name__ == "__main__":
    main()