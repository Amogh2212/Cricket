"""Plot training curves and confusion matrix."""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

from phase3_model.evaluate import main as run_evaluation

def plot_training_curves(history: dict):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train loss")
    axes[0].plot(epochs, history["val_loss"], label="Val loss")
    axes[0].set_title("Loss")
    axes[0].legend()
    
    # Accuracy
    axes[1].plot(epochs, history["train_acc"], label="Train acc")
    axes[1].plot(epochs, history["val_acc"], label="Val acc")
    axes[1].set_title("Accuracy")
    axes[1].legend()

    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/training_curves.png", dpi=150)
    print("Saved training_curves.png")

def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix (Normalised)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    print("Saved confusion_matrix.png")

def main():
    if os.path.exists("models/training_history.json"):
        with open("models/training_history.json") as f:
            history = json.load(f)
        plot_training_curves(history)
    
    y_true, y_pred, class_names, _ = run_evaluation()
    plot_confusion_matrix(y_true, y_pred, class_names)

if __name__ == "__main__":
    main()
