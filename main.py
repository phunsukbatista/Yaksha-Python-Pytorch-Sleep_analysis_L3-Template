# sleep_quality_skeleton.py

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedShuffleSplit
import json

# ------------------------
# Globals
# ------------------------
scaler = StandardScaler()
encoders = {}

# ------------------------
# 1. Load Dataset
# ------------------------
def load_dataset(path="Sleep_health_and_lifestyle_dataset.csv"):
    """
    TODO Instructions:
    - Use pandas to load the dataset from the given `path`.
    - The dataset is expected to contain columns such as:
        * "Quality of Sleep", "Sleep Duration", "Physical Activity Level",
          "Stress Level", "Heart Rate", "Daily Steps", "Gender",
          "Age", "Sleep Disorder"
    - Return the DataFrame so it can be used for preprocessing.
    """
    pass


# ------------------------
# 2. Preprocess
# ------------------------
def preprocess(df, fit=True):
    """
    TODO Instructions:
    - If fit=True (training mode):
        1. Drop rows with missing values in "Quality of Sleep".
        2. Bin "Quality of Sleep" into 3 categories:
            * Poor (0) if 0–4
            * Average (1) if 5–7
            * Good (2) if 8–10
           Use pandas.cut with bins=[0,4,7,10].
        3. Encode categorical columns "Gender" and "Sleep Disorder"
           using sklearn's LabelEncoder. Save encoders in `encoders` dict.
           Ensure "None" is always included as a valid category.
        4. Extract feature columns:
            ["Sleep Duration", "Physical Activity Level", "Stress Level",
             "Heart Rate", "Daily Steps", "Gender", "Age", "Sleep Disorder"]
        5. Scale features using StandardScaler (save scaler for reuse).
        6. Perform train/test split with StratifiedShuffleSplit (80/20 split).
        7. Return:
            - X_train (torch.float32 tensor)
            - y_train (torch.long tensor)
            - X_test (torch.float32 tensor)
            - y_test (torch.long tensor)
            - input_dim (number of features)

    - If fit=False (inference mode):
        1. Apply the stored encoders to categorical fields.
        2. Apply the stored scaler to numeric features.
        3. Return only the transformed features as a torch tensor.
    """
    pass


# ------------------------
# 3. Dataset Wrapper
# ------------------------
class SleepDataset(Dataset):
    """
    TODO Instructions:
    - Create a PyTorch Dataset wrapper to handle X (features) and y (labels).
    - Implement:
        * __init__(self, X, y): store tensors
        * __len__(self): return number of samples
        * __getitem__(self, idx): return (X[idx], y[idx])
    - This will allow DataLoader to batch the data.
    """
    def __init__(self, X, y):
        pass

    def __len__(self):
        pass

    def __getitem__(self, idx):
        pass


# ------------------------
# 4. Model
# ------------------------
def build_model(input_dim, num_classes=3):
    """
    TODO Instructions:
    - Define a neural network using nn.Sequential with:
        * Linear(input_dim -> 16) + ReLU + Dropout(0.3)
        * Linear(16 -> 8) + ReLU
        * Linear(8 -> num_classes)
    - The model should output logits for 3 classes (Poor, Average, Good).
    - Return the model object.
    """
    pass


# ------------------------
# 5. Training Loop
# ------------------------
def train_and_evaluate(model, train_loader, test_loader, device="cpu", epochs=15, lr=0.01):
    """
    TODO Instructions:
    - Set loss function as CrossEntropyLoss.
    - Use Adam optimizer with given learning rate.
    - For each epoch:
        1. Put model in training mode.
        2. Loop through train_loader batches:
            * Send Xb, yb to device.
            * Zero gradients.
            * Forward pass → logits.
            * Compute loss.
            * Backward pass → optimizer step.
            * Track total loss and correct predictions.
        3. Compute training accuracy = correct / total.
        4. Call evaluate() on test_loader to get validation accuracy.
        5. Print epoch number, average loss, training accuracy, validation accuracy.
    """
    pass


# ------------------------
# 6. Evaluation
# ------------------------
def evaluate(model, loader, device="cpu"):
    """
    TODO Instructions:
    - Set model to eval mode.
    - Disable gradients with torch.no_grad().
    - Loop through loader batches:
        * Forward pass
        * Take argmax of predictions
        * Count correct predictions
    - Return accuracy = correct / total.
    """
    pass


# ------------------------
# 7. Save & Load
# ------------------------
def save_model(model, path="sleep_model.pth"):
    """
    TODO Instructions:
    - Save the model weights (state_dict) to the given file path using torch.save.
    """
    pass


def load_model(path, input_dim, num_classes=3):
    """
    TODO Instructions:
    - Rebuild the model with build_model().
    - Load the saved weights using torch.load.
    - Put the model in evaluation mode.
    - Return the loaded model.
    """
    pass


# ------------------------
# 8. Predict New User
# ------------------------
def predict_new_user(model, user_dict):
    """
    TODO Instructions:
    - Convert user_dict (a Python dict) into a DataFrame with 1 row.
    - Call preprocess with fit=False to apply encoders/scaler.
    - Forward pass through model.
    - Apply softmax to get probabilities for each class.
    - Take argmax to get predicted class index.
    - Map class index to label:
        {0: "Poor (Abnormal)", 1: "Average", 2: "Good"}
    - Return (predicted_label, probabilities_array).
    """
    pass


# ------------------------
# 9. Main
# ------------------------
def main():
    """
    TODO Instructions:
    1. Load dataset using load_dataset().
    2. Preprocess into train/test splits with preprocess(fit=True).
    3. Wrap data in SleepDataset and DataLoaders.
    4. Build model with correct input dimension.
    5. Train and evaluate model using train_and_evaluate().
    6. Save model with save_model().
    7. Reload model with load_model().
    8. Read user data from "new_user.txt" (JSON format).
    9. Call predict_new_user() and print:
        - Predicted label
        - Probabilities
    """
    pass


if __name__ == "__main__":
    main()
