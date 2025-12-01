import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib
import os
import sys

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import get_train_test_data

def train_model(X_train, y_train, model_type='xgb'):
    """
    Trains a model (Random Forest or XGBoost).
    """
    print(f"Training {model_type} model...")
    if model_type == 'rf':
        model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    elif model_type == 'xgb':
        model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
    else:
        raise ValueError("Invalid model_type. Choose 'rf' or 'xgb'.")
        
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test):
    """
    Evaluates the model and prints metrics.
    """
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall: {rec:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("Confusion Matrix:\n", cm)
    
    return acc, prec, rec, f1, cm

def save_model(model, model_path):
    """
    Saves the trained model to disk.
    """
    print(f"Saving model to {model_path}...")
    joblib.dump(model, model_path)

def load_model(model_path):
    """
    Loads a trained model from disk.
    """
    print(f"Loading model from {model_path}...")
    return joblib.load(model_path)

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), '../data/raw')
    models_dir = os.path.join(os.path.dirname(__file__), '../models')
    
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        
    X_train, X_test, y_train, y_test = get_train_test_data(data_dir)
    
    if X_train is not None:
        model = train_model(X_train, y_train, model_type='xgb')
        evaluate_model(model, X_test, y_test)
        save_model(model, os.path.join(models_dir, 'xgb_model.pkl'))
