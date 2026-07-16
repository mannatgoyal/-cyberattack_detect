import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import os
import joblib

# The complete 78 features list matching the CICIDS2017 dataset
CICIDS_FEATURES = [
    'Destination Port', 'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
    'Total Length of Fwd Packets', 'Total Length of Bwd Packets', 'Fwd Packet Length Max',
    'Fwd Packet Length Min', 'Fwd Packet Length Mean', 'Fwd Packet Length Std',
    'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean',
    'Bwd Packet Length Std', 'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean',
    'Flow IAT Std', 'Flow IAT Max', 'Flow IAT Min', 'Fwd IAT Total',
    'Fwd IAT Mean', 'Fwd IAT Std', 'Fwd IAT Max', 'Fwd IAT Min', 'Bwd IAT Total',
    'Bwd IAT Mean', 'Bwd IAT Std', 'Bwd IAT Max', 'Bwd IAT Min', 'Fwd PSH Flags',
    'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags', 'Fwd Header Length',
    'Bwd Header Length', 'Fwd Packets/s', 'Bwd Packets/s', 'Min Packet Length',
    'Max Packet Length', 'Packet Length Mean', 'Packet Length Std',
    'Packet Length Variance', 'FIN Flag Count', 'SYN Flag Count', 'RST Flag Count',
    'PSH Flag Count', 'ACK Flag Count', 'URG Flag Count', 'CWE Flag Count',
    'ECE Flag Count', 'Down/Up Ratio', 'Average Packet Size', 'Avg Fwd Segment Size',
    'Avg Bwd Segment Size', 'Fwd Header Length.1', 'Fwd Avg Bytes/Bulk',
    'Fwd Avg Packets/Bulk', 'Fwd Avg Bulk Rate', 'Bwd Avg Bytes/Bulk',
    'Bwd Avg Packets/Bulk', 'Bwd Avg Bulk Rate', 'Subflow Fwd Packets',
    'Subflow Fwd Bytes', 'Subflow Bwd Packets', 'Subflow Bwd Bytes',
    'Init_Win_bytes_forward', 'Init_Win_bytes_backward', 'act_data_pkt_fwd',
    'min_seg_size_forward', 'Active Mean', 'Active Std', 'Active Max',
    'Active Min', 'Idle Mean', 'Idle Std', 'Idle Max', 'Idle Min'
]

def load_data(data_dir, sample_per_file=100000):
    """
    Loads all CSV files from the specified directory, optionally sampling from each to save memory.
    """
    if not os.path.exists(data_dir):
        print(f"Directory {data_dir} does not exist.")
        return None
    all_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.csv')]
    if not all_files:
        print(f"No CSV files found in {data_dir}")
        return None
    
    df_list = []
    for f in all_files:
        print(f"Loading {f}...")
        try:
            # Load first sample_per_file rows to prevent OOM on large datasets
            df = pd.read_csv(f, nrows=sample_per_file)
            df_list.append(df)
        except Exception as e:
            print(f"Error loading {f}: {e}")
            
    if not df_list:
        return None
        
    combined_df = pd.concat(df_list, ignore_index=True)
    return combined_df

def clean_data(df):
    """
    Removes NaNs, infinite values, and sanitizes categorical/label strings to pure ASCII.
    """
    print("Cleaning data...")
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()
    
    # Replace infinite values with NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # Drop rows with NaN
    df.dropna(inplace=True)
    
    # Sanitize any string/object columns to ASCII to prevent console printing encoding errors
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].astype(str).str.encode('ascii', errors='ignore').str.decode('ascii')
        
    return df

def preprocess_data_train(X_train, y_train, models_dir):
    """
    Fits and saves the MinMaxScaler and categorical encoders on the training split, 
    and transforms the training set.
    """
    print("Fitting and applying preprocessing on training data...")
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)
        
    X_train = X_train.copy()
    
    # Encode target variable
    if y_train is not None:
        le_target = LabelEncoder()
        y_train_encoded = le_target.fit_transform(y_train)
        joblib.dump(le_target, os.path.join(models_dir, 'label_encoder_target.pkl'))
        print("Labels encoded:", dict(zip(le_target.classes_, le_target.transform(le_target.classes_))))
    else:
        y_train_encoded = None

    # Handle categorical columns in features
    cat_cols = X_train.select_dtypes(include=['object']).columns.tolist()
    cat_encoders = {}
    if len(cat_cols) > 0:
        print(f"Fitting label encoders for categorical columns: {cat_cols}")
        for col in cat_cols:
            le = LabelEncoder()
            X_train[col] = le.fit_transform(X_train[col].astype(str))
            cat_encoders[col] = le
        joblib.dump(cat_encoders, os.path.join(models_dir, 'cat_encoders.pkl'))

    # Normalize numerical columns
    num_cols = X_train.select_dtypes(include=['float64', 'int64', 'float32', 'int32']).columns.tolist()
    scaler = MinMaxScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    
    joblib.dump(scaler, os.path.join(models_dir, 'scaler.pkl'))
    joblib.dump(X_train.columns.tolist(), os.path.join(models_dir, 'feature_cols.pkl'))
    
    return X_train, y_train_encoded

def preprocess_data_inference(X_inference, models_dir):
    """
    Loads saved preprocessing artifacts and transforms inference data.
    """
    X_inference = X_inference.copy()
    
    feature_cols_path = os.path.join(models_dir, 'feature_cols.pkl')
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    cat_encoders_path = os.path.join(models_dir, 'cat_encoders.pkl')
    
    if not os.path.exists(feature_cols_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError("Preprocessing artifacts not found in models directory. Please run training first.")
        
    feature_cols = joblib.load(feature_cols_path)
    scaler = joblib.load(scaler_path)
    
    # Align columns to what model expects, fill missing with 0
    X_inference = X_inference.reindex(columns=feature_cols, fill_value=0)
    
    # Transform categorical features
    if os.path.exists(cat_encoders_path):
        cat_encoders = joblib.load(cat_encoders_path)
        for col, le in cat_encoders.items():
            if col in X_inference.columns:
                # Handle unseen values gracefully
                val_mapping = dict(zip(le.classes_, le.transform(le.classes_)))
                X_inference[col] = X_inference[col].astype(str).map(val_mapping).fillna(0).astype(int)

    # Normalize numerical columns
    num_cols = X_inference.select_dtypes(include=['float64', 'int64', 'float32', 'int32']).columns.tolist()
    X_inference[num_cols] = scaler.transform(X_inference[num_cols])
    
    return X_inference

def balance_data(X_train, y_train, n_samples=50000):
    """
    Balances the dataset by undersampling the majority class.
    """
    print("Balancing training data...")
    unique_classes, counts = np.unique(y_train, return_counts=True)
    print("Class distribution before balancing:", dict(zip(unique_classes, counts)))
    
    balanced_indices = []
    for c in unique_classes:
        class_indices = np.where(y_train == c)[0]
        if len(class_indices) > n_samples:
            sampled_indices = np.random.choice(class_indices, size=n_samples, replace=False)
        else:
            sampled_indices = class_indices
        balanced_indices.extend(sampled_indices)
        
    np.random.shuffle(balanced_indices)
    
    X_train_balanced = X_train.iloc[balanced_indices].reset_index(drop=True)
    y_train_balanced = y_train[balanced_indices]
    
    unique_classes_after, counts_after = np.unique(y_train_balanced, return_counts=True)
    print("Class distribution after balancing:", dict(zip(unique_classes_after, counts_after)))
    
    return X_train_balanced, y_train_balanced

def get_train_test_data(data_dir, test_size=0.2, models_dir=None):
    if models_dir is None:
        models_dir = os.path.join(os.path.dirname(__file__), '../models')
        
    df = load_data(data_dir)
    if df is None:
        # Fallback to archive directory
        fallback_dir = os.path.join(os.path.dirname(data_dir), 'archive')
        if not os.path.exists(fallback_dir):
            fallback_dir = os.path.join(os.path.dirname(__file__), '../archive')
        print(f"Attempting fallback to loading from: {fallback_dir}")
        df = load_data(fallback_dir)
        
    if df is None:
        print("Error: Could not load data from primary or fallback directory.")
        return None, None, None, None
    
    df = clean_data(df)
    
    if 'Label' not in df.columns:
        print("Error: Target variable 'Label' not found in dataset.")
        return None, None, None, None
        
    X = df.drop('Label', axis=1)
    y = df['Label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    
    # Process training split and save parameters
    X_train_proc, y_train_proc = preprocess_data_train(X_train, y_train, models_dir)
    
    # Process test split using train parameters
    X_test_proc = preprocess_data_inference(X_test, models_dir)
    
    # Process target labels for test split using saved LabelEncoder
    le_target = joblib.load(os.path.join(models_dir, 'label_encoder_target.pkl'))
    # Handle unseen test labels gracefully
    test_label_mapping = dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))
    y_test_proc = y_test.map(test_label_mapping).fillna(-1).astype(int).values
    
    # Balance only the training data
    X_train_bal, y_train_bal = balance_data(X_train_proc, y_train_proc)
    
    return X_train_bal, X_test_proc, y_train_bal, y_test_proc

def generate_dummy_data(data_dir):
    """
    Generates a full 78-feature dummy dataset for app demonstrations and testing.
    """
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        
    print("Generating full 78-feature dummy data...")
    data = {}
    for feature in CICIDS_FEATURES:
        if feature == 'Destination Port':
            data[feature] = np.random.randint(80, 8080, 100)
        elif 'Flags' in feature or 'Count' in feature or 'Ratio' in feature:
            data[feature] = np.random.randint(0, 2, 100)
        elif 'Bulk' in feature:
            data[feature] = np.zeros(100)
        else:
            data[feature] = np.random.uniform(0.0, 100.0, 100)
            
    data['Label'] = ['BENIGN']*80 + ['DDoS']*20
    
    df = pd.DataFrame(data)
    dummy_path = os.path.join(data_dir, 'dummy.csv')
    df.to_csv(dummy_path, index=False)
    print(f"Dummy data generated with shape {df.shape} at {dummy_path}")

if __name__ == "__main__":
    # Test dummy generation
    data_dir = os.path.join(os.path.dirname(__file__), '../data/raw')
    generate_dummy_data(data_dir)
