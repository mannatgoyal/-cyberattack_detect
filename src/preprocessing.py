import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import os

def load_data(data_dir):
    """
    Loads all CSV files from the specified directory.
    """
    all_files = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.csv')]
    if not all_files:
        print(f"No CSV files found in {data_dir}")
        return None
    
    df_list = []
    for f in all_files:
        print(f"Loading {f}...")
        try:
            df = pd.read_csv(f)
            df_list.append(df)
        except Exception as e:
            print(f"Error loading {f}: {e}")
            
    if not df_list:
        return None
        
    combined_df = pd.concat(df_list, ignore_index=True)
    return combined_df

def clean_data(df):
    """
    Removes NaNs and infinite values.
    """
    print("Cleaning data...")
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()
    
    # Replace infinite values with NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    
    # Drop rows with NaN
    df.dropna(inplace=True)
    
    return df

def preprocess_data(df):
    """
    Encodes categorical features and normalizes numerical features.
    """
    print("Preprocessing data...")
    
    # Label Encoding for the target variable 'Label'
    if 'Label' in df.columns:
        le = LabelEncoder()
        df['Label'] = le.fit_transform(df['Label'])
        print("Labels encoded:", dict(zip(le.classes_, le.transform(le.classes_))))
    
    # Identify categorical columns (excluding Label)
    cat_cols = df.select_dtypes(include=['object']).columns
    if len(cat_cols) > 0:
        print(f"Encoding categorical columns: {cat_cols}")
        for col in cat_cols:
            if col != 'Label':
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])

    # Normalize numerical columns
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns
    # Exclude Label from normalization
    num_cols = [c for c in num_cols if c != 'Label']
    
    scaler = MinMaxScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])
    
    return df

def balance_data(df, target_col='Label', n_samples=50000):
    """
    Balances the dataset by undersampling the majority class (usually Normal traffic).
    """
    print("Balancing data...")
    # Assuming 0 is BENIGN/Normal after encoding, but let's check counts
    counts = df[target_col].value_counts()
    print("Class distribution before balancing:\n", counts)
    
    # Simple undersampling: take n_samples from each class if available, else take all
    balanced_dfs = []
    for label in counts.index:
        sub_df = df[df[target_col] == label]
        if len(sub_df) > n_samples:
            sub_df = sub_df.sample(n=n_samples, random_state=42)
        balanced_dfs.append(sub_df)
        
    balanced_df = pd.concat(balanced_dfs, ignore_index=True)
    print("Class distribution after balancing:\n", balanced_df[target_col].value_counts())
    
    return balanced_df

def get_train_test_data(data_dir, test_size=0.2):
    df = load_data(data_dir)
    if df is None:
        return None, None, None, None
    
    df = clean_data(df)
    df = preprocess_data(df)
    df = balance_data(df)
    
    X = df.drop('Label', axis=1)
    y = df['Label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Test run
    data_dir = os.path.join(os.path.dirname(__file__), '../data/raw')
    # Create dummy data if directory is empty for testing
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        
    if not os.listdir(data_dir):
        print("Creating dummy data for testing...")
        dummy_data = pd.DataFrame({
            'Destination Port': np.random.randint(0, 65535, 100),
            'Flow Duration': np.random.randint(0, 10000, 100),
            'Total Fwd Packets': np.random.randint(0, 100, 100),
            'Label': ['BENIGN']*80 + ['DDoS']*20
        })
        dummy_data.to_csv(os.path.join(data_dir, 'dummy.csv'), index=False)
        
    X_train, X_test, y_train, y_test = get_train_test_data(data_dir)
    if X_train is not None:
        print("Data shape:", X_train.shape)
