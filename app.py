import streamlit as st
import pandas as pd
import numpy as np
import joblib
import torch
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from preprocessing import clean_data, preprocess_data_inference
from response import DQNAgent

# Page config
st.set_page_config(page_title="Cyberattack Detection & Response", layout="wide")

st.title("🛡️ Cyberattack Detection & Response Agent")
st.markdown("""
This system detects cyberattacks in network traffic using **Machine Learning** (XGBoost) and automates defensive response actions using **Reinforcement Learning** (DQN).
""")

# Initialize session state for persistent data dataframe
if "df" not in st.session_state:
    st.session_state.df = None

# Sidebar
st.sidebar.header("Configuration")
data_source = st.sidebar.radio("Data Source", ["Upload CSV", "Use Sample Data"])

# Load Models
@st.cache_resource
def load_models_and_artifacts():
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    xgb_path = os.path.join(models_dir, 'xgb_model.pkl')
    dqn_path = os.path.join(models_dir, 'dqn_model.pth')
    scaler_path = os.path.join(models_dir, 'scaler.pkl')
    target_encoder_path = os.path.join(models_dir, 'label_encoder_target.pkl')
    
    xgb_model = None
    scaler_loaded = False
    
    if os.path.exists(xgb_path):
        xgb_model = joblib.load(xgb_path)
    
    if os.path.exists(scaler_path):
        scaler_loaded = True
        
    return xgb_model, dqn_path, scaler_loaded, target_encoder_path

xgb_model, dqn_path, scaler_loaded, target_encoder_path = load_models_and_artifacts()

if xgb_model is None:
    st.error("ML Model not found. Please train the model first by running detection and response scripts.")
else:
    st.sidebar.success("XGBoost Model Loaded")
    
if not scaler_loaded:
    st.sidebar.warning("Scaler not found. Please train models to save scaler.pkl.")
else:
    st.sidebar.success("Scaler Artifact Loaded")

# Handle Data Source Logic
if data_source == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload Network Traffic CSV", type=["csv"])
    if uploaded_file is not None:
        # Load and store in session state
        df_uploaded = pd.read_csv(uploaded_file)
        df_uploaded.columns = df_uploaded.columns.str.strip()
        st.session_state.df = df_uploaded
else:
    if st.sidebar.button("Load Sample Data"):
        data_path = os.path.join(os.path.dirname(__file__), 'data/raw/dummy.csv')
        if not os.path.exists(data_path):
            from preprocessing import generate_dummy_data
            generate_dummy_data(os.path.join(os.path.dirname(__file__), 'data/raw'))
        if os.path.exists(data_path):
            df_sample = pd.read_csv(data_path)
            df_sample.columns = df_sample.columns.str.strip()
            st.session_state.df = df_sample

# Retrieve persisted dataframe
df = st.session_state.df

if df is not None:
    st.subheader("Network Traffic Data")
    st.dataframe(df.head())
    
    if st.button("Run Detection & Response"):
        with st.spinner("Processing data and running models..."):
            # Preprocess features using saved preprocessors (avoids data leakage and shape mismatch)
            processed_df = df.copy()
            processed_df = clean_data(processed_df)
            
            # Align features and transform
            X_features = processed_df.drop('Label', axis=1, errors='ignore')
            models_dir = os.path.join(os.path.dirname(__file__), 'models')
            X_proc = preprocess_data_inference(X_features, models_dir)
            
            # Predict labels
            raw_predictions = xgb_model.predict(X_proc)
            probs = xgb_model.predict_proba(X_proc)
            
            # Load LabelEncoder and map predictions back to text names
            if os.path.exists(target_encoder_path):
                le_target = joblib.load(target_encoder_path)
                prediction_names = le_target.inverse_transform(raw_predictions)
                
                # Robustly find benign category index
                classes_upper = [c.upper() for c in le_target.classes_]
                if 'BENIGN' in classes_upper:
                    benign_idx = classes_upper.index('BENIGN')
                elif 'NORMAL' in classes_upper:
                    benign_idx = classes_upper.index('NORMAL')
                else:
                    benign_idx = 0
            else:
                prediction_names = raw_predictions.astype(str)
                benign_idx = 0
                
            # Convert predictions to binary (0: Normal, 1: Attack)
            predictions = np.where(raw_predictions == benign_idx, 0, 1)
            
            # Add results to df
            results_df = df.loc[processed_df.index].copy()
            results_df['Prediction_ID'] = predictions
            results_df['Prediction'] = prediction_names
            results_df['Confidence'] = np.max(probs, axis=1)
            
            # Classify Prediction Label string for dashboard UI
            results_df['Prediction_Class'] = results_df['Prediction_ID'].map({0: 'Normal', 1: 'Attack'})
            
            # Create Tabs
            tab1, tab2, tab3 = st.tabs(["🛡️ Detection & Metrics", "📊 ML Insights", "🤖 Automated Response"])
            
            with tab1:
                st.subheader("Detection Results")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Total Samples", len(results_df))
                    st.metric("Attacks Detected", len(results_df[results_df['Prediction_ID'] == 1]))
                    
                with col2:
                    fig, ax = plt.subplots(figsize=(6, 4))
                    sns.countplot(x='Prediction_Class', data=results_df, ax=ax, palette='viridis', hue='Prediction_Class', legend=False)
                    ax.set_title("Traffic Distribution")
                    st.pyplot(fig)
                    
                # Performance Metrics (if Label exists)
                if 'Label' in df.columns:
                    st.subheader("Model Performance (Ground Truth vs Prediction)")
                    try:
                        y_true_raw = df.loc[processed_df.index, 'Label']
                        y_true = y_true_raw.apply(lambda x: 0 if str(x).upper() in ['BENIGN', 'NORMAL'] else 1)
                        y_pred = results_df['Prediction_ID']
                        
                        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
                        
                        acc = accuracy_score(y_true, y_pred)
                        prec = precision_score(y_true, y_pred, zero_division=0)
                        rec = recall_score(y_true, y_pred, zero_division=0)
                        f1 = f1_score(y_true, y_pred, zero_division=0)
                        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
                        
                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Accuracy", f"{acc:.4f}")
                        m2.metric("Precision", f"{prec:.4f}")
                        m3.metric("Recall", f"{rec:.4f}")
                        m4.metric("F1 Score", f"{f1:.4f}")
                        
                        st.write("Confusion Matrix:")
                        cm_df = pd.DataFrame(cm, index=['Actual Normal', 'Actual Attack'], columns=['Predicted Normal', 'Predicted Attack'])
                        st.table(cm_df)
                            
                    except Exception as e:
                        st.error(f"Could not calculate metrics: {e}")
                else:
                    st.info("Ground Truth 'Label' not found in dataset. Performance metrics cannot be calculated.")
                
                st.dataframe(results_df[['Prediction', 'Prediction_Class', 'Confidence']])
            
            with tab2:
                st.subheader("Machine Learning Insights")
                
                # Feature Importance
                if hasattr(xgb_model, 'feature_importances_'):
                    st.markdown("### 🔍 Feature Importance")
                    st.write("Which network features contributed most to the detection?")
                    
                    importances = xgb_model.feature_importances_
                    feature_names = X_proc.columns
                    feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
                    feat_df = feat_df.sort_values(by='Importance', ascending=False).head(10)
                    
                    fig_feat, ax_feat = plt.subplots(figsize=(10, 6))
                    sns.barplot(x='Importance', y='Feature', data=feat_df, ax=ax_feat, palette='magma', hue='Feature', legend=False)
                    ax_feat.set_title("Top 10 Important Features")
                    st.pyplot(fig_feat)
                
                # Confidence Distribution
                st.markdown("### 📈 Prediction Confidence Distribution")
                st.write("How confident is the model in its predictions?")
                
                fig_conf, ax_conf = plt.subplots(figsize=(8, 4))
                sns.histplot(data=results_df, x='Confidence', hue='Prediction_Class', multiple='stack', bins=30, ax=ax_conf, palette='viridis')
                ax_conf.set_title("Confidence Histogram")
                st.pyplot(fig_conf)
                
            with tab3:
                st.subheader("Automated Response (RL Agent)")
                
                if os.path.exists(dqn_path):
                    # Input dimension is packet features + 1 (Host Health)
                    input_dim = X_proc.shape[1] + 1
                    action_dim = 4
                    
                    try:
                        agent = DQNAgent(input_dim, action_dim)
                        agent.model.load_state_dict(torch.load(dqn_path))
                        agent.model.eval()
                        
                        action_map = {0: 'Allow', 1: 'Block', 2: 'Alert', 3: 'Isolate'}
                        
                        # Sequential simulation over the batch to trace Host Health MDP
                        host_health = 1.0
                        actions = []
                        health_trend = []
                        
                        for i in range(len(X_proc)):
                            state = np.append(X_proc.values[i], host_health)
                            
                            # Get action from DQN
                            state_t = torch.FloatTensor(state).unsqueeze(0)
                            with torch.no_grad():
                                q_values = agent.model(state_t)
                                action_idx = torch.argmax(q_values).item()
                                
                            action_name = action_map[action_idx]
                            actions.append(action_name)
                            health_trend.append(host_health)
                            
                            # Determine if attack for simulation update
                            if 'Label' in df.columns:
                                lbl = df.loc[processed_df.index].iloc[i]['Label']
                                is_atk = (str(lbl).upper() not in ['BENIGN', 'NORMAL'])
                            else:
                                is_atk = (predictions[i] == 1)
                                
                            # Env transition logic
                            if action_idx == 0:  # Allow
                                if is_atk:
                                    host_health = max(0.0, host_health - 0.2)
                            elif action_idx == 3:  # Isolate
                                host_health = 1.0
                                
                        results_df['Response'] = actions
                        results_df['Host_Health_Before_Action'] = health_trend
                        
                        st.write("Agent Decisions & Host Status (First 20 Samples):")
                        st.dataframe(results_df[['Prediction', 'Response', 'Host_Health_Before_Action']].head(20))
                        
                        col_rl1, col_rl2 = st.columns(2)
                        with col_rl1:
                            fig_act, ax_act = plt.subplots(figsize=(6, 4))
                            sns.countplot(x='Response', data=results_df, ax=ax_act, palette='magma', hue='Response', legend=False)
                            ax_act.set_title("Automated Action Distribution")
                            st.pyplot(fig_act)
                            
                        with col_rl2:
                            fig_health, ax_health = plt.subplots(figsize=(6, 4))
                            ax_health.plot(health_trend, color='red', linewidth=2)
                            ax_health.set_title("Simulated Host Health Trend")
                            ax_health.set_xlabel("Steps (Packets)")
                            ax_health.set_ylabel("Health Ratio")
                            ax_health.set_ylim(-0.05, 1.05)
                            st.pyplot(fig_health)
                            
                    except Exception as e:
                        st.error(f"Error executing DQN response inference: {e}")
                        st.info("Ensure you have retrained the response agent weights to match the 79-dimensional observation space.")
                else:
                    st.warning("RL Agent model weights (models/dqn_model.pth) not found.")
else:
    st.info("Please upload data or load sample data to begin.")
