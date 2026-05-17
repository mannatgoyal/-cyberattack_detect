import streamlit as st
import pandas as pd
import numpy as np
import joblib
import torch
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns

import streamlit.components.v1 as components

# Declare portfolio component
portfolio_comp = components.declare_component("portfolio_component", path="portfolio_component")


# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from preprocessing import clean_data, preprocess_data
from response import DQNAgent

# Page config
st.set_page_config(page_title="Cyberattack Detection & Response", layout="wide")

if 'page' not in st.session_state:
    st.session_state.page = 'home'

# Load Models
@st.cache_resource
def load_xgboost_models():
    models_dir = os.path.join(os.path.dirname(__file__), 'models')
    xgb_path = os.path.join(models_dir, 'xgb_model.pkl')
    dqn_path = os.path.join(models_dir, 'dqn_model.pth')

    xgb_model = None
    dqn_agent = None

    if os.path.exists(xgb_path):
        xgb_model = joblib.load(xgb_path)

    if os.path.exists(dqn_path):
        # Initialize agent with correct dims (assuming from dummy data for now)
        # In a real app, we'd save config
        # Dummy dims: 3 features, 4 actions
        # We need to get the actual input dim from the data
        pass 

    return xgb_model, dqn_path

xgb_model, dqn_path = load_xgboost_models()

def render_ml_dashboard():
    if st.button('🏠 Back to Portfolio'):
        st.session_state.page = 'home'
        st.rerun()

    st.title("🛡️ Cyberattack Detection & Response Agent")
    st.markdown("""
    This system detects cyberattacks in network traffic using **Machine Learning** and automates response using **Reinforcement Learning**.
    """)

    # Sidebar
    st.sidebar.header("Configuration")
    data_source = st.sidebar.radio("Data Source", ["Upload CSV", "Use Sample Data"])


    if xgb_model is None:
        st.error("ML Model not found. Please train the model first.")
    else:
        st.sidebar.success("XGBoost Model Loaded")

    # Main Content
    df = None

    if data_source == "Upload CSV":
        uploaded_file = st.sidebar.file_uploader("Upload Network Traffic CSV", type=["csv"])
        if uploaded_file is not None:
            df = pd.read_csv(uploaded_file)
            df.columns = df.columns.str.strip()
    else:
        if st.sidebar.button("Load Sample Data"):
            # Load dummy data
            data_path = os.path.join(os.path.dirname(__file__), 'data/raw/dummy.csv')
            if os.path.exists(data_path):
                df = pd.read_csv(data_path)
                df.columns = df.columns.str.strip()
            else:
                st.error("Sample data not found.")

    if df is not None:
        st.subheader("Network Traffic Data")
        st.dataframe(df.head())

        if st.button("Run Detection & Response"):
            # Preprocess
            processed_df = df.copy()
            processed_df = clean_data(processed_df)
            processed_df = preprocess_data(processed_df)

            # Drop label if exists for prediction
            X = processed_df.drop('Label', axis=1, errors='ignore')

            # Predict
            raw_predictions = xgb_model.predict(X)
            probs = xgb_model.predict_proba(X)

            # Convert multiclass predictions to binary (0: Normal, 1: Attack)
            # Assuming 0 is BENIGN (Normal) and everything else is an attack
            predictions = np.where(raw_predictions == 0, 0, 1)

            # Add results to df
            # Use processed_df index to filter original df to ensure alignment
            results_df = df.loc[processed_df.index].copy()
            results_df['Prediction'] = predictions
            results_df['Confidence'] = np.max(probs, axis=1)

            # Map prediction to string
            label_map = {0: 'Normal', 1: 'Attack'}
            results_df['Prediction_Label'] = results_df['Prediction'].map(label_map)

            # Create Tabs for better organization
            tab1, tab2, tab3 = st.tabs(["🛡️ Detection & Metrics", "📊 ML Insights", "🤖 Automated Response"])

            with tab1:
                st.subheader("Detection Results")

                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Total Samples", len(results_df))
                    st.metric("Attacks Detected", len(results_df[results_df['Prediction'] == 1]))

                with col2:
                    fig, ax = plt.subplots()
                    sns.countplot(x='Prediction_Label', data=results_df, ax=ax, palette='viridis', hue='Prediction_Label', legend=False)
                    st.pyplot(fig)

                # Performance Metrics (if Label exists)
                if 'Label' in df.columns:
                    st.subheader("Model Performance (Ground Truth vs Prediction)")
                    try:
                        # Use processed_df index to filter original df to ensure alignment
                        y_true_raw = df.loc[processed_df.index, 'Label']
                        # Robust mapping: Check what values are in y_true_raw
                        # Assuming standard CICIDS2017 labels where 'BENIGN' is normal
                        y_true = y_true_raw.apply(lambda x: 0 if str(x).upper() == 'BENIGN' else 1)
                        y_pred = results_df['Prediction']

                        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

                        acc = accuracy_score(y_true, y_pred)
                        prec = precision_score(y_true, y_pred, zero_division=0)
                        rec = recall_score(y_true, y_pred, zero_division=0)
                        f1 = f1_score(y_true, y_pred, zero_division=0)
                        cm = confusion_matrix(y_true, y_pred, labels=[0, 1]) # Force 2x2 shape

                        m1, m2, m3, m4 = st.columns(4)
                        m1.metric("Accuracy", f"{acc:.4f}")
                        m2.metric("Precision", f"{prec:.4f}")
                        m3.metric("Recall", f"{rec:.4f}")
                        m4.metric("F1 Score", f"{f1:.4f}")

                        st.write("Confusion Matrix:")
                        cm_df = pd.DataFrame(cm, index=['Actual Normal', 'Actual Attack'], columns=['Predicted Normal', 'Predicted Attack'])
                        st.table(cm_df)

                        tn, fp, fn, tp = cm.ravel()
                        st.write(f"TP: {tp}, TN: {tn}, FP: {fp}, FN: {fn}")

                    except Exception as e:
                        st.error(f"Could not calculate metrics: {e}")
                else:
                    st.info("Ground Truth 'Label' not found in dataset. Performance metrics (Accuracy, Confusion Matrix) cannot be calculated.")

                st.dataframe(results_df[['Prediction_Label', 'Confidence']])

            with tab2:
                st.subheader("Machine Learning Insights")

                # Feature Importance
                if hasattr(xgb_model, 'feature_importances_'):
                    st.markdown("### 🔍 Feature Importance")
                    st.write("Which network features contributed most to the detection?")

                    importances = xgb_model.feature_importances_
                    feature_names = X.columns
                    feat_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
                    feat_df = feat_df.sort_values(by='Importance', ascending=False).head(10)

                    fig_feat, ax_feat = plt.subplots(figsize=(10, 6))
                    sns.barplot(x='Importance', y='Feature', data=feat_df, ax=ax_feat, palette='magma', hue='Feature', legend=False)
                    ax_feat.set_title("Top 10 Important Features")
                    st.pyplot(fig_feat)

                # Confidence Distribution
                st.markdown("### 📈 Prediction Confidence Distribution")
                st.write("How confident is the model in its predictions?")

                fig_conf, ax_conf = plt.subplots()
                sns.histplot(data=results_df, x='Confidence', hue='Prediction_Label', multiple='stack', bins=30, ax=ax_conf, palette='viridis')
                ax_conf.set_title("Confidence Histogram")
                st.pyplot(fig_conf)

            with tab3:
                # RL Response
                st.subheader("Automated Response (RL Agent)")

                if os.path.exists(dqn_path):
                    # Init agent
                    input_dim = X.shape[1]
                    action_dim = 4
                    agent = DQNAgent(input_dim, action_dim)
                    agent.model.load_state_dict(torch.load(dqn_path))
                    agent.model.eval()

                    action_map = {0: 'Allow', 1: 'Block', 2: 'Alert', 3: 'Isolate'}

                    # Vectorized inference for speed
                    with torch.no_grad():
                        # Convert DataFrame to Tensor
                        X_tensor = torch.FloatTensor(X.values)
                        # Get Q-values for all samples
                        q_values = agent.model(X_tensor)
                        # Get best action (argmax)
                        action_indices = torch.argmax(q_values, dim=1).numpy()

                    actions = [action_map[idx] for idx in action_indices]

                    results_df['Response'] = actions

                    st.write("Agent Decisions:")
                    st.dataframe(results_df[['Prediction_Label', 'Response']].head(20))

                    # Response distribution
                    fig2, ax2 = plt.subplots()
                    sns.countplot(x='Response', data=results_df, ax=ax2, palette='magma', hue='Response', legend=False)
                    st.pyplot(fig2)

                else:
                    st.warning("RL Agent model not found.")

    else:
        st.info("Please upload data or load sample data to begin.")


def render_case_studies():
    if st.button("🏠 Back to Portfolio"):
        st.session_state.page = 'home'
        st.rerun()
    st.title("💼 Case Studies")
    st.markdown("### Business Projects")
    
    col1, col2 = st.columns(2)
    with col1:
        st.info("#### Project Alpha: Cloud Migration")
        st.write("**Goal:** Migrate on-premise infrastructure to AWS.")
        st.write("**Outcome:** 30% reduction in operating costs and 99.99% uptime.")
    with col2:
        st.info("#### Project Beta: Data Lake Architecture")
        st.write("**Goal:** Centralize company data into a Snowflake Data Lake.")
        st.write("**Outcome:** Enabled real-time BI dashboards for executives.")

def render_home():
    st.title("Welcome to my World 🌍")
    st.write("Click on objects in the room below to explore my portfolio.")

    # Render the custom component
    clicked_value = portfolio_comp(key="portfolio_room")

    if clicked_value and clicked_value != st.session_state.page:
        st.session_state.page = clicked_value
        st.rerun()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("💻 Go to ML Dashboard"):
            st.session_state.page = 'ml_dashboard'
            st.rerun()
    with col2:
        if st.button("💼 Go to Case Studies"):
            st.session_state.page = 'case_studies'
            st.rerun()

# --- Main Routing Logic ---
if st.session_state.page == 'home':
    render_home()
elif st.session_state.page == 'ml_dashboard':
    render_ml_dashboard()
elif st.session_state.page == 'case_studies':
    render_case_studies()
