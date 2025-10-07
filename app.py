import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from scipy.stats import skew, kurtosis
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

# Page configuration
st.set_page_config(
    page_title="Accelerometer Activity Classifier",
    page_icon="🏃‍♂️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Define activity labels
LABELS = {
    0: "Unknown Activity",
    1: "Working at Computer",
    2: "Standing Up, Walking and Going up/down stairs",
    3: "Standing",
    4: "Walking",
    5: "Going Up/Down Stairs",
    6: "Walking and Talking with Someone",
    7: "Talking while Standing"
}

# Window size: 2 seconds at 52 Hz = 104 samples
WINDOW_SIZE = 104

def extract_features(window):
    """Extract features from a window of x, y, z data."""
    features = []
    for col in ['x', 'y', 'z']:
        series = window[col]
        features.append(np.mean(series))
        features.append(np.std(series))
        features.append(np.min(series))
        features.append(np.max(series))
        features.append(skew(series))
        features.append(kurtosis(series))
    return features

def preprocess_data(df):
    """Preprocess the uploaded data."""
    # Remove label column if present
    if 'label' in df.columns:
        df = df.drop(columns=['label'])
        st.info("ℹ️ Label column detected and removed from prediction data.")
    
    # Handle missing values with mode
    for col in ['x', 'y', 'z']:
        if col in df.columns:
            mode_val = df[col].mode()[0] if not df[col].mode().empty else 0
            df[col] = df[col].fillna(mode_val)
    
    return df

def create_windows(data):
    """Create feature windows from the data."""
    X = []
    window_info = []
    
    for i in range(0, len(data) - WINDOW_SIZE + 1, WINDOW_SIZE):
        window = data.iloc[i:i + WINDOW_SIZE]
        features = extract_features(window[['x', 'y', 'z']])
        X.append(features)
        window_info.append({
            'start': i + 1,
            'end': i + WINDOW_SIZE,
            'seq_range': f"{i + 1}-{i + WINDOW_SIZE}"
        })
    
    return np.array(X), window_info

def load_model():
    """Load the trained model."""
    try:
        model = joblib.load('activity_classifier.pkl')
        return model
    except FileNotFoundError:
        st.error("❌ Model file 'activity_classifier.pkl' not found. Please ensure the model is in the same directory as this app.")
        return None

def create_activity_chart(predictions):
    """Create a bar chart of activity predictions."""
    activity_counts = pd.Series(predictions).value_counts()
    activity_names = [LABELS[label] for label in activity_counts.index]
    
    fig = px.bar(
        x=activity_names,
        y=activity_counts.values,
        title="Activity Distribution",
        labels={'x': 'Activity', 'y': 'Count'},
        color=activity_counts.values,
        color_continuous_scale='viridis'
    )
    fig.update_layout(
        xaxis_tickangle=-45,
        showlegend=False,
        height=400
    )
    return fig

# Main app
def main():
    # Initialize session state
    if 'last_uploaded_file' not in st.session_state:
        st.session_state.last_uploaded_file = None
    if 'prediction_done' not in st.session_state:
        st.session_state.prediction_done = False
    
    # Header
    st.title("🏃‍♂️ Accelerometer Activity Classifier")
    st.markdown("Upload accelerometer data to predict human activities using machine learning")
    
    # Explanation about sampling frequency and window size
    with st.expander("ℹ️ About Window Size (104 samples)", expanded=False):
        st.markdown("""
        **Why 104 samples per window?**
        
        - **Sampling Frequency**: 52 Hz (52 samples per second)
        - **Window Duration**: 2 seconds (104 samples ÷ 52 Hz = 2 seconds)
        - **Purpose**: Each window represents 2 seconds of accelerometer data
        - **Analysis**: The model analyzes patterns in these 2-second segments to predict activities
        
        This window size provides enough data points to capture meaningful movement patterns while maintaining computational efficiency.
        """)
    
    # Load model
    model = load_model()
    if model is None:
        st.stop()
    
    # Sidebar
    st.sidebar.header("📁 Data Upload")
    
    # Header checkbox
    has_header = st.sidebar.checkbox("Data has header row", value=True, help="Check if your file has column names in the first row")
    
    # File upload
    uploaded_file = st.sidebar.file_uploader(
        "Choose a CSV or Excel file",
        type=['csv', 'xlsx', 'xls'],
        help="File should contain columns: seq, x, y, z (or we'll add them if no header)"
    )
    
    # Manual data input option
    st.sidebar.markdown("---")
    st.sidebar.header("✏️ Manual Input")
    manual_input = st.sidebar.checkbox("Enter data manually")
    
    if manual_input:
        st.sidebar.markdown("Enter your data manually:")
        seq_start = st.sidebar.number_input("Starting sequence number", min_value=1, value=1)
        num_rows = st.sidebar.number_input("Number of rows", min_value=WINDOW_SIZE, value=WINDOW_SIZE)
        
        # Create manual input form
        data_input = []
        for i in range(min(num_rows, 500)):  # Limit to prevent UI overload
            col1, col2, col3 = st.sidebar.columns(3)
            with col1:
                x_val = col1.number_input(f"X{i+1}", value=0.0, key=f"x_{i}")
            with col2:
                y_val = col2.number_input(f"Y{i+1}", value=0.0, key=f"y_{i}")
            with col3:
                z_val = col3.number_input(f"Z{i+1}", value=0.0, key=f"z_{i}")
            data_input.append([seq_start + i, x_val, y_val, z_val])
        
        if st.sidebar.button("Process Manual Data"):
            df = pd.DataFrame(data_input, columns=['seq', 'x', 'y', 'z'])
            process_data(df, model)
    
    # Process uploaded file
    if uploaded_file is not None:
        # Check if this is a new file upload
        if uploaded_file.name != st.session_state.last_uploaded_file:
            st.session_state.last_uploaded_file = uploaded_file.name
            st.session_state.prediction_done = False
        
        try:
            # Read file with or without header
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file, header=0 if has_header else None)
            else:
                df = pd.read_excel(uploaded_file, header=0 if has_header else None)
            
            # Add column names if no header
            if not has_header:
                # Check if we have exactly 4 columns for seq, x, y, z
                if df.shape[1] == 4:
                    df.columns = ['seq', 'x', 'y', 'z']
                    st.info("ℹ️ Added column headers: seq, x, y, z")
                else:
                    st.warning(f"⚠️ Expected 4 columns (seq, x, y, z), but found {df.shape[1]} columns. Please check your data format.")
            
            # Validate column names if header exists
            if has_header:
                expected_cols = ['seq', 'x', 'y', 'z']
                current_cols = df.columns.tolist()
                if current_cols != expected_cols:
                    st.warning(f"⚠️ Column names should be: {expected_cols}, but found: {current_cols}")
                    st.info("💡 You can rename columns or check the 'Data has header row' option if your data doesn't have headers.")
            
            st.success(f"✅ File uploaded successfully! Shape: {df.shape}")
            
            # Display raw data
            with st.expander("📊 View Raw Data", expanded=False):
                st.dataframe(df.head(20))
            
            # Predict button
            col1, col2, col3 = st.columns([1, 1, 1])
            with col2:
                predict_button = st.button("🔮 Predict", type="primary", use_container_width=True)
            
            # Process data only when predict button is clicked
            if predict_button:
                st.session_state.prediction_done = True
                process_data(df, model)
            
        except Exception as e:
            st.error(f"❌ Error reading file: {str(e)}")

def process_data(df, model):
    """Process the uploaded data and make predictions."""
    
    # Validate required columns
    required_cols = ['seq', 'x', 'y', 'z']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        st.error(f"❌ Missing required columns: {missing_cols}")
        return
    
    # Preprocess data
    df_processed = preprocess_data(df.copy())
    
    # Check if we have enough data
    if len(df_processed) < WINDOW_SIZE:
        st.error(f"❌ Not enough data. Need at least {WINDOW_SIZE} rows, got {len(df_processed)}")
        return
    
    # Create windows
    X, window_info = create_windows(df_processed)
    
    if len(X) == 0:
        st.error("❌ No valid windows could be created from the data")
        return
    
    # Make predictions
    with st.spinner("🔮 Making predictions..."):
        predictions = model.predict(X)
    
    # Display results
    st.header("📋 Prediction Results")
    
    # Create results dataframe
    results_df = pd.DataFrame({
        'Sequence Range': [info['seq_range'] for info in window_info],
        'Predicted Label': predictions,
        'Activity': [LABELS[label] for label in predictions]
    })
    
    # Display results table without index
    st.dataframe(results_df, use_container_width=True, hide_index=True)
    
    # Majority vote
    from collections import Counter
    majority_prediction = Counter(predictions).most_common(1)[0][0]
    majority_activity = LABELS[majority_prediction]
    
    # Display aggregated prediction
    st.subheader("🎯 Aggregated Prediction")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.info(f"**Majority Vote: {majority_activity}**")
    
    # Activity distribution chart
    st.subheader("📊 Activity Distribution")
    chart = create_activity_chart(predictions)
    st.plotly_chart(chart, use_container_width=True)
    
    # Download options
    st.subheader("💾 Download Results")
    
    # Prepare download data
    download_data = {
        'timestamp': datetime.now().isoformat(),
        'total_windows': len(predictions),
        'majority_prediction': {
            'label': int(majority_prediction),
            'activity': majority_activity
        },
        'individual_predictions': [
            {
                'sequence_range': info['seq_range'],
                'predicted_label': int(pred),
                'activity': LABELS[pred]
            }
            for info, pred in zip(window_info, predictions)
        ]
    }
    
    col1, col2 = st.columns(2)
    
    with col1:
        # CSV download
        csv_data = results_df.to_csv(index=False)
        st.download_button(
            label="📄 Download CSV",
            data=csv_data,
            file_name=f"activity_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
    
    with col2:
        # JSON download
        json_data = json.dumps(download_data, indent=2)
        st.download_button(
            label="📋 Download JSON",
            data=json_data,
            file_name=f"activity_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json"
        )
    

if __name__ == "__main__":
    main()
