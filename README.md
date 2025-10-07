# Activity Classifier Web Application

A Streamlit web application for classifying human activities from accelerometer data using a trained Random Forest model.

## Features

- 📁 **File Upload**: Support for CSV and Excel files
- ✏️ **Manual Input**: Interactive form for manual data entry
- 🔧 **Data Preprocessing**: Automatic handling of missing values using mode
- 🏃‍♂️ **Activity Classification**: Predicts 8 different activities
- 📊 **Visualization**: Interactive charts and data previews
- 💾 **Export Results**: Download predictions in CSV and JSON formats
- 🎯 **Majority Voting**: Aggregated predictions across multiple windows

## Supported Activities

1. Unknown Activity
2. Working at Computer
3. Standing Up, Walking and Going up/down stairs
4. Standing
5. Walking
6. Going Up/Down Stairs
7. Walking and Talking with Someone
8. Talking while Standing

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

2. Ensure your trained model file `activity_classifier.pkl` is in the same directory as `app.py`

## Usage

1. Run the Streamlit application:
```bash
streamlit run app.py
```

2. Open your browser and navigate to the provided local URL (typically `http://localhost:8501`)

3. Upload a CSV or Excel file with columns: `seq`, `x`, `y`, `z`

4. View predictions and download results

## Input Data Format

Your uploaded file should contain:
- `seq`: Sequential number (optional, will be ignored for predictions)
- `x`: X-axis accelerometer reading
- `y`: Y-axis accelerometer reading  
- `z`: Z-axis accelerometer reading
- `label`: Activity label (optional, will be removed if present)

The application processes data in windows of 104 samples (2 seconds at 52 Hz) and extracts 18 features per window for classification.

## Output Format

The application provides:
- Individual predictions for each 104-sample window
- Aggregated prediction using majority voting
- Interactive visualizations
- Downloadable results in CSV and JSON formats

## Requirements

- Python 3.7+
- See `requirements.txt` for complete dependency list
