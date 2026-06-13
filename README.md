# 🌱 AI-Powered Carbon Footprint Tracker

A Streamlit web application that estimates personal or organizational carbon footprint based on daily activities and consumption patterns. The app uses machine learning models for accurate predictions and provides both single-user and batch processing capabilities.

## Features

- **Single User Input**: Calculate carbon footprint from daily activities with an intuitive form
- **Batch Processing**: Upload CSV files to calculate footprints for multiple users or records
- **Model Flexibility**: Use a pre-trained server-side model or upload your own trained model
- **Fallback Calculation**: Manual calculation fallback when no model is available
- **Feature Alignment**: Automatically handles missing or extra columns in input data
- **Model Information**: View model details, feature importances, and pipeline steps
- **CSV Download**: Download sample CSV templates and prediction results

## What It Measures

The application calculates carbon emissions based on:
- **Electricity Usage** (kWh/day) - converts daily usage to CO₂ emissions
- **Car Travel** (km/day) - estimates emissions from vehicle use
- **Public Transport** (km/day) - lower emission option than private vehicles
- **Meat Consumption** (kg/week) - accounts for livestock carbon footprint
- **Waste Production** (kg/week) - emissions from waste generation

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download this repository:
```bash
git clone <repository-url>
cd streamlit_application
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Running the Application

Start the Streamlit app using:
```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

## File Structure

```
streamlit_application/
├── app.py                       # Main Streamlit application
├── model.pkl                    # Pre-trained ML model (optional)
├── carbon_feature_names.pkl     # Feature names from training (optional)
├── requirements.txt             # Python dependencies
├── styles/                      # Custom styling files
└── README.md                    # This file
```

## How to Use

### Single User Calculation

1. Open the application in your browser
2. Set your preferred output period (daily or weekly)
3. Fill in the form with your daily/weekly values:
   - Electricity usage per day
   - Car travel distance per day
   - Public transport distance per day
   - Meat consumption per week
   - Waste produced per week
4. Click "Calculate Carbon Footprint" to get your result

### Batch Processing

1. Download the sample CSV template from the sidebar
2. Fill in the CSV with multiple records using the same column format
3. Upload the CSV file using the "Upload CSV" section
4. View the preview and download the results with calculated carbon footprints

### Using a Custom Model

1. Train your own scikit-learn model with carbon emissions data
2. Save it as a pickle file (.pkl or .pickle)
3. In the sidebar, upload your model or ensure it's saved as `model.pkl` in the application directory
4. Check "Use server model.pkl if present" to use the local model

## Input Format

### CSV Format

Your CSV file should contain the following columns:

```
Electricity_kWh,Car_km,Public_Transport_km,Meat_kg,Waste_kg
10.5,20.0,10.0,3.0,5.0
8.0,15.0,5.0,2.5,4.5
```

### Default Features

- `Electricity_kWh`
- `Car_km`
- `Public_Transport_km`
- `Meat_kg`
- `Waste_kg`

## Calculation Method

The app uses one of two calculation methods:

### ML Model Prediction
If a trained model is available, it uses the model's prediction on aligned features for accurate CO₂ estimates.

### Manual Fallback Calculation
If no model is available, the app uses default emission coefficients:

| Factor | Coefficient | Unit |
|--------|------------|------|
| Electricity | 0.233 | kg CO₂ per kWh |
| Car Travel | 0.21 | kg CO₂ per km |
| Public Transport | 0.05 | kg CO₂ per km |
| Meat Consumption | 14.0 | kg CO₂ per kg |
| Waste | 0.25 | kg CO₂ per kg |

## Settings

### Sidebar Options

- **Output Period**: Choose to display results per day or per week
- **Upload Model**: Upload a custom trained model (pickle format)
- **Use Server Model**: Toggle to use the local `model.pkl` if available
- **Show Model Info**: Display model details, feature importances, and pipeline structure

## Tips for Reducing Your Carbon Footprint

- Reduce electricity consumption by using energy-efficient appliances
- Drive less by carpooling, using public transport, or biking
- Reduce meat consumption (vegetarian/vegan options have lower footprints)
- Minimize waste through recycling and proper waste management
- Use renewable energy sources when possible

## Dependencies

- **streamlit** - Web application framework
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning library for model operations

See `requirements.txt` for version specifications.

## Future Improvements

The application can be enhanced with:

- **Unit Selection**: Allow users to choose output units (kg CO₂, tonnes CO₂, lbs CO₂)
- **Visualizations**: Add bar charts showing carbon contributors and weekly vs daily breakdowns
- **User Profiles**: Implement user accounts and history tracking (requires backend/database)
- **Advanced Features**: Add more emission sources (flights, heating, water usage)
- **Comparison**: Show how user's footprint compares to national/global averages
- **Goals Tracking**: Allow users to set and track carbon reduction goals

## Model Details

### Expected Model Type
The application works with scikit-learn compatible models:
- Regression models (Linear, Ridge, Lasso, RandomForest, etc.)
- Pipeline models with multiple preprocessing steps
- Any model with `predict()` method and optional `feature_names_in_` attribute

### Feature Extraction
The app automatically extracts expected features from:
1. Model's `feature_names_in_` attribute (sklearn models)
2. Pipeline steps' features (for complex pipelines)
3. `carbon_feature_names.pkl` file
4. Default feature list as fallback

## Troubleshooting

### Model not loading
- Ensure the model file is a valid pickle file (.pkl or .pickle)
- Check that the model is compatible with scikit-learn
- Review error message in the Model Info section

### CSV prediction fails
- Verify CSV columns match expected features
- Check for missing or invalid numeric values
- Download the sample CSV template to verify correct format
- The app will fall back to manual calculation if model prediction fails

### Missing columns in CSV
- The app automatically fills missing columns with 0
- Extra columns are ignored
- A warning will display showing which columns were handled

## License

[Specify your license here]

## Contact & Support

For issues or suggestions, please contact the development team.

---

**Last Updated**: 2026-06-13

**Version**: 1.0
