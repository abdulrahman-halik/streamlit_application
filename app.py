import streamlit as st
import pandas as pd
import pickle
from pathlib import Path
import traceback
from typing import List, Optional, Any

# ------------------- Paths -------------------
MODEL_PATH = Path(__file__).parent / "model.pkl"
FEATURE_NAMES_PKL = Path(__file__).parent / "carbon_feature_names.pkl"

# ------------------- App-wide constants -------------------
DEFAULT_FEATURES = ["Electricity_kWh", "Car_km", "Public_Transport_km", "Meat_kg", "Waste_kg"]

# ------------------- Helpers -------------------
@st.cache_data
def sample_csv_bytes(cols: List[str]) -> bytes:
    df = pd.DataFrame([{c: 0 for c in cols}])
    return df.to_csv(index=False).encode("utf-8")


def align_input_df(df: pd.DataFrame, expected: List[str]) -> pd.DataFrame:
    # Ensure columns exist in expected order. Fill missing with 0 and drop extras.
    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected]
    if missing:
        st.warning(f"Missing columns detected and filled with 0: {missing}")
        for c in missing:
            df[c] = 0
    if extra:
        st.info(f"Ignoring extra columns from input: {extra}")
        df = df[[c for c in df.columns if c in expected]]
    return df.reindex(columns=expected)


@st.cache_resource
def load_model_from_path(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    try:
        with open(path, "rb") as f:
            model = pickle.load(f)
        return model
    except Exception:
        return None


def extract_expected_feature_names(model: Optional[Any]) -> List[str]:
    # Try from model first, then feature pkl, then default
    if model is None:
        if FEATURE_NAMES_PKL.exists():
            try:
                with open(FEATURE_NAMES_PKL, "rb") as f:
                    names = pickle.load(f)
                    if isinstance(names, (list, tuple)):
                        return list(names)
            except Exception:
                pass
        return DEFAULT_FEATURES

    # If sklearn-like model
    try:
        if hasattr(model, "feature_names_in_"):
            return list(model.feature_names_in_)
        # Pipeline handling
        from sklearn.pipeline import Pipeline  # type: ignore
        if isinstance(model, Pipeline):
            for _, step in reversed(model.steps):
                if hasattr(step, "feature_names_in_"):
                    return list(step.feature_names_in_)
    except Exception:
        pass

    if FEATURE_NAMES_PKL.exists():
        try:
            with open(FEATURE_NAMES_PKL, "rb") as f:
                names = pickle.load(f)
                if isinstance(names, (list, tuple)):
                    return list(names)
        except Exception:
            pass

    return DEFAULT_FEATURES


# ------------------- Manual calculation (fallback) -------------------
MANUAL_COEFF = {
    "Electricity_kWh": 0.233,   # kgCO2 per kWh
    "Car_km": 0.21,             # kgCO2 per km
    "Public_Transport_km": 0.05,# kgCO2 per km
    "Meat_kg": 14.0,            # kgCO2 per kg meat (weekly)
    "Waste_kg": 0.25            # kgCO2 per kg waste (weekly)
}


def manual_predict(df: pd.DataFrame, output_period: str) -> pd.Series:
    weekly = (
        df["Electricity_kWh"] * MANUAL_COEFF["Electricity_kWh"] * 7
        + df["Car_km"] * MANUAL_COEFF["Car_km"] * 7
        + df["Public_Transport_km"] * MANUAL_COEFF["Public_Transport_km"] * 7
        + df["Meat_kg"] * MANUAL_COEFF["Meat_kg"]
        + df["Waste_kg"] * MANUAL_COEFF["Waste_kg"]
    )
    return weekly if output_period == "per week" else weekly / 7.0


# ------------------- App Start -------------------
st.set_page_config(page_title="Carbon Footprint Tracker", layout="centered")
st.title("🌱 AI-Powered Carbon Footprint Tracker")
st.write("Estimate your daily or weekly carbon footprint. Enter single-user values or upload a CSV for batch calculations.")

# Sidebar: model and settings
with st.sidebar:
    st.header("Settings & Model")
    output_period = st.selectbox("Output period", ["per day", "per week"], index=0)
    model_file = st.file_uploader("Upload a trained model (pickle) (optional)", type=["pkl", "pickle"])
    use_local_model = st.checkbox("Use server model.pkl if present", value=True)
    show_model_info = st.checkbox("Show model info", value=True)

    st.markdown("---")
    st.markdown("**Download a sample CSV with required columns:**")

# Try to load a server-side model if available and requested
server_model = load_model_from_path(MODEL_PATH) if use_local_model else None
# If user uploaded a model, try to load it too
uploaded_model = None
if model_file is not None:
    try:
        uploaded_model = pickle.load(model_file)
    except Exception:
        st.sidebar.error("Uploaded model could not be loaded. Make sure it's a valid pickle of a sklearn-like model.")

# Priority: uploaded_model > server_model
model = uploaded_model or server_model
expected_features = extract_expected_feature_names(model)

# Sidebar: sample CSV download
with st.sidebar:
    st.download_button(
        "Download sample CSV",
        sample_csv_bytes(expected_features),
        file_name="sample_input.csv",
        mime="text/csv",
    )

if show_model_info:
    with st.expander("Model info", expanded=False):
        if model is None:
            st.write("No model loaded — using manual calculation fallback.")
        else:
            st.write(f"Model type: {type(model)}")
            try:
                from sklearn.pipeline import Pipeline  # type: ignore
                if hasattr(model, "steps"):
                    st.write("Pipeline steps:")
                    for name, step in model.steps:
                        st.write(f"- {name}: {type(step)}")
            except Exception:
                pass
            st.write("Expected features (used to align inputs):")
            st.write(expected_features)

            # If model provides feature importance, show a small table
            try:
                if hasattr(model, "feature_importances_"):
                    import numpy as np
                    fi = list(model.feature_importances_)
                    feature_names = extract_expected_feature_names(model)
                    fi_df = pd.DataFrame({"feature": feature_names, "importance": fi}).sort_values("importance", ascending=False)
                    st.write("Feature importances:")
                    st.table(fi_df)
            except Exception:
                pass

# ------------------- Single Input Form -------------------
with st.form("single_input_form"):
    st.subheader("Single User Input")
    st.write("Electricity, car, public transport inputs are per day. Meat and waste are per week.")
    electricity = st.number_input("Electricity Usage (kWh/day)", 0.0, 10000.0, 10.0, step=1.0)
    car = st.number_input("Car Travel (km/day)", 0.0, 10000.0, 20.0, step=1.0)
    public_transport = st.number_input("Public Transport (km/day)", 0.0, 10000.0, 10.0, step=1.0)
    meat = st.number_input("Meat Consumption (kg/week)", 0.0, 1000.0, 3.0, step=0.1)
    waste = st.number_input("Waste Produced (kg/week)", 0.0, 1000.0, 5.0, step=0.1)
    submitted = st.form_submit_button("Calculate Carbon Footprint")

    if submitted:
        raw_input = {
            "Electricity_kWh": electricity,
            "Car_km": car,
            "Public_Transport_km": public_transport,
            "Meat_kg": meat,
            "Waste_kg": waste,
        }
        try:
            input_df = pd.DataFrame([raw_input])

            if model:
                input_df_aligned = align_input_df(input_df.copy(), expected_features)
                try:
                    prediction = model.predict(input_df_aligned)
                    footprint = float(prediction[0])
                except Exception:
                    st.exception(traceback.format_exc())
                    st.error("Model prediction failed — falling back to manual calculation.")
                    footprint = float(manual_predict(input_df_aligned, output_period).iloc[0])
            else:
                footprint = float(manual_predict(input_df.copy(), output_period).iloc[0])

            st.success(f"Estimated Carbon Footprint: {footprint:.2f} kg CO₂ ({output_period})")
        except Exception:
            st.error("Failed to calculate footprint:")
            st.text(traceback.format_exc())

# ------------------- CSV Batch Input -------------------
st.subheader("Batch Input via CSV")
st.write(f"CSV should contain columns: {expected_features}")
uploaded_file = st.file_uploader("Upload CSV", type=["csv"], key="csv_uploader")
if uploaded_file:
    try:
        df = pd.read_csv(uploaded_file)
        st.write("Uploaded Data Preview:")
        st.dataframe(df.head())

        df_aligned = align_input_df(df.copy(), expected_features)

        if model:
            try:
                predictions = model.predict(df_aligned)
                predictions = pd.Series(predictions, name="Carbon_Footprint_kgCO2")
            except Exception:
                st.exception(traceback.format_exc())
                st.error("Model prediction failed for batch — using manual calculation fallback.")
                predictions = manual_predict(df_aligned, output_period)
        else:
            predictions = manual_predict(df_aligned, output_period)

        df_out = df.copy()
        df_out["Carbon_Footprint_kgCO2"] = predictions
        st.success("Carbon footprint calculated!")
        st.dataframe(df_out.head())

        csv_bytes = df_out.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Predictions as CSV",
            csv_bytes,
            file_name="carbon_footprint_predictions.csv",
            mime="text/csv",
        )

    except Exception:
        st.error("Failed to process CSV:")
        st.text(traceback.format_exc())

# ------------------- Tips and Next Steps -------------------
st.markdown("**Tip:** Reduce electricity use, drive less, eat less meat, and manage waste to lower your carbon footprint. 🌍")
st.markdown("---")
st.write("**Next improvements you can add:**")
st.write("- Allow the model to output units and let user choose units (kg CO2, tonnes CO2).")
st.write("- Add visualizations (bar chart of contributors, weekly vs daily breakdown).")
st.write("- Add user profiles and history saving (requires backend/database).")