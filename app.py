import gradio as gr
import joblib
import pandas as pd
import numpy as np

# Load model and encoders
model = joblib.load("xgboost_model.pkl")
label_encoders = joblib.load("label_encoders.pkl")


def predict_yield(
    crop,
    crop_year,
    season,
    state,
    area,
    annual_rainfall,
    fertilizer,
    pesticide,
    avg_temperature,
    max_temperature,
    min_temperature
):

    # Feature Engineering
    temp_range = max_temperature - min_temperature
    fertilizer_per_area = fertilizer / (area + 1)
    pesticides_per_area = pesticide / (area + 1)
    area_log = np.log1p(area)
    years_from_2000 = crop_year - 2000

    # Encode categorical columns
    crop_encoded = label_encoders["crop"].transform([crop])[0]
    season_encoded = label_encoders["season"].transform([season])[0]
    state_encoded = label_encoders["state"].transform([state])[0]

    input_df = pd.DataFrame({
        "crop": [crop_encoded],
        "crop_year": [crop_year],
        "season": [season_encoded],
        "state": [state_encoded],
        "area": [area],
        "annual_rainfall": [annual_rainfall],
        "fertilizer": [fertilizer],
        "pesticide": [pesticide],
        "avg_temperature": [avg_temperature],
        "max_temperature": [max_temperature],
        "min_temperature": [min_temperature],
        "temp_range": [temp_range],
        "ferilizer_per_area": [fertilizer_per_area],
        "pesticides_per_area": [pesticides_per_area],
        "area_log": [area_log],
        "years_from_2000": [years_from_2000]
    })

    prediction = model.predict(input_df)[0]

    return f"Predicted Crop Yield: {prediction:.2f}"


crop_choices = label_encoders["crop"].classes_.tolist()
season_choices = label_encoders["season"].classes_.tolist()
state_choices = label_encoders["state"].classes_.tolist()

demo = gr.Interface(
    fn=predict_yield,
    inputs=[
        gr.Dropdown(crop_choices, label="Crop"),
        gr.Number(value=2020, label="Crop Year"),
        gr.Dropdown(season_choices, label="Season"),
        gr.Dropdown(state_choices, label="State"),
        gr.Number(value=1000, label="Area"),
        gr.Number(value=1500, label="Annual Rainfall"),
        gr.Number(value=50000, label="Fertilizer"),
        gr.Number(value=1000, label="Pesticide"),
        gr.Number(value=25, label="Average Temperature"),
        gr.Number(value=30, label="Maximum Temperature"),
        gr.Number(value=20, label="Minimum Temperature"),
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="Crop Yield Prediction",
    description="Predict crop yield using an XGBoost model."
)

demo.launch()