import os
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv

# 1. Setup & Load Environment
load_dotenv()  # This loads the keys from your .env file
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI(title="ChurnGuard AI Logic Engine")

# 2. Load the trained "Brain" (XGBoost)
# Ensure your .pkl file is in the same folder as this script
MODEL_PATH = "churn_prediction_model.pkl"
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None

# 3. Define the Data Structure (What the API expects to receive)
class UserStats(BaseModel):
    # These must match the columns in X_train_cols from your Colab
    total_generations: float
    completed_generations: float
    nsfw_flags: float
    active_lifespan_days: float
    failed_generations: float
    failure_rate: float
    nsfw_rate: float
    generations_per_day: float
    high_frustration_flag: int
    tourist_flag: int
    recent_7d_gens: float
    past_28d_gens: float
    generation_velocity: float
    total_spent: float
    purchase_count: float
    avg_purchase_amount: float
    plan_encoded: int
    country_encoded: int
    total_payment_attempts: float
    failed_payments: float
    declined_cards: float
    payment_failure_rate: float

# 4. The Prediction Endpoint
@app.post("/predict")
async def get_prediction(stats: UserStats):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded on server.")

    # Convert incoming data to DataFrame for the model
    input_data = pd.DataFrame([stats.dict()])
    
    expected_cols = [
        'total_generations', 'completed_generations', 'nsfw_flags', 'active_lifespan_days', 
        'nsfw_rate', 'generations_per_day', 'high_frustration_flag', 'tourist_flag', 
        'total_spent', 'purchase_count', 'avg_purchase_amount', 'plan_encoded', 
        'country_encoded', 'total_payment_attempts', 'failed_payments', 'declined_cards', 
        'payment_failure_rate', 'recent_7d_gens', 'past_28d_gens', 'generation_velocity'
    ]
    model_input = input_data[expected_cols]
    
    # Get Probability and Prediction
    # 0: Not Churned, 1: Vol Churn, 2: Invol Churn
    prediction = int(model.predict(model_input)[0])
    probability = float(model.predict_proba(model_input)[0].max())

    status_map = {0: "Safe", 1: "Voluntary Churn Risk", 2: "Involuntary Churn Risk"}
    current_status = status_map[prediction]

    # 5. The "Rescue Memo" (OpenAI Integration)
    try:
        prompt = f"""
        Act as a retention specialist for a high-growth AI startup. 
        Analyze this user profile and write a 2-sentence 'Rescue Memo' for the account manager.
        
        DATA:
        - Status: {current_status} (Certainty: {probability:.1%})
        - Usage: {stats.total_generations} total gens, {stats.generations_per_day} per day.
        - Friction: {stats.failed_payments} failed payments, {stats.declined_cards} declined cards.
        - NSFW Flags: {stats.nsfw_flags}
        
        INSTRUCTIONS:
        - If Voluntary Churn: Identify if it's due to lack of usage or NSFW frustration.
        - If Involuntary Churn: Focus on the payment failure specific to their {stats.declined_cards} declined cards.
        - Tone: Professional, urgent, and data-driven.
        """

        response = client.chat.completions.create(
            model="gpt-4o-mini", # Cheaper and faster for hackathons
            messages=[{"role": "system", "content": "You are a helpful business analyst."},
                      {"role": "user", "content": prompt}]
        )
        memo = response.choices[0].message.content
    except Exception as e:
        memo = f"AI Memo generation failed: {str(e)}"

    return {
        "prediction": prediction,
        "status": current_status,
        "probability": round(probability, 4),
        "rescue_memo": memo
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)