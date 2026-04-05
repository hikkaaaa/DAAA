import streamlit as st
import requests
import pandas as pd

# 1. Page Config
st.set_page_config(page_title="ChurnGuard AI", layout="centered")
st.title("🛡️ ChurnGuard AI Analyst")
st.write("Enter a User ID to run a real-time risk assessment and generate an AI Rescue Memo.")

# 2. Load the User Data
# NOTE: You need to save your final test_df from Colab that contains all the features!
# E.g., in Colab run: test_df.to_csv('full_user_data.csv', index=False)
@st.cache_data
def load_data():
    # Load the CSV containing all the raw features (total_generations, etc.)
    return pd.read_csv("full_user_data.csv")

try:
    df = load_data()
except FileNotFoundError:
    st.error("⚠️ Please add 'full_user_data.csv' to the frontend folder.")
    st.stop()

# 3. The Search Bar & Button
user_id = st.text_input("🔍 Search User ID:", placeholder="e.g., user_d318c0bc-...")
analyze_button = st.button("Check User Risk")

# 4. Action when the button is clicked
if analyze_button and user_id:
    # Find the user in the dataframe
    user_row = df[df['user_id'] == user_id]
    
    if user_row.empty:
        st.warning(f"User '{user_id}' not found in the database.")
    else:
        with st.spinner("🧠 Analyzing risk and generating memo..."):
            # Extract only the exact features the FastAPI backend expects
            feature_cols = [
                "total_generations", "completed_generations", "nsfw_flags", 
                "active_lifespan_days", "failed_generations", "failure_rate", 
                "nsfw_rate", "generations_per_day", "high_frustration_flag", 
                "tourist_flag", "recent_7d_gens", "past_28d_gens", 
                "generation_velocity", "total_spent", "purchase_count", 
                "avg_purchase_amount", "plan_encoded", "country_encoded", 
                "total_payment_attempts", "failed_payments", "declined_cards", 
                "payment_failure_rate"
            ]
            
            # Convert that row into a dictionary to send to the API
            payload = user_row[feature_cols].iloc[0].to_dict()
            
            # Send the POST request to your FastAPI backend
            try:
                response = requests.post("http://localhost:8000/predict", json=payload)
                response.raise_for_status() # Check for errors
                result = response.json()
                
                # --- UI DISPLAY ---
                st.divider()
                st.subheader(f"Results for {user_id}")
                
                # --- Pretty User Data Display ---
                user_info = user_row.iloc[0]
                with st.container(border=True):
                    st.markdown("#### 👤 User Activity Overview")
                    
                    c1, c2, c3, c4 = st.columns(4)
                    c1.metric("Total Gens", int(user_info['total_generations']))
                    c2.metric("Failed Gens", int(user_info['failed_generations']))
                    c3.metric("Failure Rate", f"{user_info['failure_rate']:.1%}")
                    c4.metric("NSFW Flags", int(user_info['nsfw_flags']))
                        
                    st.divider()
                    
                    c5, c6, c7, c8 = st.columns(4)
                    c5.metric("Active Days", f"{user_info['active_lifespan_days']:.1f}")
                    c6.metric("Total Spent", f"${user_info['total_spent']:.2f}")
                    c7.metric("Declined Cards", int(user_info['declined_cards']))
                    c8.metric("Payment Fail Rate", f"{user_info['payment_failure_rate']:.1%}")
                
                st.markdown("#### 🤖 Predictive Assessment")
                
                col1, col2 = st.columns(2)
                
                # Display Status and color-code it
                status = result["status"]
                probability = result["probability"]
                
                with col1:
                    with st.container(border=True):
                        if status == "Safe":
                            st.success(f"**Status:** {status}")
                        else:
                            st.error(f"**Status:** {status}")
                        
                with col2:
                    with st.container(border=True):
                        st.metric(label="Churn Probability", value=f"{probability * 100:.1f}%")
                
                st.write("### 📝 AI Rescue Memo")
                st.info(result["rescue_memo"])
                
            except requests.exceptions.ConnectionError:
                st.error("🚨 Cannot connect to Backend. Is FastAPI running on port 8000?")
            except Exception as e:
                st.error(f"An error occurred: {e}")