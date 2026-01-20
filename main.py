from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import joblib
import numpy as np
import os
from datetime import datetime, timedelta

app = FastAPI()

# Enable CORS for React/Vercel
app.add_middleware(
    CORSMiddleware, 
    allow_origins=["*"], 
    allow_methods=["*"], 
    allow_headers=["*"]
)

df = None
rf_model = None

# Using a standard function name for Render/Uvicorn
def load_assets():
    global df, rf_model
    try:
        # OPTION 1: Loading the compressed Parquet file
        if os.path.exists("final_enriched_data.parquet"):
            df = pd.read_parquet("final_enriched_data.parquet")
            # Ensure date is in datetime format
            df['date'] = pd.to_datetime(df['date'])
            print("✅ Parquet Data Loaded")
        else:
            print("❌ Error: final_enriched_data.parquet not found")

        # Loading the AI Model
        if os.path.exists("aadhaar_model.pkl"):
            rf_model = joblib.load("aadhaar_model.pkl")
            print("✅ AI Engine Ready")
    except Exception as e:
        print(f"❌ Startup Error: {e}")

# Load data immediately
load_assets()

@app.get("/api/init-data")
def get_init():
    if df is None: return {"error": "Data not loaded"}
    states = sorted(df['state'].unique().tolist())
    state_dist_map = {s: sorted(df[df['state'] == s]['district'].unique().tolist()) for s in states}
    return {"states": states, "map": state_dist_map}

@app.get("/api/top-anomalies")
def get_top_anomalies():
    if df is None: return []
    hotspots = []
    unique_districts = df['district'].unique()
    
    for d in unique_districts:
        d_data = df[df['district'] == d]
        if len(d_data) < 5: continue
        
        recent = d_data['total_enrolment'].iloc[-1]
        mean = d_data['total_enrolment'].mean()
        std = d_data['total_enrolment'].std()
        
        z_score = (recent - mean) / std if std > 0 else 0
        
        hotspots.append({
            "district": d,
            "score": round(z_score, 2),
            "val": int(recent)
        })
    
    return sorted(hotspots, key=lambda x: x['score'], reverse=True)[:5]

@app.get("/api/detailed-analysis")
def get_analysis(state: str, district: str):
    if df is None: return {}
    loc_df = df if state == "All India" else df[df['state'] == state]
    if district != "All":
        loc_df = loc_df[loc_df['district'] == district]
    
    mean_val = loc_df['total_enrolment'].mean()
    std_val = loc_df['total_enrolment'].std()
    threshold = mean_val + (2.5 * (std_val if not pd.isna(std_val) else 0))
    anomalies = loc_df[loc_df['total_enrolment'] > threshold].sort_values('date', ascending=False)
    
    return {
        "total": int(loc_df['total_enrolment'].sum()),
        "avg": int(mean_val) if not pd.isna(mean_val) else 0,
        "anomaly_count": len(anomalies),
        "anomaly_list": anomalies[['date', 'district', 'total_enrolment']].head(8).to_dict('records')
    }

@app.get("/api/forecast")
def get_forecast(state: str, district: str):
    if df is None: return []
    loc_df = df[(df['state'] == state) & (df['district'] == district)].sort_values('date')
    if loc_df.empty: return []

    history = loc_df['total_enrolment'].tolist()
    current_lag = float(history[-1])
    roll_mean = float(np.mean(history[-7:]))
    
    forecast = []
    today = datetime.now()
    CAPACITY = 500

    for i in range(1, 8):
        day_label = (today + timedelta(days=i)).strftime("%a")
        # Ensure feats matches the feature count your model expects
        feats = np.array([[current_lag, roll_mean]]) 
        pred = rf_model.predict(feats)[0] if rf_model else current_lag * 1.02
        
        forecast.append({
            "day": day_label, 
            "demand": int(pred), 
            "centers": int(np.ceil(pred / CAPACITY))
        })
        current_lag = pred
        history.append(pred)
        roll_mean = float(np.mean(history[-7:]))

    return forecast

if __name__ == "__main__":
    import uvicorn
    # Important for Render to pick up the port
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)