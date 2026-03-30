# ─────────────────────────────────────────────────────────────
# EnvirologApp — ML Forecaster for node-1
# Model: XGBoost  |  Targets: Temperature, Humidity, Air Quality
# ─────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split



#from sqlalchemy import create_engine


   
def retrain(csv_path="c:\\Users\\dell\\OneDrive\\Desktop\\files\\data\\data.csv"):

    df = pd.read_csv(csv_path)

    #engine = create_engine("mysql+pymysql://user:password@localhost/sensor_db")
    #df = pd.read_sql("SELECT * FROM node1_data", engine)

    df["Timestamp"] = pd.to_datetime(df["Timestamp"]) # parse timestamps
    df = df.sort_values("Timestamp").reset_index(drop=True)

    print(f" rows: {len(df)}")


    # ── STEP 2: Create lag features ───────────────────────────────
    # The model learns from the previous 3 readings to predict the next.
    targets = ["Temperature (°C)", "Humidity (%)", "Air Quality"]

    for col in targets:
        df[f"{col}_lag1"] = df[col].shift(1)   # value 1 step ago
        df[f"{col}_lag2"] = df[col].shift(2)   # value 2 steps ago
        df[f"{col}_lag3"] = df[col].shift(3)   # value 3 steps ago
        df[f"{col}_lag4"] = df[col].shift(4)   # value 4 steps ago
        df[f"{col}_lag5"] = df[col].shift(5)   # value 5 steps ago

    df = df.dropna().reset_index(drop=True)    # remove rows with missing lags


    # ── STEP 3: Split features (X) and targets (y) ───────────────
    feature_cols = [c for c in df.columns if "lag" in c]
    X = df[feature_cols]
    y = df[targets]

    print(f"Features: {feature_cols}")


    # ── STEP 4: Train / test split (last 20% = test) ─────────────

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )


    # ── STEP 5: Train XGBoost model ───────────────────────────────
    # MultiOutputRegressor trains one XGBoost per target column.
    model = MultiOutputRegressor(
        xgb.XGBRegressor(n_estimators=400, max_depth=4,
                        learning_rate=0.1, random_state=42)
    )
    model.fit(X_train, y_train)
    print("Training done!")


    # ── STEP 6: Evaluate on test set ──────────────────────────────
    preds = model.predict(X_test)
    mae   = mean_absolute_error(y_test, preds, multioutput="raw_values")

    print("\n── Test MAE ──────────────────────────────────")

    for i in range(len(targets)):
        print(f"{targets[i]} MAE = {mae[i]:.3f}")

    # ── STEP 7: Forecast next 40 readings with timestamps ─────────
    # Average time gap between readings = ~2 seconds.

    avg_gap_seconds = df["Timestamp"].diff().dropna().dt.total_seconds().mean()
    last_time       = df["Timestamp"].iloc[-1]   # last known timestamp
    history         = df[targets].values.tolist()

    future_preds = []
    for step in range(40):
        # Build one feature row from last 5 readings
        row = []
        for col_idx in range(len(targets)):
            row += [history[-1][col_idx],   # lag1
                    history[-2][col_idx],   # lag2
                    history[-3][col_idx],   # lag3
                    history[-4][col_idx],   # lag5
                    history[-5][col_idx]]   # lag5

        pred      = model.predict([row])[0]
        pred_time = last_time + pd.Timedelta(seconds=avg_gap_seconds * (step + 1))

        history.append(pred.tolist())
        future_preds.append({
            "Step":              step + 1,
            "Predicted Time":    pred_time.strftime("%Y-%m-%d %H:%M:%S"),
            "Temperature (°C)":  round(pred[0], 2),
            "Humidity (%)":      round(pred[1], 2),
            "Air Quality":       round(pred[2], 1),
        })

    future_df = pd.DataFrame(future_preds).set_index("Step")

    print("\n── Next 40 Forecasted Readings (node-1) ────────────────────────────")
    print(future_df.to_string())


    # ── STEP 8: Save model ───────────────────────────────────────
    
    joblib.dump(model, "node1_model.pkl")
    joblib.dump(feature_cols, "node1_features.pkl")

    print("\nModel saved as node1_model.pkl")