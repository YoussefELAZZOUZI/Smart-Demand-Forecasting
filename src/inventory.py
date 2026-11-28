import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/processed/demand.csv"

TEST_DAYS = 30
FORECAST_HORIZON = 30
SERVICE_LEVEL = 0.95

LEAD_TIMES = {
    1: 3,
    2: 4,
    3: 2
}

BEST_MODELS = {
    1: "Moving Average",
    2: "Moving Average",
    3: "Random Forest"
}

FEATURE_COLUMNS = [
    "Lag_1",
    "Lag_7",
    "Lag_14",
    "Lag_28",
    "Rolling_Mean_7",
    "Rolling_Mean_14",
    "Rolling_Mean_28"
]


# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

df = df.sort_values(
    ["Product_ID", "Date"]
).reset_index(drop=True)


# ============================================================
# 3. CREATE HISTORICAL FEATURES
# ============================================================

def create_features(product_df):

    product_df = product_df.copy()

    product_df["Lag_1"] = product_df["Quantity"].shift(1)
    product_df["Lag_7"] = product_df["Quantity"].shift(7)
    product_df["Lag_14"] = product_df["Quantity"].shift(14)
    product_df["Lag_28"] = product_df["Quantity"].shift(28)

    product_df["Rolling_Mean_7"] = (
        product_df["Quantity"].shift(1).rolling(7).mean()
    )

    product_df["Rolling_Mean_14"] = (
        product_df["Quantity"].shift(1).rolling(14).mean()
    )

    product_df["Rolling_Mean_28"] = (
        product_df["Quantity"].shift(1).rolling(28).mean()
    )

    return product_df


# ============================================================
# 4. ACTION 08.1 — CALCULATE SAFETY STOCK
# ============================================================

safety_stock_results = []

for product_id in sorted(LEAD_TIMES):

    print("\n" + "=" * 60)
    print(f"PRODUCT {product_id} — SAFETY STOCK")
    print("=" * 60)

    product_df = df[
        df["Product_ID"] == product_id
    ].copy()

    product_df = product_df.sort_values("Date")

    featured_df = create_features(product_df)
    featured_df = featured_df.dropna().reset_index(drop=True)

    # Chronological split: final 30 days are test
    train_df = featured_df.iloc[:-TEST_DAYS].copy()
    test_df = featured_df.iloc[-TEST_DAYS:].copy()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["Quantity"]

    X_test = test_df[FEATURE_COLUMNS]
    actual = test_df["Quantity"].to_numpy()

    selected_model = BEST_MODELS[product_id]

    if selected_model == "Moving Average":

        predictions = (
            featured_df["Quantity"]
            .shift(1)
            .rolling(7)
            .mean()
            .iloc[-TEST_DAYS:]
            .to_numpy()
        )

    elif selected_model == "Random Forest":

        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

    else:
        raise ValueError("Unknown forecasting model.")

    # Actual minus predicted demand
    forecast_errors = actual - predictions

    lead_time = LEAD_TIMES[product_id]

    # Cumulative forecast errors over Lead Time windows
    cumulative_errors = (
        pd.Series(forecast_errors)
        .rolling(window=lead_time)
        .sum()
        .dropna()
        .to_numpy()
    )

    # Empirical 95th percentile
    error_percentile = np.quantile(
        cumulative_errors,
        SERVICE_LEVEL,
        method="higher"
    )

    safety_stock = int(
        np.ceil(max(0, error_percentile))
    )

    safety_stock_results.append({
        "Product_ID": product_id,
        "Selected_Model": selected_model,
        "Lead_Time_Days": lead_time,
        "Error_Windows": len(cumulative_errors),
        "Error_95th_Percentile": error_percentile,
        "Safety_Stock": safety_stock
    })


# ============================================================
# 5. ACTION 08.2 — RECURSIVE FUTURE FORECAST
# ============================================================

def forecast_future(product_df, product_id):

    history = (
        product_df["Quantity"]
        .astype(float)
        .tolist()
    )

    selected_model = BEST_MODELS[product_id]

    predictions = []

    # Train Random Forest on all available historical data
    if selected_model == "Random Forest":

        featured_df = create_features(product_df)
        featured_df = featured_df.dropna().reset_index(drop=True)

        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )

        model.fit(
            featured_df[FEATURE_COLUMNS],
            featured_df["Quantity"]
        )

    for day in range(FORECAST_HORIZON):

        if selected_model == "Moving Average":

            prediction = np.mean(history[-7:])

        elif selected_model == "Random Forest":

            current_features = pd.DataFrame([{
                "Lag_1": history[-1],
                "Lag_7": history[-7],
                "Lag_14": history[-14],
                "Lag_28": history[-28],
                "Rolling_Mean_7": np.mean(history[-7:]),
                "Rolling_Mean_14": np.mean(history[-14:]),
                "Rolling_Mean_28": np.mean(history[-28:])
            }])

            prediction = model.predict(current_features)[0]

        else:
            raise ValueError("Unknown forecasting model.")

        # Demand cannot be negative
        prediction = max(0, float(prediction))

        predictions.append(prediction)

        # Use prediction as input for the next forecast day
        history.append(prediction)

    return predictions


# ============================================================
# 6. CALCULATE LEAD-TIME DEMAND AND REORDER POINT
# ============================================================

inventory_results = []

# Use the Safety Stock calculated in Action 08.1
safety_stock_df = pd.DataFrame(safety_stock_results)

for product_id in sorted(LEAD_TIMES):

    print("\n" + "=" * 60)
    print(f"PRODUCT {product_id} — REORDER POINT")
    print("=" * 60)

    product_df = df[
        df["Product_ID"] == product_id
    ].copy()

    product_df = product_df.sort_values("Date")

    selected_model = BEST_MODELS[product_id]
    lead_time = LEAD_TIMES[product_id]

    safety_stock = int(
        safety_stock_df.loc[
            safety_stock_df["Product_ID"] == product_id,
            "Safety_Stock"
        ].iloc[0]
    )

    # Generate 30-day recursive forecast
    predictions = forecast_future(
        product_df,
        product_id
    )

    average_daily_forecast = np.mean(predictions)

    # Sum forecasts for the first Lead Time days
    lead_time_demand = int(
        np.ceil(sum(predictions[:lead_time]))
    )

    # Reorder Point = Lead-Time Demand + Safety Stock
    reorder_point = lead_time_demand + safety_stock

    inventory_results.append({
        "Product_ID": product_id,
        "Selected_Model": selected_model,
        "Lead_Time_Days": lead_time,
        "Average_Daily_Forecast": average_daily_forecast,
        "Lead_Time_Demand": lead_time_demand,
        "Safety_Stock": safety_stock,
        "Reorder_Point": reorder_point
    })


# ============================================================
# 7. DISPLAY ACTION 08.1 RESULTS
# ============================================================

print("\n" + "=" * 85)
print("SAFETY STOCK CALCULATION — 95% SERVICE LEVEL")
print("=" * 85)

display_safety_stock = safety_stock_df.copy()

display_safety_stock["Error_95th_Percentile"] = (
    display_safety_stock["Error_95th_Percentile"].round(2)
)

print(display_safety_stock.to_string(index=False))


# ============================================================
# 8. DISPLAY ACTION 08.2 RESULTS
# ============================================================

results_df = pd.DataFrame(inventory_results)

results_df["Average_Daily_Forecast"] = (
    results_df["Average_Daily_Forecast"].round(2)
)

print("\n" + "=" * 85)
print("LEAD-TIME DEMAND AND REORDER POINT")
print("=" * 85)

print(results_df.to_string(index=False))


# ============================================================
# 9. ACTION 08.3 — REPLENISHMENT QUANTITY
# ============================================================

# Simulated inventory data (not from Kaggle)
SIMULATED_INVENTORY = {
    1: {
        "Current_Stock": 50,
        "Incoming_Orders": 0
    },
    2: {
        "Current_Stock": 260,
        "Incoming_Orders": 0
    },
    3: {
        "Current_Stock": 35,
        "Incoming_Orders": 10
    }
}

# Start with approved Reorder Points
replenishment_df = results_df[
    ["Product_ID", "Reorder_Point", "Safety_Stock"]
].copy()

# Add simulated stock and incoming orders
replenishment_df["Current_Stock"] = (
    replenishment_df["Product_ID"].map(
        lambda product_id:
        SIMULATED_INVENTORY[product_id]["Current_Stock"]
    )
)

replenishment_df["Incoming_Orders"] = (
    replenishment_df["Product_ID"].map(
        lambda product_id:
        SIMULATED_INVENTORY[product_id]["Incoming_Orders"]
    )
)

# Calculate Inventory Position
replenishment_df["Inventory_Position"] = (
    replenishment_df["Current_Stock"]
    + replenishment_df["Incoming_Orders"]
)

# Calculate Replenishment Quantity
replenishment_df["Replenishment_Quantity"] = (
    replenishment_df["Reorder_Point"]
    - replenishment_df["Inventory_Position"]
).clip(lower=0).astype(int)

# Display final inventory plan
final_columns = [
    "Product_ID",
    "Current_Stock",
    "Incoming_Orders",
    "Inventory_Position",
    "Reorder_Point",
    "Replenishment_Quantity"
]

print("\n" + "=" * 85)
print("REPLENISHMENT PLANNING — ACTION 08.3")
print("=" * 85)

print(
    replenishment_df[final_columns].to_string(index=False)
)

print("\nAction 08.1 completed successfully.")
print("Action 08.2 completed successfully.")
print("Action 08.3 completed successfully.")

# Save final inventory results for the dashboard
replenishment_df.to_csv(
    "data/processed/inventory.csv",
    index=False
)

print("Inventory results saved successfully.")