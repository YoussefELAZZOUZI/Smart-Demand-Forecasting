
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = "data/processed/demand.csv"

TEST_DAYS = 30
MOVING_AVERAGE_WINDOW = 7

RANDOM_STATE = 42


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

required_columns = ["Date", "Product_ID", "Quantity"]

if not all(column in df.columns for column in required_columns):
    raise ValueError("Dataset is missing required columns.")

if df[required_columns].isnull().any().any():
    raise ValueError("Dataset contains missing values.")

if df.duplicated(["Product_ID", "Date"]).any():
    raise ValueError("Duplicate product-date records detected.")

df = df.sort_values(
    ["Product_ID", "Date"]
).reset_index(drop=True)


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

def create_features(product_df):

    product_df = product_df.copy()

    # Historical demand (Lag Features)
    product_df["Lag_1"] = product_df["Quantity"].shift(1)
    product_df["Lag_7"] = product_df["Quantity"].shift(7)
    product_df["Lag_14"] = product_df["Quantity"].shift(14)
    product_df["Lag_28"] = product_df["Quantity"].shift(28)

    # Historical rolling averages
    # shift(1) prevents using the current day's sales.

    product_df["Rolling_Mean_7"] = (
        product_df["Quantity"]
        .shift(1)
        .rolling(window=7)
        .mean()
    )

    product_df["Rolling_Mean_14"] = (
        product_df["Quantity"]
        .shift(1)
        .rolling(window=14)
        .mean()
    )

    product_df["Rolling_Mean_28"] = (
        product_df["Quantity"]
        .shift(1)
        .rolling(window=28)
        .mean()
    )

    return product_df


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
# 4. TRAIN AND EVALUATE EACH PRODUCT
# ============================================================

results = []

products = sorted(df["Product_ID"].unique())

for product_id in products:

    print("\n" + "=" * 60)
    print(f"PRODUCT {product_id}")
    print("=" * 60)

    # Select one product
    product_df = df[
        df["Product_ID"] == product_id
    ].copy()

    product_df = product_df.sort_values("Date")

    # Verify daily chronological continuity
    date_differences = product_df["Date"].diff().dropna()

    if not (date_differences == pd.Timedelta(days=1)).all():
        raise ValueError(
            f"Product {product_id} does not have continuous daily dates."
        )

    # Create features independently for this product
    product_df = create_features(product_df)

    # Remove rows without sufficient historical information
    product_df = product_df.dropna().reset_index(drop=True)

    if len(product_df) <= TEST_DAYS:
        raise ValueError(
            f"Not enough observations for Product {product_id}."
        )

    # Strict chronological split:
    # Last 30 observations = Test
    train_df = product_df.iloc[:-TEST_DAYS].copy()
    test_df = product_df.iloc[-TEST_DAYS:].copy()

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["Quantity"]

    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["Quantity"]

    print("Training observations:", len(train_df))
    print("Testing observations:", len(test_df))

    print(
        "Test period:",
        test_df["Date"].min().date(),
        "to",
        test_df["Date"].max().date()
    )


    # ========================================================
    # 5. MOVING AVERAGE BASELINE
    # ========================================================

    # Prediction for each day uses the previous 7 actual days.
    moving_average_predictions = (
        product_df["Quantity"]
        .shift(1)
        .rolling(window=MOVING_AVERAGE_WINDOW)
        .mean()
        .iloc[-TEST_DAYS:]
        .to_numpy()
    )

    moving_average_mae = mean_absolute_error(
        y_test,
        moving_average_predictions
    )

    moving_average_rmse = np.sqrt(
        mean_squared_error(
            y_test,
            moving_average_predictions
        )
    )

    results.append({
        "Product_ID": product_id,
        "Model": "Moving Average",
        "MAE": moving_average_mae,
        "RMSE": moving_average_rmse
    })


    # ========================================================
    # 6. RANDOM FOREST REGRESSOR
    # ========================================================

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    # Train only on observations before the test period
    model.fit(X_train, y_train)

    # Predict the final 30 days
    rf_predictions = model.predict(X_test)

    rf_mae = mean_absolute_error(
        y_test,
        rf_predictions
    )

    rf_rmse = np.sqrt(
        mean_squared_error(
            y_test,
            rf_predictions
        )
    )

    results.append({
        "Product_ID": product_id,
        "Model": "Random Forest",
        "MAE": rf_mae,
        "RMSE": rf_rmse
    })


# ============================================================
# 7. DISPLAY FINAL EVALUATION RESULTS
# ============================================================

results_df = pd.DataFrame(results)

results_df["MAE"] = results_df["MAE"].round(3)
results_df["RMSE"] = results_df["RMSE"].round(3)

print("\n" + "=" * 70)
print("FINAL FORECASTING EVALUATION")
print("=" * 70)

print(
    results_df.to_string(index=False)
)

print("\nForecasting evaluation completed successfully.")

