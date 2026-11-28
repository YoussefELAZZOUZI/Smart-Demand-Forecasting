import pandas as pd
import numpy as np
import streamlit as st

from sklearn.ensemble import RandomForestRegressor


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="MiniStore | Smart Inventory",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. LOAD DATA
# ============================================================

DATA_PATH = "data/processed/demand.csv"


@st.cache_data
def load_data():

    data = pd.read_csv(
        DATA_PATH,
        parse_dates=["Date"]
    )

    required_columns = [
        "Date",
        "Product_ID",
        "Quantity"
    ]

    if not all(
        column in data.columns
        for column in required_columns
    ):
        raise ValueError("Dataset is missing required columns.")

    return data


try:
    df = load_data()

except Exception as error:
    st.error(f"Unable to load dataset: {error}")
    st.stop()


# ============================================================
# LOAD INVENTORY DATA
# ============================================================

INVENTORY_PATH = "data/processed/inventory.csv"


@st.cache_data
def load_inventory():

    inventory = pd.read_csv(INVENTORY_PATH)

    required_columns = [
        "Product_ID",
        "Reorder_Point",
        "Current_Stock",
        "Incoming_Orders",
        "Inventory_Position",
        "Replenishment_Quantity"
    ]

    if not all(
        column in inventory.columns
        for column in required_columns
    ):
        raise ValueError(
            "Inventory file is missing required columns."
        )

    return inventory


try:
    inventory_df = load_inventory()

except Exception as error:
    st.error(f"Unable to load inventory data: {error}")
    st.stop()


# ============================================================
# 3. SIDEBAR
# ============================================================

st.sidebar.title("📦 MiniStore")

st.sidebar.caption(
    "Smart Demand Forecasting & Replenishment Planning"
)

st.sidebar.divider()

products = sorted(df["Product_ID"].unique())

selected_product = st.sidebar.selectbox(
    "Select Product",
    products
)

st.sidebar.divider()

st.sidebar.caption(
    "Academic Project | Artificial Intelligence & Data Science"
)


# ============================================================
# 4. MAIN HEADER
# ============================================================

st.title("MiniStore Dashboard")

st.markdown(
    "### Smart Demand Forecasting & Inventory Planning System"
)

st.caption(
    "Monitor historical demand, forecasting performance, "
    "and inventory replenishment decisions."
)

st.divider()


# ============================================================
# 5. FILTER SELECTED PRODUCT
# ============================================================

product_data = df[
    df["Product_ID"] == selected_product
].copy()

product_data = product_data.sort_values("Date")

# ============================================================
# FUTURE FORECAST FUNCTION
# ============================================================

def generate_future_forecast(product_df, product_id):

    history = (
        product_df["Quantity"]
        .astype(float)
        .tolist()
    )

    best_models = {
        1: "Moving Average",
        2: "Moving Average",
        3: "Random Forest"
    }

    feature_columns = [
        "Lag_1",
        "Lag_7",
        "Lag_14",
        "Lag_28",
        "Rolling_Mean_7",
        "Rolling_Mean_14",
        "Rolling_Mean_28"
    ]

    selected_model = best_models[int(product_id)]

    predictions = []

    if selected_model == "Random Forest":

        featured_df = product_df.copy()

        featured_df["Lag_1"] = (
            featured_df["Quantity"].shift(1)
        )
        featured_df["Lag_7"] = (
            featured_df["Quantity"].shift(7)
        )
        featured_df["Lag_14"] = (
            featured_df["Quantity"].shift(14)
        )
        featured_df["Lag_28"] = (
            featured_df["Quantity"].shift(28)
        )

        featured_df["Rolling_Mean_7"] = (
            featured_df["Quantity"].shift(1).rolling(7).mean()
        )
        featured_df["Rolling_Mean_14"] = (
            featured_df["Quantity"].shift(1).rolling(14).mean()
        )
        featured_df["Rolling_Mean_28"] = (
            featured_df["Quantity"].shift(1).rolling(28).mean()
        )

        featured_df = featured_df.dropna()

        model = RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )

        model.fit(
            featured_df[feature_columns],
            featured_df["Quantity"]
        )

    for day in range(30):

        if selected_model == "Moving Average":

            prediction = np.mean(history[-7:])

        else:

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

        prediction = max(0, float(prediction))

        predictions.append(prediction)

        history.append(prediction)

    return predictions


# ============================================================
# 6. KEY PERFORMANCE INDICATORS
# ============================================================

total_records = len(df)

total_products = df["Product_ID"].nunique()

total_sales = int(df["Quantity"].sum())

product_average = product_data["Quantity"].mean()

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Products",
    total_products
)

col2.metric(
    "Historical Records",
    f"{total_records:,}"
)

col3.metric(
    "Total Recorded Sales",
    f"{total_sales:,}"
)

col4.metric(
    "Selected Product Avg. Daily Sales",
    f"{product_average:.2f}"
)


# ============================================================
# 7. SELECTED PRODUCT INFORMATION
# ============================================================

st.subheader(f"Product {selected_product} — Overview")

info1, info2, info3 = st.columns(3)

info1.metric(
    "First Recorded Date",
    product_data["Date"].min().strftime("%Y-%m-%d")
)

info2.metric(
    "Last Recorded Date",
    product_data["Date"].max().strftime("%Y-%m-%d")
)

info3.metric(
    "Number of Observations",
    f"{len(product_data):,}"
)


# ============================================================
# 8. DATA LIMITATION
# ============================================================

st.info(
    "Data note: The dataset contains recorded sales, "
    "which are used as a proxy for demand. "
    "Actual unmet demand and stockout information "
    "are not available in the original dataset."
)

st.caption(
    "Dashboard foundation — Action 09.2.1"
)


# ============================================================
# 9. DEMAND ANALYSIS
# ============================================================

st.divider()

st.header("Demand Analysis")

st.subheader(
    f"Product {selected_product} — Daily Demand Trends"
)

daily_chart = product_data.set_index("Date")[
    ["Quantity"]
]

st.line_chart(
    product_data,
    x="Date",
    y="Quantity",
    color="#2563EB"
)


# ============================================================
# 10. MONTHLY DEMAND ANALYSIS
# ============================================================

st.subheader("Monthly Demand Trends")

monthly_data = (
    product_data
    .assign(Month=product_data["Date"].dt.to_period("M"))
    .groupby("Month")["Quantity"]
    .sum()
    .reset_index()
)

monthly_data["Month"] = (
    monthly_data["Month"].dt.to_timestamp()
)

monthly_chart = monthly_data.set_index("Month")[
    ["Quantity"]
]

st.line_chart(
    monthly_chart,
    y="Quantity",
    color="#16A34A"
)

st.caption(
    "Daily and monthly charts are based on historical recorded sales."
)





# ============================================================
# 11. FORECASTING & MODEL EVALUATION
# ============================================================

st.divider()

st.header("Forecasting & Model Evaluation")

st.markdown(
    "Comparison of Moving Average and Random Forest "
    "using the approved 30-day test evaluation results."
)


# ============================================================
# 12. APPROVED MODEL EVALUATION RESULTS
# ============================================================

evaluation_data = [
    {
        "Product_ID": 1,
        "Model": "Moving Average",
        "MAE": 4.310,
        "RMSE": 5.649
    },
    {
        "Product_ID": 1,
        "Model": "Random Forest",
        "MAE": 4.727,
        "RMSE": 5.798
    },
    {
        "Product_ID": 2,
        "Model": "Moving Average",
        "MAE": 7.324,
        "RMSE": 9.377
    },
    {
        "Product_ID": 2,
        "Model": "Random Forest",
        "MAE": 8.130,
        "RMSE": 10.250
    },
    {
        "Product_ID": 3,
        "Model": "Moving Average",
        "MAE": 5.890,
        "RMSE": 7.447
    },
    {
        "Product_ID": 3,
        "Model": "Random Forest",
        "MAE": 5.431,
        "RMSE": 7.116
    }
]

evaluation_df = pd.DataFrame(evaluation_data)

selected_evaluation = evaluation_df[
    evaluation_df["Product_ID"] == selected_product
].copy()


# ============================================================
# 13. BEST MODEL INFORMATION
# ============================================================

best_models = {
    1: "Moving Average",
    2: "Moving Average",
    3: "Random Forest"
}

best_model = best_models[int(selected_product)]

best_model_row = selected_evaluation[
    selected_evaluation["Model"] == best_model
].iloc[0]

st.subheader(
    f"Product {selected_product} — Model Performance"
)

metric1, metric2, metric3 = st.columns(3)

metric1.metric(
    "Best Model",
    best_model
)

metric2.metric(
    "Best Model MAE",
    f"{best_model_row['MAE']:.3f}"
)

metric3.metric(
    "Best Model RMSE",
    f"{best_model_row['RMSE']:.3f}"
)


# ============================================================
# 14. MODEL COMPARISON TABLE
# ============================================================

st.subheader("Model Comparison")

st.dataframe(
    selected_evaluation[
        ["Model", "MAE", "RMSE"]
    ].set_index("Model"),
    width="stretch"
)


# ============================================================
# 15. ERROR METRICS CHARTS
# ============================================================

chart_col1, chart_col2 = st.columns(2)

with chart_col1:

    st.markdown("#### Mean Absolute Error (MAE)")

    st.bar_chart(
        selected_evaluation.set_index("Model")[["MAE"]],
        color="#2563EB"
    )

with chart_col2:

    st.markdown("#### Root Mean Squared Error (RMSE)")

    st.bar_chart(
        selected_evaluation.set_index("Model")[["RMSE"]],
        color="#16A34A"
    )


# ============================================================
# 16. EVALUATION METHODOLOGY
# ============================================================

st.info(
    "Evaluation methodology: The final 30 historical observations "
    "were used as a chronological test period. "
    "These are one-step-ahead predictions, where previous actual "
    "observations are available when predicting the next day."
)

st.warning(
    "Important distinction: The 30-day test evaluation is not "
    "the same as a 30-day future forecast. "
    "Future inventory forecasts use Recursive Forecasting, "
    "where previous predictions are used as inputs for subsequent days."
)

st.caption(
    "Model evaluation values are the previously approved "
    "STEP 07 results."
)



# ============================================================
# 17. FUTURE DEMAND FORECAST
# ============================================================

st.divider()

st.header("30-Day Future Demand Forecast")

best_model = best_models[int(selected_product)]

future_predictions = generate_future_forecast(
    product_data,
    selected_product
)

last_historical_date = product_data["Date"].max()

future_dates = pd.date_range(
    start=last_historical_date + pd.Timedelta(days=1),
    periods=30,
    freq="D"
)

future_df = pd.DataFrame({
    "Date": future_dates,
    "Forecast": future_predictions
})

forecast_average = np.mean(future_predictions)
forecast_total = np.sum(future_predictions)

forecast_col1, forecast_col2, forecast_col3 = st.columns(3)

forecast_col1.metric(
    "Selected Forecast Model",
    best_model
)

forecast_col2.metric(
    "Average Daily Forecast",
    f"{forecast_average:.2f}"
)

forecast_col3.metric(
    "Total 30-Day Forecast",
    f"{forecast_total:.2f}"
)

st.subheader(
    f"Product {selected_product} — Future Forecast"
)

st.line_chart(
    future_df.set_index("Date"),
    y="Forecast",
    color="#16A34A"
)

st.dataframe(
    future_df,
    width="stretch",
    hide_index=True
)

st.info(
    "Forecast note: These are recursive 30-day predictions. "
    "Each predicted value is used as input for subsequent days. "
    "They are not the same as the one-step-ahead test evaluation."
)





# ============================================================
# 18. INVENTORY & REPLENISHMENT PLANNING
# ============================================================

st.divider()

st.header("Inventory & Replenishment Planning")

selected_inventory = inventory_df[
    inventory_df["Product_ID"] == selected_product
].iloc[0]

st.subheader(f"Product {selected_product} — Inventory Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Current Stock",
    int(selected_inventory["Current_Stock"])
)

col2.metric(
    "Incoming Orders",
    int(selected_inventory["Incoming_Orders"])
)

col3.metric(
    "Inventory Position",
    int(selected_inventory["Inventory_Position"])
)

col4, col5, col6 = st.columns(3)

col4.metric(
    "Safety Stock",
    int(selected_inventory["Safety_Stock"])
)

col5.metric(
    "Reorder Point (ROP)",
    int(selected_inventory["Reorder_Point"])
)

col6.metric(
    "Replenishment Quantity",
    int(selected_inventory["Replenishment_Quantity"])
)
