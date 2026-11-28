# Smart Demand Forecasting & Replenishment Planning System

## 1. Project Overview

This project develops a simple demand forecasting and inventory replenishment planning system for a small retail business called MiniStore.

The simulated business operates with:
- One store (Store 1).
- Three selected products (Products 1, 2, and 3).
- Finished products purchased from suppliers.

The system analyzes historical sales, forecasts future demand, and calculates inventory replenishment indicators.

## 2. Dataset

The project uses the Kaggle Store Item Demand Forecasting Challenge dataset.

The original dataset contains:
- Date
- Store
- Item
- Sales

For this project, Store 1 and Products 1, 2, and 3 were selected.

The processed dataset contains:
- Date
- Product_ID
- Quantity

**Important limitation:** Recorded sales are used as a proxy for demand. Actual unmet demand and stockout information are not available in the original dataset.

## 3. Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit

## 4. Forecasting Methodology

Two forecasting approaches are compared:

1. Moving Average
2. Random Forest Regressor

The evaluation uses a chronological 30-day test period and the following metrics:
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)

The project also generates a separate recursive 30-day future forecast. Predictions are used as inputs for subsequent forecast days.

## 5. Forecasting Results

The following table summarizes the 30-day chronological test evaluation results:

| Product | Moving Average MAE | Moving Average RMSE | Random Forest MAE | Random Forest RMSE | Best Model |
|---|---:|---:|---:|---:|---|
| 1 | 4.310 | 5.649 | 4.727 | 5.798 | Moving Average |
| 2 | 7.324 | 9.377 | 8.130 | 10.250 | Moving Average |
| 3 | 5.890 | 7.447 | 5.431 | 7.116 | Random Forest |

The best model for each product was selected based on its evaluation performance, using MAE and RMSE.


## 6. Inventory Planning

The inventory module calculates:

- Safety Stock
- Lead-Time Demand
- Reorder Point (ROP)
- Replenishment Quantity

The Reorder Point is calculated as:

ROP = Lead-Time Demand + Safety Stock

The inventory simulation uses the following supplier lead times:

| Product | Lead Time |
|---|---:|
| Product 1 | 3 days |
| Product 2 | 4 days |
| Product 3 | 2 days |

A 95% target service level is used as an estimation target when calculating Safety Stock from historical cumulative forecast errors. Due to the limited number of error windows, this target is not a guaranteed actual service level.

Current stock and incoming orders are simulated inputs, not values from the Kaggle dataset.

## 7. Important Limitations

- Sales do not necessarily represent actual unconstrained demand.
- Stockout and unmet demand data are unavailable.
- Safety Stock is estimated using a small number of historical error windows (27–29), so the 95% target is not a guaranteed actual service level.
- Supplier lead times, current stock, and incoming orders are simulation assumptions.
- Forecast accuracy may change when the system is used with new real-world data.

## 8. Project Structure

```text
Smart_Demand_Forecasting/
├── data/
│   ├── raw/
│   │   └── train.csv
│   └── processed/
│       ├── demand.csv
│       └── inventory.csv
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── forecasting.py
│   ├── inventory.py
│   ├── evaluation.py
├── app.py
├── requirements.txt
├── README.md
├── reports/
└── screenshots/
```

## 9. How to Run the Project

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the inventory calculations:

```powershell
python src/inventory.py
```

Launch the Streamlit dashboard:

```powershell
python -m streamlit run app.py
```

The dashboard will be available locally through the URL displayed in the terminal.