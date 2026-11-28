# Smart Demand Forecasting & Replenishment Planning System

## Academic Project Report

**Business Case:** MiniStore  
**Project Domain:** Artificial Intelligence & Data Science  
**Programming Language:** Python

---

## 1. Introduction

Inventory management is an important activity for retail businesses. Maintaining insufficient stock can lead to lost sales, while excessive stock increases storage costs and ties up capital.

The objective of this project is to develop a simple Smart Demand Forecasting and Replenishment Planning System for a small retail business called MiniStore.

The system analyzes historical sales, compares forecasting models, estimates future demand, and calculates inventory indicators to support replenishment decisions.

## 2. Project Objectives

The main objectives are:

- Analyze historical sales data.
- Explore daily and monthly sales patterns.
- Compare Moving Average and Random Forest forecasting models.
- Evaluate forecasting performance using MAE and RMSE.
- Generate recursive 30-day future forecasts.
- Calculate Safety Stock and Reorder Point.
- Estimate replenishment quantities.
- Present the results through an interactive Streamlit dashboard.

## 3. Business Scenario and Dataset

### 3.1 Business Scenario

The project simulates a small retail business named MiniStore with:

- One store (Store 1).
- Three selected products (Products 1, 2, and 3).
- Finished products purchased from suppliers.

The forecasting and inventory planning process is applied independently to each selected product.

### 3.2 Dataset Description

The project uses the Kaggle Store Item Demand Forecasting Challenge dataset.

The original dataset contains four columns:

| Column | Description |
|---|---|
| date | Sales observation date |
| store | Store identifier |
| item | Product identifier |
| sales | Recorded sales quantity |

The selected data corresponds to Store 1 and Products 1, 2, and 3.

The processed dataset contains:

- Date
- Product_ID
- Quantity

It includes 5,478 daily observations, covering the period from January 1, 2013, to December 31, 2017.

### 3.3 Data Limitation

Recorded sales are used as a proxy for demand because the original dataset does not provide information about stockouts or unmet customer demand.

Therefore, recorded sales cannot always represent actual unconstrained customer demand.

## 4. Exploratory Data Analysis

Exploratory Data Analysis (EDA) was conducted to understand the characteristics and behavior of the selected products.

### 4.1 Descriptive Statistics

| Metric | Product 1 | Product 2 | Product 3 |
|---|---:|---:|---:|
| Total Sales | 36,468 | 97,050 | 60,638 |
| Mean | 19.97 | 53.15 | 33.21 |
| Median | 19 | 52 | 33 |
| Standard Deviation | 6.74 | 15.01 | 10.07 |
| Minimum | 4 | 13 | 8 |
| Maximum | 50 | 115 | 70 |

The total number of observations is 5,478, and total recorded sales are 194,156 units.

### 4.2 Coefficient of Variation

| Product | Coefficient of Variation |
|---|---:|
| Product 1 | 33.75% |
| Product 2 | 28.23% |
| Product 3 | 30.33% |

The daily and monthly charts provide a visual overview of historical sales patterns. The monthly analysis contains 180 observations across the three products.

## 5. Demand Forecasting Methodology

Two forecasting approaches were implemented and compared.

### 5.1 Moving Average

The Moving Average method estimates future values using the average of recent historical observations.

It serves as a simple baseline forecasting method.

### 5.2 Random Forest Regressor

Random Forest is a machine learning regression algorithm based on an ensemble of decision trees.

The model uses historical information, including lag features and rolling averages, to estimate future sales quantities.

### 5.3 Evaluation Methodology

A chronological train/test split was used to preserve the time order of observations and avoid random splitting.

For each product:

- Training observations: 1,768.
- Testing observations: 30.
- Test period: December 2, 2017, to December 31, 2017.

The models were evaluated using:

**Mean Absolute Error (MAE):**

MAE measures the average absolute difference between actual and predicted values.

**Root Mean Squared Error (RMSE):**

RMSE measures the square root of the average squared prediction errors and gives greater weight to larger errors.

Lower MAE and RMSE values indicate better forecasting performance.

### 5.4 Forecasting Results

| Product | Model | MAE | RMSE |
|---|---|---:|---:|
| 1 | Moving Average | 4.310 | 5.649 |
| 1 | Random Forest | 4.727 | 5.798 |
| 2 | Moving Average | 7.324 | 9.377 |
| 2 | Random Forest | 8.130 | 10.250 |
| 3 | Moving Average | 5.890 | 7.447 |
| 3 | Random Forest | 5.431 | 7.116 |

### 5.5 Selected Models

Based on the evaluation results:

| Product | Selected Model |
|---|---|
| Product 1 | Moving Average |
| Product 2 | Moving Average |
| Product 3 | Random Forest |

The best-performing model differs between products, showing that one forecasting method does not necessarily perform best for every product.

### 5.6 Recursive 30-Day Future Forecast

A separate recursive forecasting process generates predictions for the next 30 days.

Each predicted value is used as an input for subsequent forecast days.

This process is different from the one-step-ahead test evaluation, where actual previous observations are available when predicting the next day.

The dashboard displays the selected model, average daily forecast, total 30-day forecast, forecast chart, and daily forecast values.

## 6. Inventory and Replenishment Planning

The inventory module translates forecasting results into inventory management indicators.

### 6.1 Supplier Lead Time

Supplier lead times are simulated assumptions because actual supplier information is not available in the dataset.

| Product | Lead Time |
|---|---:|
| Product 1 | 3 days |
| Product 2 | 4 days |
| Product 3 | 2 days |

### 6.2 Safety Stock

Safety Stock represents additional inventory maintained to help protect against demand uncertainty during supplier lead time.

In this project, Safety Stock is estimated using historical cumulative forecast errors over windows corresponding to each product's lead time.

A 95% target service level is used as an estimation target.

| Product | Lead Time | Error Windows | 95th Percentile | Safety Stock |
|---|---:|---:|---:|---:|
| 1 | 3 days | 28 | 15.71 | 16 |
| 2 | 4 days | 27 | 30.00 | 30 |
| 3 | 2 days | 29 | 7.62 | 8 |

The resulting Safety Stock values are rounded up to whole units.

Due to the limited number of error windows, the 95% target is not a guaranteed actual service level.

### 6.3 Lead-Time Demand and Reorder Point

Lead-Time Demand is estimated by summing the recursive forecasts over the supplier lead-time period.

The Reorder Point (ROP) is calculated as:

**ROP = Lead-Time Demand + Safety Stock**

The approved results are:

| Product | Lead-Time Demand | Safety Stock | Reorder Point |
|---|---:|---:|---:|
| 1 | 57 | 16 | 73 |
| 2 | 214 | 30 | 244 |
| 3 | 46 | 8 | 54 |

### 6.4 Replenishment Quantity

Inventory Position is calculated as:

**Inventory Position = Current Stock + Incoming Orders**

The replenishment quantity is:

**Replenishment Quantity = max(0, ROP - Inventory Position)**

Current stock and incoming orders are simulated inputs used to demonstrate the replenishment process.

| Product | Current Stock | Incoming Orders | Inventory Position | ROP | Replenishment Quantity |
|---|---:|---:|---:|---:|---:|
| 1 | 50 | 0 | 50 | 73 | 23 |
| 2 | 260 | 0 | 260 | 244 | 0 |
| 3 | 35 | 10 | 45 | 54 | 9 |

The results indicate:

- Product 1 requires replenishment of 23 units.
- Product 2 requires no replenishment because its inventory position exceeds the reorder point.
- Product 3 requires replenishment of 9 units.

## 7. Streamlit Dashboard

An interactive dashboard was developed using Streamlit.

It provides:

- Historical sales overview.
- Product selection.
- Daily and monthly demand analysis.
- Forecasting model comparison.
- MAE and RMSE visualizations.
- Recursive 30-day future demand forecasts.
- Inventory overview.
- Safety Stock, Reorder Point, and replenishment quantities.

The dashboard helps present the analytical results in a clear and accessible way.

## 8. Technologies Used

The project was developed using:

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Random Forest regression |
| Matplotlib | Data visualization |
| Streamlit | Interactive dashboard |

## 9. Project Limitations

The project has several limitations:

1. Recorded sales are used as a proxy for demand because actual unmet demand and stockout information are unavailable.
2. Supplier lead times are simulated assumptions rather than real supplier data.
3. Current stock and incoming orders are simulated inputs.
4. Safety Stock estimation is based on a limited number of historical error windows (27 to 29). Consequently, the 95% target is not a guaranteed actual service level.
5. Forecasting performance may change when the system is applied to real business data.
6. The 30-day future forecast is recursive, so prediction errors may accumulate over the forecast horizon.

## 10. Conclusion

This project demonstrates how historical sales analysis, demand forecasting, and inventory planning can be combined into a simple decision-support system for a small retail business.

Moving Average and Random Forest were compared using chronological evaluation. The best-performing model was selected independently for each product.

The inventory module then used forecast-based lead-time demand and estimated Safety Stock to calculate Reorder Points and replenishment quantities.

Finally, the Streamlit dashboard presents the results in an interactive format.

The project provides a practical foundation for a small retail inventory planning system. Future improvements could include real inventory records, actual supplier lead times, stockout information, and additional historical data.

## 11. How to Run the Project

Activate the virtual environment:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the inventory calculations:

```powershell
python src/inventory.py
```

Launch the dashboard:

```powershell
python -m streamlit run app.py
```

The dashboard will be available at the local URL displayed in the terminal.

---

**End of Report**