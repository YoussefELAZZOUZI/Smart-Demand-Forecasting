
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv(
    "data/processed/demand.csv",
    parse_dates=["Date"]
)

plt.figure(figsize=(14, 6))

for product_id in sorted(df["Product_ID"].unique()):
    product_data = df[df["Product_ID"] == product_id]

    plt.plot(
        product_data["Date"],
        product_data["Quantity"],
        label=f"Product {product_id}",
        alpha=0.75
    )

plt.title("Daily Sales Trends by Product")
plt.xlabel("Date")
plt.ylabel("Daily Sales Quantity")
plt.legend(title="Products")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("EDA Action 06.2 completed.")



# Monthly sales analysis
df["Month"] = df["Date"].dt.to_period("M")

monthly_sales = (
    df.groupby(["Month", "Product_ID"])["Quantity"]
    .sum()
    .reset_index()
)

monthly_sales["Month"] = monthly_sales["Month"].dt.to_timestamp()

# Monthly trend chart
plt.figure(figsize=(14, 6))

for product_id in sorted(monthly_sales["Product_ID"].unique()):
    product_data = monthly_sales[
        monthly_sales["Product_ID"] == product_id
    ]

    plt.plot(
        product_data["Month"],
        product_data["Quantity"],
        label=f"Product {product_id}"
    )

plt.title("Monthly Sales Trends by Product")
plt.xlabel("Month")
plt.ylabel("Monthly Sales")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Coefficient of Variation
cv = df.groupby("Product_ID")["Quantity"].agg(
    Mean="mean",
    Std_Dev="std"
)

cv["CV_Percent"] = (
    cv["Std_Dev"] / cv["Mean"]
) * 100

print("\nMONTHLY SALES ANALYSIS")
print("Monthly records:", len(monthly_sales))
print("\nCOEFFICIENT OF VARIATION")
print(cv.round(2))

print("\nEDA Action 06.3 completed.")
