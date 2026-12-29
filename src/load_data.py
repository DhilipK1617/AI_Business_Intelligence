
import pandas as pd

file_path = "data/raw/online_retail_II.xlsx"

df = pd.read_excel(file_path)

print("Dataset Loaded Successfully!")
print(df.head())
print("Dataset Shape:", df.shape)
print("Columns:", df.columns.tolist())
print(df.info())
print(df.isnull().sum())
print(df.describe())


# Negative Quantity and Price Analysis

print("Negative Quantity:",
      (df["Quantity"] < 0).sum())

print("Negative Price:",
      (df["Price"] < 0).sum())

print("Zero Price:",
      (df["Price"] == 0).sum())


# Check Duplicate Records

duplicate_count = df.duplicated().sum()

print("Total Duplicate Records:", duplicate_count)


# Remove Duplicate Records

df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:", df.shape)
print("Remaining Duplicate Records:", df.duplicated().sum())

duplicate_count = df.duplicated().sum()

print("Total Duplicate Records:", duplicate_count)


# Missing Values Analysis

print("Missing Values Before Cleaning:")
print(df.isnull().sum())

missing_percentage = (df.isnull().sum() / len(df)) * 100

print("Missing Values Percentage:")
print(missing_percentage)


# Remove Missing Descriptions

df = df.dropna(subset=["Description"])

print("Shape After Removing Missing Descriptions:", df.shape)

print("Remaining Missing Descriptions:",
      df["Description"].isnull().sum())

print("Missing Customer IDs:",
      df["Customer ID"].isnull().sum())


# Customer ID Analysis

print("\n--- Customer ID Analysis ---")

missing_customer = df[df["Customer ID"].isnull()]

print("Total Missing Customer IDs:",
      df["Customer ID"].isnull().sum())

print("Missing Customer Records:")
print(missing_customer.head())

print("Missing Customer Records Shape:",
      missing_customer.shape)


# Customer ID Available Records

available_customer = df[df["Customer ID"].notnull()]

print("Available Customer Records:",
      available_customer.shape)


# Quantity and Price Analysis

print("\n--- Data Quality Analysis ---")

print("Negative Quantity:",
      (df["Quantity"] < 0).sum())

print("Zero Quantity:",
      (df["Quantity"] == 0).sum())

print("Negative Price:",
      (df["Price"] < 0).sum())

print("Zero Price:",
      (df["Price"] == 0).sum())

print("Positive Quantity:",
      (df["Quantity"] > 0).sum())

print("Positive Price:",
      (df["Price"] > 0).sum())


# Duplicate Records Analysis

print("\n--- Duplicate Records Analysis ---")

print("Total Duplicate Records:", df.duplicated().sum())

df = df.drop_duplicates()

print("Dataset Shape After Removing Duplicates:", df.shape)

print("Remaining Duplicates:", df.duplicated().sum())


# Final Dataset Check

print("\n--- Final Dataset Summary ---")

print("Final Dataset Shape:", df.shape)

print("Missing Values:")
print(df.isnull().sum())

print("Dataset Information:")
df.info()


# Final Data Validation

print("\n--- Final Validation ---")

print("Dataset Shape:", df.shape)

print("Duplicate Records:", df.duplicated().sum())

print("Missing Values:")
print(df.isnull().sum())

print("\nData Cleaning Completed!")


# Revenue Calculation

df["Revenue"] = df["Quantity"] * df["Price"]

print("\n--- Revenue Calculation ---")

print(df[["Quantity", "Price", "Revenue"]].head())


# Monthly Sales Analysis

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

df["YearMonth"] = df["InvoiceDate"].dt.to_period("M")

monthly_sales = df.groupby("YearMonth")["Revenue"].sum()

print("\n--- Monthly Sales Analysis ---")

print(monthly_sales)

print("\nMonthly Sales Analysis Completed!")
# Customer Value Analysis

customer_value = df.groupby("Customer ID")["Revenue"].sum()

customer_value = customer_value.sort_values(
    ascending=False
)

print("\nTop 10 Valuable Customers:")
print(customer_value.head(10))

print("\nCustomer Value Analysis Completed!")
# Product Performance Analysis

product_sales = df.groupby("Description")["Revenue"].sum()

product_sales = product_sales.sort_values(
    ascending=False
)

print("\nTop 10 Best Selling Products:")
print(product_sales.head(10))

print("\nProduct Performance Analysis Completed!")
# Country-wise Sales Analysis

country_sales = df.groupby("Country")["Revenue"].sum()

country_sales = country_sales.sort_values(
    ascending=False
)

print("\nTop 10 Countries by Revenue:")
print(country_sales.head(10))

print("\nCountry-wise Sales Analysis Completed!")
# Overall Business Summary

total_revenue = df["Revenue"].sum()

total_orders = df["Invoice"].nunique()

total_customers = df["Customer ID"].nunique()

total_products = df["Description"].nunique()

print("\n--- Overall Business Summary ---")

print("Total Revenue:", round(total_revenue, 2))
print("Total Orders:", total_orders)
print("Total Customers:", total_customers)
print("Total Products:", total_products)

print("\nBusiness Summary Completed!")
# RFM Data Preparation

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

# Remove missing customer records
df = df.dropna(subset=["Customer ID"])

# Remove cancelled and invalid transactions
df = df[
    (df["Quantity"] > 0) &
    (df["Price"] > 0) &
    (~df["Invoice"].astype(str).str.startswith("C"))
]

# Calculate Revenue
df["Revenue"] = df["Quantity"] * df["Price"]

print("\n--- RFM Data Preparation ---")
print("Valid Transactions:", len(df))
print("Total Customers:", df["Customer ID"].nunique())
print("RFM Preparation Completed!")
# RFM Calculation

reference_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

rfm = df.groupby("Customer ID").agg({
    "InvoiceDate": lambda x: (reference_date - x.max()).days,
    "Invoice": "nunique",
    "Revenue": "sum"
})

rfm.rename(columns={
    "InvoiceDate": "Recency",
    "Invoice": "Frequency",
    "Revenue": "Monetary"
}, inplace=True)

print("\n--- RFM Customer Analysis ---")
print(rfm.head(10))

print("\nRFM Calculation Completed!")
# Customer Segmentation

rfm["R_Score"] = pd.qcut(
    rfm["Recency"].rank(method="first"),
    5,
    labels=[5, 4, 3, 2, 1]
).astype(int)

rfm["F_Score"] = pd.qcut(
    rfm["Frequency"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

rfm["M_Score"] = pd.qcut(
    rfm["Monetary"].rank(method="first"),
    5,
    labels=[1, 2, 3, 4, 5]
).astype(int)

rfm["RFM_Score"] = (
    rfm["R_Score"].astype(str) +
    rfm["F_Score"].astype(str) +
    rfm["M_Score"].astype(str)
)

def customer_segment(row):
    if row["R_Score"] >= 4 and row["F_Score"] >= 4:
        return "Champions"
    elif row["F_Score"] >= 4:
        return "Loyal Customers"
    elif row["R_Score"] <= 2:
        return "At Risk Customers"
    else:
        return "Regular Customers"

rfm["Segment"] = rfm.apply(customer_segment, axis=1)

print("\n--- Customer Segments ---")
print(rfm["Segment"].value_counts())

print("\nCustomer Segmentation Completed!")
# Segment-wise Revenue Analysis

segment_revenue = rfm.groupby("Segment")["Monetary"].sum()

segment_revenue = segment_revenue.sort_values(
    ascending=False
)

print("\n--- Revenue by Customer Segment ---")
print(segment_revenue)

print("\n--- Customer Count by Segment ---")
print(rfm["Segment"].value_counts())

print("\nSegment Revenue Analysis Completed!")
# Export RFM Analysis

import os

os.makedirs("data/processed", exist_ok=True)

rfm.to_csv(
    "data/processed/customer_rfm_analysis.csv"
)

print("\nRFM Data Exported Successfully!")

