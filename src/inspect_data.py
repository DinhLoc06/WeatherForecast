
import pandas as pd

file_path = "data/raw/weather_buon_ma_thuot.csv"

df = pd.read_csv(file_path)

print("===== DATASET INFORMATION =====")
print(df.info())

print("\n===== FIRST 10 ROWS =====")
print(df.head(10))

print("\n===== MISSING VALUES =====")
print(df.isnull().sum())

print("\n===== DUPLICATE DATES =====")
print(df["date"].duplicated().sum())

print("\n===== WEATHER STATISTICS =====")
print(df.describe())
