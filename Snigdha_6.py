import os
os.environ["OMP_NUM_THREADS"] = "1"

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv("Housing.csv")

# =========================================================
# PROJECT TITLE
# =========================================================

print("\n===================================================")
print(" HOUSE PRICE PREDICTION USING LINEAR REGRESSION ")
print("===================================================\n")

# =========================================================
# FIRST 5 ROWS
# =========================================================

print("FIRST 5 ROWS:\n")

print(df.head())

# =========================================================
# DATASET SHAPE
# =========================================================

print("\n===================================================")

print("\nDATASET SHAPE:")

print(df.shape)

# =========================================================
# COLUMN NAMES
# =========================================================

print("\n===================================================")

print("\nCOLUMN NAMES:\n")

print(df.columns)

# =========================================================
# MISSING VALUES
# =========================================================

print("\n===================================================")

print("\nMISSING VALUES:\n")

print(df.isnull().sum())

# =========================================================
# DATA CLEANING
# =========================================================

df.drop_duplicates(inplace=True)

df.dropna(inplace=True)

print("\n===================================================")

print("\nDATA CLEANING COMPLETED SUCCESSFULLY!")

# =========================================================
# GRAPH STYLE
# =========================================================

sns.set_style("darkgrid")

# =========================================================
# GRAPH 1 - PRICE DISTRIBUTION
# =========================================================

plt.figure(figsize=(8,5))

sns.histplot(

    df["price"],

    bins=30,

    kde=True,

    color="green"
)

plt.title("House Price Distribution")

plt.xlabel("Price")

plt.ylabel("Count")

plt.tight_layout()

plt.savefig("price_distribution.png")

plt.show()

# =========================================================
# GRAPH 2 - AREA VS PRICE
# =========================================================

plt.figure(figsize=(8,5))

sns.scatterplot(

    x="area",

    y="price",

    data=df,

    color="blue"
)

plt.title("Area vs Price")

plt.xlabel("Area")

plt.ylabel("Price")

plt.tight_layout()

plt.savefig("area_vs_price.png")

plt.show()

# =========================================================
# GRAPH 3 - BEDROOMS VS PRICE
# =========================================================

plt.figure(figsize=(8,5))

sns.boxplot(

    x="bedrooms",

    y="price",

    data=df,

    hue="bedrooms",

    palette="Set2",

    legend=False
)

plt.title("Bedrooms vs Price")

plt.xlabel("Bedrooms")

plt.ylabel("Price")

plt.tight_layout()

plt.savefig("bedrooms_vs_price.png")

plt.show()

# =========================================================
# GRAPH 4 - BATHROOMS VS PRICE
# =========================================================

plt.figure(figsize=(8,5))

sns.boxplot(

    x="bathrooms",

    y="price",

    data=df,

    hue="bathrooms",

    palette="Set3",

    legend=False
)

plt.title("Bathrooms vs Price")

plt.xlabel("Bathrooms")

plt.ylabel("Price")

plt.tight_layout()

plt.savefig("bathrooms_vs_price.png")

plt.show()

# =========================================================
# GRAPH 5 - STORIES VS PRICE
# =========================================================

plt.figure(figsize=(8,5))

sns.boxplot(

    x="stories",

    y="price",

    data=df,

    hue="stories",

    palette="coolwarm",

    legend=False
)

plt.title("Stories vs Price")

plt.xlabel("Stories")

plt.ylabel("Price")

plt.tight_layout()

plt.savefig("stories_vs_price.png")

plt.show()

# =========================================================
# GRAPH 6 - PARKING VS PRICE
# =========================================================

plt.figure(figsize=(8,5))

sns.boxplot(

    x="parking",

    y="price",

    data=df,

    hue="parking",

    palette="viridis",

    legend=False
)

plt.title("Parking vs Price")

plt.xlabel("Parking")

plt.ylabel("Price")

plt.tight_layout()

plt.savefig("parking_vs_price.png")

plt.show()

# =========================================================
# GRAPH 7 - FURNISHING STATUS
# =========================================================

plt.figure(figsize=(8,5))

sns.countplot(

    x="furnishingstatus",

    data=df,

    hue="furnishingstatus",

    palette="Set1",

    legend=False
)

plt.title("Furnishing Status Distribution")

plt.xlabel("Furnishing Status")

plt.ylabel("Count")

plt.tight_layout()

plt.savefig("furnishing_status.png")

plt.show()

# =========================================================
# GRAPH 8 - CORRELATION HEATMAP
# =========================================================

plt.figure(figsize=(14,10))

sns.heatmap(

    df.corr(),

    annot=True,

    cmap="coolwarm",

    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.tight_layout()

plt.savefig("correlation_heatmap.png")

plt.show()

# =========================================================
# FEATURE SELECTION
# =========================================================

X = df.drop("price", axis=1)

y = df["price"]

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42
)

# =========================================================
# MODEL TRAINING
# =========================================================

model = LinearRegression()

model.fit(

    X_train,

    y_train
)

# =========================================================
# PREDICTIONS
# =========================================================

y_pred = model.predict(X_test)

# =========================================================
# MODEL EVALUATION
# =========================================================

mae = mean_absolute_error(

    y_test,

    y_pred
)

mse = mean_squared_error(

    y_test,

    y_pred
)

r2 = r2_score(

    y_test,

    y_pred
)

print("\n===================================================")

print("\nMODEL EVALUATION\n")

print("Mean Absolute Error :", mae)

print("Mean Squared Error :", mse)

print("R2 Score :", r2)

# =========================================================
# GRAPH 9 - ACTUAL VS PREDICTED
# =========================================================

plt.figure(figsize=(8,5))

plt.scatter(

    y_test,

    y_pred,

    color="red"
)

plt.xlabel("Actual Prices")

plt.ylabel("Predicted Prices")

plt.title("Actual vs Predicted House Prices")

plt.tight_layout()

plt.savefig("actual_vs_predicted.png")

plt.show()

# =========================================================
# GRAPH 10 - RESIDUAL DISTRIBUTION
# =========================================================

residuals = y_test - y_pred

plt.figure(figsize=(8,5))

sns.histplot(

    residuals,

    bins=30,

    kde=True,

    color="purple"
)

plt.title("Residual Distribution")

plt.xlabel("Prediction Error")

plt.ylabel("Count")

plt.tight_layout()

plt.savefig("residual_distribution.png")

plt.show()

# =========================================================
# GRAPH 11 - REGRESSION LINE
# =========================================================

plt.figure(figsize=(8,5))

sns.regplot(

    x=y_test,

    y=y_pred,

    scatter_kws={"color":"blue"},

    line_kws={"color":"red"}
)

plt.xlabel("Actual Prices")

plt.ylabel("Predicted Prices")

plt.title("Regression Line")

plt.tight_layout()

plt.savefig("regression_line.png")

plt.show()

# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n===================================================")
print(" PROJECT SUMMARY ")
print("===================================================\n")

print("1. Dataset Loaded Successfully")

print("2. Data Cleaning Completed")

print("3. Exploratory Data Analysis Completed")

print("4. Correlation Analysis Completed")

print("5. Linear Regression Applied")

print("6. House Price Prediction Completed")

print("7. Model Evaluation Completed")

print("8. Graphs Generated Successfully")

print("\nPROJECT COMPLETED SUCCESSFULLY!")