# ==========================================
# WILDFIRE RISK PREDICTION PROJECT
# WiDS 2026 Dataset
# Logistic Regression + Decision Tree
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# ==========================================
# LOAD DATASET
# ==========================================

df = pd.read_csv("data/train.csv")

print("=" * 50)
print("DATASET LOADED SUCCESSFULLY")
print("=" * 50)

# ==========================================
# DATA EXPLORATION
# ==========================================

print("\nShape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

# ==========================================
# DATA CLEANING
# ==========================================

df = df.drop_duplicates()
df = df.dropna()

print("\nDataset Shape After Cleaning:")
print(df.shape)

# ==========================================
# CREATE RISK LEVEL TARGET
# ==========================================

df["risk_level"] = pd.cut(
    df["fires_count"],
    bins=[0, 150, 300, 500],
    labels=[0, 1, 2]
)

print("\nRisk Level Distribution:")
print(df["risk_level"].value_counts())

# ==========================================
# ENCODE CATEGORICAL COLUMNS
# ==========================================

le = LabelEncoder()

df["Country"] = le.fit_transform(df["Country"])
df["Region"] = le.fit_transform(df["Region"])
df["Cause"] = le.fit_transform(df["Cause"])

# ==========================================
# VISUALIZATION 1 - HEATMAP
# ==========================================

plt.figure(figsize=(10, 6))

sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# ==========================================
# VISUALIZATION 2 - HISTOGRAM
# ==========================================

plt.figure(figsize=(8, 5))

plt.hist(df["temperature_c"], bins=20)

plt.title("Temperature Distribution")
plt.xlabel("Temperature")
plt.ylabel("Frequency")

plt.show()

# ==========================================
# VISUALIZATION 3 - SCATTER PLOT
# ==========================================

plt.figure(figsize=(8, 5))

plt.scatter(
    df["temperature_c"],
    df["humidity_percent"]
)

plt.xlabel("Temperature")
plt.ylabel("Humidity")

plt.title("Temperature vs Humidity")

plt.show()

# ==========================================
# VISUALIZATION 4 - LINE CHART
# ==========================================

yearly_fire = df.groupby("year")["fires_count"].sum()

plt.figure(figsize=(12, 5))

plt.plot(yearly_fire)

plt.title("Wildfire Trend Across Years")
plt.xlabel("Year")
plt.ylabel("Number of Fires")

plt.show()

# ==========================================
# VISUALIZATION 5 - BAR CHART
# ==========================================

cause_counts = df["Cause"].value_counts()

plt.figure(figsize=(8, 5))

cause_counts.plot(kind="bar")

plt.title("Wildfire Causes")

plt.show()

# ==========================================
# RELATIONSHIP ANALYSIS
# ==========================================

print("\nTemperature-Humidity Correlation:")

corr = df["temperature_c"].corr(
    df["humidity_percent"]
)

print(corr)

# ==========================================
# FEATURES & TARGET
# ==========================================

X = df.drop(
    columns=[
        "fires_count",
        "risk_level"
    ]
)

y = df["risk_level"]

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# ==========================================
# MODEL 1
# LOGISTIC REGRESSION
# ==========================================

lr = LogisticRegression(max_iter=500)

lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

lr_accuracy = accuracy_score(
    y_test,
    y_pred_lr
)

print("\nLOGISTIC REGRESSION ACCURACY")
print(round(lr_accuracy * 100, 2), "%")

# ==========================================
# MODEL 2
# DECISION TREE
# ==========================================

dt = DecisionTreeClassifier(
    max_depth=8,
    random_state=42
)

dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

dt_accuracy = accuracy_score(
    y_test,
    y_pred_dt
)

print("\nDECISION TREE ACCURACY")
print(round(dt_accuracy * 100, 2), "%")

# ==========================================
# BEST MODEL
# ==========================================

if dt_accuracy > lr_accuracy:
    best_predictions = y_pred_dt
    best_model = "Decision Tree"
    best_accuracy = dt_accuracy
else:
    best_predictions = y_pred_lr
    best_model = "Logistic Regression"
    best_accuracy = lr_accuracy

print("\nBEST MODEL:")
print(best_model)

print("Accuracy:")
print(round(best_accuracy * 100, 2), "%")

# ==========================================
# ACTUAL VS PREDICTED
# ==========================================

comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": best_predictions
})

print("\nACTUAL VS PREDICTED")
print(comparison.head(20))

# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    best_predictions
)

print("\nCONFUSION MATRIX")
print(cm)

# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        best_predictions
    )
)

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

if best_model == "Decision Tree":

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": dt.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nMOST IMPORTANT FACTORS")
    print(importance)

# ==========================================
# FUTURE TREND ANALYSIS
# ==========================================

future = df.groupby("year")[
    "fires_count"
].mean()

print("\nAVERAGE FIRES BY YEAR")
print(future.tail(10))

# ==========================================
# PROJECT INSIGHTS
# ==========================================

print("\nPROJECT INSIGHTS")

print("1. Wildfire risk varies across countries and regions.")
print("2. Temperature and humidity influence wildfire conditions.")
print("3. Wind speed contributes to fire spread.")
print("4. Some wildfire causes occur more frequently than others.")
print("5. Wildfire patterns change over time.")

print("\nPROJECT COMPLETED SUCCESSFULLY")