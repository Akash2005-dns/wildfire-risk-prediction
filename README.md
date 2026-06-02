# 🔥 Wildfire Risk Prediction and Trend Analysis

## 📌 Project Overview

This project analyzes wildfire data using Data Science and Machine Learning techniques. The objective is to understand wildfire patterns, identify important environmental factors, visualize trends, and predict wildfire risk levels.

---

## 🎯 Objectives

* Load and explore wildfire dataset
* Perform data preprocessing and cleaning
* Analyze temperature, humidity, and wildfire relationships
* Create data visualizations
* Build Machine Learning models
* Predict wildfire risk levels
* Compare model performance
* Analyze wildfire trends and patterns
* Generate actionable insights

---

## 📊 Dataset Information

| Attribute         | Description                     |
| ----------------- | ------------------------------- |
| Country           | Country where wildfire occurred |
| Region            | Region of occurrence            |
| Cause             | Cause of wildfire               |
| Year              | Year of occurrence              |
| Month             | Month of occurrence             |
| Fires Count       | Number of wildfires             |
| Burned Area (ha)  | Area burned in hectares         |
| Temperature (°C)  | Environmental temperature       |
| Humidity (%)      | Relative humidity               |
| Wind Speed (km/h) | Wind speed                      |

### Dataset Statistics

* Records: **4060**
* Features: **10**
* Missing Values: **0**
* Duplicate Records: **0**

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* VS Code
* GitHub

---

## 🔄 Project Workflow

```text
Dataset Collection
        ↓
Data Exploration
        ↓
Data Cleaning
        ↓
Data Visualization
        ↓
Feature Engineering
        ↓
Model Training
        ↓
Prediction
        ↓
Evaluation & Insights
```

---

## 📈 Visualizations

### Correlation Heatmap

![Heatmap](screenshots/heap.png)

### Temperature Distribution

![Histogram](screenshots/histo.png)

### Temperature vs Humidity

![Scatter Plot](screenshots/scatter.png)

### Wildfire Trend Analysis

![Trend](screenshots/trend.png)

### Wildfire Causes

![Causes](screenshots/cause.png)

---

## 🤖 Machine Learning Models

### Logistic Regression

* Accuracy: **42.24%**

### Decision Tree Classifier

* Accuracy: **37.56%**

### Best Performing Model

**Logistic Regression**

---

## 🔍 Key Findings

* Humidity showed notable influence on wildfire behavior.
* Temperature and humidity exhibited weak negative correlation.
* Wildfire incidents varied significantly across years.
* Geographic factors such as country and region contributed to predictions.
* Wind speed influenced wildfire spread.
* Multiple causes contributed to wildfire occurrences.

---

## 📋 Future Scope

* Use larger real-world wildfire datasets.
* Apply Random Forest and XGBoost algorithms.
* Integrate satellite and weather data.
* Improve wildfire forecasting accuracy.
* Build an interactive dashboard for wildfire monitoring.

---

# Project Visualizations

## Correlation Heatmap
![Heatmap](screenshot/heatmap.png)

## Temperature Distribution
![Histogram](screenshot/histogram.png)

## Temperature vs Humidity
![Scatter Plot](screenshot/scatter_plot.png)

## Wildfire Trend Analysis
![Trend](screenshot/wildfire_trend.png)

## 📚 Conclusion

This project successfully demonstrated the complete Machine Learning workflow including data exploration, preprocessing, visualization, model building, evaluation, and wildfire trend analysis. The study provided valuable insights into wildfire behavior and environmental factors affecting wildfire risk.

## Wildfire Causes
![Causes](screenshot/wildfire_causes.png)
