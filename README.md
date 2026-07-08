# 🚀 End-to-End Sales Forecasting & Demand Intelligence System

### 🔗 Project Live Deployments
* **Live Interactive Web App:** [https://salesforecasting-2710.streamlit.app/](https://salesforecasting-2710.streamlit.app/)
* **Interactive Google Colab Notebook:** [Click Here to View Notebook](https://colab.research.google.com/drive/1Bv0o0438ksd020iWDBAQzNfEZBV6zElq?authuser=1)

---

## 🎯 Problem Statement
Every major retail and e-commerce enterprise—from Walmart and Amazon to D-Mart and Flipkart—faces the challenge of balancing inventory levels. Overstocking traps working capital and inflates storage fees, while understocking leads to lost sales and degraded consumer trust. 

This project delivers a multi-layered, enterprise-grade **Demand Intelligence System** that processes 4 years of daily transactional time-series data to forecast upcoming demand horizons, detect supply chain anomalies, classify inventory profiles into clear stocking strategy tiers, and provide an interactive workspace for operational leads.

---

## 🛠️ System Features & Workflow Matrix

### 1. Data Engineering & Deep Exploration (EDA)
* Automated parsing of datetime indices with engineered temporal feature tokens (`Quarter`, `Season`, `Week_Number`, etc.).
* Structural evaluation of key commercial indicators, isolating **Technology** as our primary gross revenue driver and the **West Region** as our most stable growth path.
* Calculated regional delivery time averages to highlight transit efficiency variances.

### 2. Time Series Analysis & Decomposition
* Applied classical additive decomposition to isolate the underlying structural **Trend**, seasonal cycles, and **Residual/Noise** variations.
* Conducted statistical stationarity checks using the **Augmented Dickey-Fuller (ADF) Test** to guide modeling choices.

### 3. Multi-Model Predictive Benchmarking
Constructed and cross-validated 3 distinct forecasting approaches over a 90-day pipeline:
1. **SARIMA (Statistical):** Configured seasonal order parameters to model baseline linear trends.
2. **Facebook Prophet (Production Standard):** Integrated annual recurring demand spikes seamlessly.
3. **XGBoost Regressor (Machine Learning):** Transformed the time series into a supervised ML matrix utilizing 1-3 month lags and rolling averages.
* *Outcome:* **Facebook Prophet** was selected as the production model due to its superior capacity to track complex seasonal curves.

### 4. Automated Anomaly Detection
* Deployed a twin-engine anomaly detector using **Isolation Forest** (unsupervised) and **Rolling Z-Score Deviations** side-by-side to catch unusual sales spikes or drops.

### 5. Product Clustering & Demand Segmentation
* Standardized multidimensional metrics (Volume/Frequency, Total Sales, Volatility, and Average Order Value) and applied **K-Means Clustering** to segment sub-categories into 4 distinct inventory profiles, mapped graphically using **Principal Component Analysis (PCA)**.

---

## 📁 Repository Structure & Assets Checklist

```text
├── train.csv                # Raw historical Superstore transactional dataset
├── calculated_anomalies.csv # Algorithmic anomaly flags exported via Cell 5
├── demand_segments.csv      # K-Means clustering directory profiles
├── analysis.ipynb           # Complete, warning-free Jupyter code execution notebook
├── app.py                   # Production multi-page Streamlit app interface script
├── requirements.txt         # System dependency manifest list
├── summary.pdf              # 2-Page non-technical Executive Briefing for CFO/Supply Chain Head
└── charts/                  # Programmatically saved diagnostic figures
    ├── chart1_time_series_decomposition.png
    ├── chart2_anomaly_detections.png
    └── chart3_demand_segmentation.png
