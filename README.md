# AI-Driven Waste Generation Prediction

This project is a premium AI tool for sustainable urban planning (SDG 11 & 12). It predicts municipal waste generation trends and identifies high-risk districts.

## 🚀 Quick Start (Web App)

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Run the App**:
    ```bash
    python app.py
    ```

3.  **Access**:
    Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

## 📊 Features
-   **Interactive Predictions**: Manually input district data to get instant forecasts.
-   **Risk Assessment**: AI evaluates growth rates to flag "High Risk" areas.
-   **Premium UI**: Modern dark theme with glassmorphism design.

## �️ Technologies Used
## 🛠️ Technologies Used
-   **Core**: Python 3.x
-   **Web Framework**: Flask
-   **AI & ML**: Scikit-Learn (Linear Regression), NumPy, Pandas
-   **Frontend**: HTML5, CSS3 (Modern Glassmorphism Design), JavaScript
-   **Data**: CSV (Waste Data), JSON (Location Database)

## 🧠 AI & Solution Description
The solution is an intelligent decision-support system for urban planners. It transforms raw historical data into actionable insights using the following AI elements:

1.  **Predictive Modeling (Linear Regression)**:
    -   The core AI engine uses **Supervised Learning** (Trend Estimation).
    -   It fits a linear trend line to the historical data (2018-2022) to mathematically project waste generation for future years (2023-2025).
    -   This allows the system to forecast demand even with limited data points.

2.  **Intelligent Data Preprocessing**:
    -   The system uses **Heuristic Logic** to detect anomalies in input data, such as unit mistmaches (e.g., entering Tons Per Day instead of Tons Per Year).
    -   It automatically normalizes these values to ensure accurate predictions.

3.  **Risk Assessment Engine**:
    -   An analytical layer classifies districts into **Low, Medium, or High Risk**.
    -   **Logic**: If the AI detects a *Growth Rate > 5%* or if the predicted volume exceeds historical maximums by 20%, it flags the district as "High Risk," mimicking an expert analyst's evaluation.

## 📁 Batch Analysis (Optional)
To process the entire `MinicipalGenerated.csv` dataset at once:
```bash
python analysis.py
```
This generates `District_Waste_Predictions.csv` with forecasts for all districts.
