# Neuro-Fuzzy Smart Home Energy Management System (EMS)

## Overview
The **Neuro-Fuzzy Smart Home EMS** is a hybrid AI solution designed to optimize energy usage in a smart home environment. It synthesizes the predictive power of **Deep Learning (LSTM)** with the human-like decision-making capabilities of **Fuzzy Logic**. The system intelligently manages energy resources—such as batteries and appliance usage—by forecasting future needs and reacting to fluctuating conditions like grid prices and battery levels.

## System Architecture
The system operates on a linear decision pipeline:
**Generate/Sense Data → Predict Future (LSTM) → Decide Action (Fuzzy Logic) → Visualize (Streamlit)**

### 1. Predictive Layer (The "Neuro" Part)
*   **Goal:** Forecast future energy consumption and solar generation to anticipate needs before they happen.
*   **Model:** **LSTM (Long Short-Term Memory)** Neural Networks (Sequential architecture with 32+ units).
*   **Inputs (Past 24 Hours):**
    *   Energy Consumption history
    *   Solar Generation history
    *   Temperature
    *   Time of Day
*   **Outputs (Next Hour):** Predicted Consumption Demand and Solar Generation.
*   **Training Data:** Synthetic dataset simulating daily usage patterns (evening peaks) and solar cycles (noon peaks).

### 2. Control Layer (The "Fuzzy" Part)
*   **Goal:** Make logical decisions based on predictions and the current state, handling uncertainty (e.g., "Price is *somewhat* high").
*   **Framework:** `scikit-fuzzy` Control System.
*   **Inputs (Antecedents):**
    *   **Demand (0-100):** Predicted energy need (Low, Medium, High).
    *   **Solar (0-100):** Predicted generation (Poor, Moderate, Excellent).
    *   **Battery (0-100):** Current State of Charge (Critical, Low, Medium, High).
    *   **Price (0-100):** Current Grid Price (Cheap, Normal, Expensive).
*   **Outputs (Consequents):**
    *   **Appliance Reduction:** Decision to reduce load (None -> Aggressive).
    *   **Battery Action:** Decision to Charge (+) or Discharge (-).
    *   **Grid Action:** Decision to Sell to (+) or Buy from (-) the grid.

## File Breakdown

### `raia_sim_data.py` (The "Lab" / Training Backend)
This script acts as the backend pipeline for creating the system's "assets."
*   **Data Simulation:** Generates synthetic hourly data using sine waves and noise to mimic realistic patterns.
*   **LSTM Training:** Preprocesses data `MinMaxScaler`, creates time-series sequences, and trains the LSTM models (`model_cons`, `model_sol`).
*   **Fuzzy Logic Setup:** Defines the specific membership functions (triangle shapes) and the Rule Base (e.g., *IF Price is High AND Demand is High THEN Reduce Appliances*).
*   **Export:** Saves the trained `consumption_model.h5`, `solar_model.h5`, and `scaler.pkl` files.

### `app.py` (The "Production" / Dashboard)
This is the user-facing runtime application.
*   **Initialization:** Loads the saved LSTM models and Scaler. It reconstructs the Fuzzy Logic controller in real-time.
*   **Simulation Engine:**
    1.  Generates a fresh test dataset.
    2.  Runs the LSTMs to predict the next 48 hours.
    3.  Iterates through each hour, feeding predictions + simulated dynamic prices into the Fuzzy Controller.
    4.  Updates the virtual Battery status based on the Fuzzy output.
*   **Visualization:**
    *   **Real-time Charts:** Visualizes predicted Demand vs. Solar and the resulting Battery/Grid actions.
    *   **Performance Metrics:** Calculates "Net Grid Action" (Profit/Loss), "Max Demand Reduction," and "Cost Avoidance."
    *   **Decision Explorer:** An interactive slider allowing specific hours to be inspected to understand *why* the AI made a decision.

## Getting Started

### Prerequisites
*   Python 3.9+
*   TensorFlow / Keras
*   Streamlit
*   Scikit-Fuzzy
*   Scikit-Learn
*   Pandas, NumPy, Matplotlib

### Installation
1.  Install the required dependencies:
    ```bash
    pip install streamlit tensorflow tf-keras scikit-fuzzy scikit-learn pandas numpy matplotlib
    ```

### Running the Application
1.  Ensure the trained assets (`consumption_model.h5`, `solar_model.h5`, `scaler.pkl`) are in the project directory.
    *   *Note: If missing, run the training script or `retrain_models.py` first.*
2.  Launch the Streamlit dashboard:
    ```bash
    streamlit run app.py
    ```
