import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tensorflow.keras as keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import os
import pickle
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from streamlit_option_menu import option_menu

# --- 1. CONFIGURATION AND CONSTANTS ---

# Define the base directory where your models and scaler are stored
BASE_DIR = "D:\\hack" 
SEQ_LENGTH = 24
# Placeholder for the loaded scaler
SCALER_LOADED = None 

# --- 2. DATA GENERATION AND PREPROCESSING ---

def generate_smart_home_data(hours=200000):
    """Generates a large synthetic dataset with daily patterns."""
    time = np.arange(hours)

    # Simulate Daily Patterns (24h cycles)
    day_cycle = np.sin(time * 2 * np.pi / 24)

    # 1. Energy Consumption (Higher in evenings, noisy)
    consumption = 50 + 20 * day_cycle + np.random.normal(0, 5, hours)
    consumption = np.clip(consumption, 0, 100) # Clip to 0-100 scale

    # 2. Solar Generation (Zero at night, peak at noon)
    solar_raw = 80 * np.sin((time - 6) * 2 * np.pi / 24)
    solar = np.maximum(0, solar_raw) * np.random.uniform(0.8, 1.0, hours)

    # 3. Other Features
    temperature = 20 + 5 * day_cycle + np.random.normal(0, 2, hours)

    df = pd.DataFrame({
        'consumption': consumption,
        'solar_gen': solar,
        'temperature': temperature,
        'hour': time % 24
    })
    # Create an hourly time index for clean slicing
    df.index = pd.to_datetime(pd.to_datetime('2024-01-01') + pd.to_timedelta(df.index, unit='h'))
    return df

@st.cache_data
def load_and_preprocess_data(_):
    """Generates synthetic data, scales, and prepares sequences for testing."""
    global SCALER_LOADED
    
    # --- STEP 1: Generate Data OR Load Live ---
    # REFACTOR: Using live data if available, else synthetic
    df_sensor, df_weather = load_live_data()
    
    live_X = None
    df = None
    
    if not df_sensor.empty and not df_weather.empty:
        # Try to build sequence from live data
        live_seq, df_merged = prepare_live_sequence(df_sensor, df_weather)
        if live_seq is not None:
             # Scale
             if SCALER_LOADED:
                 live_seq_scaled = SCALER_LOADED.transform(live_seq)
                 # Reshape for LSTM (1, 24, 4)
                 live_X = list([live_seq_scaled]) # Make list to be consistent with loop below if we want multiple
                 df = df_merged # For visualization
                 st.toast("Using Live Data Sources! 📡")
    
    if live_X is not None:
         return np.array(live_X), df

    if live_X is None:
        # Fallback to Synthetic if not enough live data
        st.warning("Not enough live data for sequence (need 24h). Using Synthetic Data.")
        df = generate_smart_home_data()

    
    # --- STEP 2: Scale Data ---
    # Use the globally loaded SCALER_LOADED instance
    scaled_data = SCALER_LOADED.transform(df[['consumption', 'solar_gen', 'temperature', 'hour']])

    # --- STEP 3: Create Sequences ---
    X, y_cons, y_sol = [], [], []
    for i in range(len(scaled_data) - SEQ_LENGTH):
        X.append(scaled_data[i:(i + SEQ_LENGTH)])
        y_cons.append(scaled_data[i + SEQ_LENGTH, 0])
        y_sol.append(scaled_data[i + SEQ_LENGTH, 1])
    
    X, y_cons, y_sol = np.array(X), np.array(y_cons), np.array(y_sol)
    
    # Split for Test Set (last 15% of the large dataset)
    val_size = int(len(X) * 0.85)
    X_test = X[val_size:]
    
    st.success(f"Synthetic Data Generated and Processed: {df.shape[0]} total hours. {X_test.shape[0]} test samples.")
    
    return X_test, df

# --- 3. MODEL AND SCALER LOADING ---

# --- 3. MODEL AND SCALER LOADING ---

@st.cache_resource(show_spinner="Loading Models and Scaler...")
def load_assets():
    """Loads the trained LSTM models and the MinMaxScaler object from D:\\hack."""
    global SCALER_LOADED
    try:
        # Construct full paths
        scaler_path = os.path.join(BASE_DIR, 'scaler.pkl')
        cons_model_path = os.path.join(BASE_DIR, 'consumption_model.h5')
        sol_model_path = os.path.join(BASE_DIR, 'solar_model.h5')
        
        # Load Scaler
        with open(scaler_path, 'rb') as f:
            SCALER_LOADED = pickle.load(f)
        
        # Load Keras Models
        model_cons = keras.models.load_model(cons_model_path)
        model_sol = keras.models.load_model(sol_model_path)

        return model_cons, model_sol
    except Exception as e:
        st.error(f"Error loading required files from {BASE_DIR}: {e}")
        st.info("Please ensure 'consumption_model.h5', 'solar_model.h5', and 'scaler.pkl' exist in that directory.")
        return None, None

def load_live_data():
    """Reads latest data from Sensor and Weather CSVs."""
    
    # 1. Load Simulated Sensor Data (Consumption)
    sensor_csv = "d:/hack/sensor_data.csv"
    if os.path.exists(sensor_csv):
        try:
            df_sensor = pd.read_csv(sensor_csv)
            df_sensor['timestamp'] = pd.to_datetime(df_sensor['timestamp'])
        except:
             df_sensor = pd.DataFrame()
    else:
        df_sensor = pd.DataFrame()

    # 2. Load Real Weather Data (Solar Logic)
    weather_csv = os.path.join("the-weather-scraper-master", "IMONAS34.csv")
    if os.path.exists(weather_csv):
        try:
            df_weather = pd.read_csv(weather_csv)
            # Combine Date and Time
            df_weather['timestamp'] = pd.to_datetime(df_weather['Date'] + ' ' + df_weather['Time'])
        except:
            df_weather = pd.DataFrame()
    else:
        df_weather = pd.DataFrame()
        
    return df_sensor, df_weather

def prepare_live_sequence(df_sensor, df_weather):
    """Aligns and prepares the last sequence for prediction."""
    # We need a sequence of length SEQ_LENGTH (24) to predict the NEXT hour
    # We will merge on nearest timestamp or resampling
    
    if df_sensor.empty or df_weather.empty:
        return None, None
        
    # Resample both to hourly to match model training freq (simplification)
    # Taking the mean of the hour
    df_sensor.set_index('timestamp', inplace=True)
    df_weather.set_index('timestamp', inplace=True)
    
    df_s_h = df_sensor.resample('h').mean(numeric_only=True).ffill()
    df_w_h = df_weather.resample('h').mean(numeric_only=True).ffill()
    
    # Join on index (inner join to keep aligned data)
    df_merged = df_s_h.join(df_w_h, how='inner', lsuffix='_s', rsuffix='_w')
    
    # Needs at least SEQ_LENGTH rows
    if len(df_merged) < SEQ_LENGTH:
        return None, None
        
    # Extract features matching training: 
    # ['consumption', 'solar_gen', 'temperature', 'hour']
    # Mapping real columns to features
    
    # Consumption from sensor
    consumption = df_merged['consumption'].values
    
    # Solar from Weather Station (Solar_w/m2)
    # NOTE: Model expects 'solar_gen' (0-100? or kw?). 
    # Training data solar was ~0-80. Weather station is w/m2 (0-1000+). 
    # We scale down: 1000 w/m2 ~ 100 capacity.
    solar = df_merged['Solar_w/m2'].values / 10.0 
    
    # Temperature from Weather Station (Temperature_C)
    temperature = df_merged['Temperature_C'].values
    
    # Hour of day
    hour = df_merged.index.hour.values
    
    # Construct Feature Matrix
    features = np.stack([consumption, solar, temperature, hour], axis=1)
    
    # Get last sequence
    last_seq = features[-SEQ_LENGTH:]
    return last_seq, df_merged



# --- 4. FUZZY LOGIC CONTROL DEFINITION ---

@st.cache_resource
def setup_fuzzy_controller():
    """Defines and returns the Fuzzy Control System (Decision Engine)."""
    # Antecedents (Inputs 0-100 scale)
    demand = ctrl.Antecedent(np.arange(0, 101, 1), 'demand')
    solar = ctrl.Antecedent(np.arange(0, 101, 1), 'solar')
    battery = ctrl.Antecedent(np.arange(0, 101, 1), 'battery')
    price = ctrl.Antecedent(np.arange(0, 101, 1), 'price')

    # Consequents (Outputs)
    app_reduction = ctrl.Consequent(np.arange(0, 101, 1), 'app_reduction')
    batt_action = ctrl.Consequent(np.arange(-100, 101, 1), 'batt_action') 
    grid_action = ctrl.Consequent(np.arange(-100, 101, 1), 'grid_action')

    # Membership Functions (as previously defined)
    demand['low'] = fuzz.trimf(demand.universe, [0, 0, 30])
    demand['medium'] = fuzz.trimf(demand.universe, [20, 50, 80])
    demand['high'] = fuzz.trimf(demand.universe, [70, 100, 100])

    solar['poor'] = fuzz.trimf(solar.universe, [0, 0, 30])
    solar['excellent'] = fuzz.trimf(solar.universe, [70, 100, 100])

    battery['low'] = fuzz.trimf(battery.universe, [10, 30, 50])
    battery['high'] = fuzz.trimf(battery.universe, [70, 100, 100])

    price['cheap'] = fuzz.trimf(price.universe, [0, 0, 30])
    price['expensive'] = fuzz.trimf(price.universe, [70, 100, 100])
    
    app_reduction['none'] = fuzz.trimf(app_reduction.universe, [0, 0, 20])
    app_reduction['aggressive'] = fuzz.trimf(app_reduction.universe, [70, 100, 100])

    batt_action['discharge'] = fuzz.trimf(batt_action.universe, [-100, -100, -50])
    batt_action['charge'] = fuzz.trimf(batt_action.universe, [50, 100, 100])
    batt_action['maintain'] = fuzz.trimf(batt_action.universe, [-30, 0, 30])

    grid_action['buy'] = fuzz.trimf(grid_action.universe, [-100, -100, -50])
    grid_action['sell'] = fuzz.trimf(grid_action.universe, [50, 100, 100])

    # Rule Set
    rules = [
        ctrl.Rule(demand['high'] & price['expensive'], app_reduction['aggressive']),
        ctrl.Rule(solar['excellent'] & battery['low'], batt_action['charge']),
        ctrl.Rule(solar['excellent'] & battery['high'], grid_action['sell']),
        ctrl.Rule(demand['high'] & battery['high'] & price['expensive'], batt_action['discharge']),
        ctrl.Rule(demand['medium'] & battery['low'] & price['cheap'], batt_action['charge']),
        ctrl.Rule(solar['poor'] & demand['low'], batt_action['maintain'])
    ]

    energy_ctrl = ctrl.ControlSystem(rules)
    
    # Pack variables for external use
    fuzzy_vars = {
        'demand': demand,
        'solar': solar,
        'battery': battery,
        'price': price,
        'app_reduction': app_reduction,
        'batt_action': batt_action,
        'grid_action': grid_action
    }
    
    return ctrl.ControlSystemSimulation(energy_ctrl), fuzzy_vars

# --- 5. CORE SIMULATION LOGIC ---

@st.cache_data(show_spinner="Running Neuro-Fuzzy Simulation...")
def run_simulation(X_test, _model_cons, _model_sol, _energy_sim):
    """Predicts, runs fuzzy logic, and returns results."""
    TEST_HOURS = 48
    
    # 1. Generate Raw Predictions
    pred_cons_raw = _model_cons.predict(X_test[:TEST_HOURS], verbose=0).flatten()
    pred_sol_raw = _model_sol.predict(X_test[:TEST_HOURS], verbose=0).flatten()

    # 2. Apply Fallback (Persistence) if model output is flat zero
    if np.mean(pred_cons_raw) < 0.05:
        pred_cons_raw = X_test[:TEST_HOURS, -1, 0] 
    if np.mean(pred_sol_raw) < 0.05:
        if np.mean(X_test[:TEST_HOURS, -1, 1]) > 0.05:
             pred_sol_raw = X_test[:TEST_HOURS, -1, 1]
        
    # 3. Scale for Fuzzy Logic (0-1 -> 0-100 Score)
    fuzzy_demand = np.clip(pred_cons_raw * 100, 0, 100)
    fuzzy_solar = np.clip(pred_sol_raw * 100, 0, 100)
    
    results = []
    current_battery_level = 50.0 # Initial SoC

    # 4. Run Fuzzy Control Loop (Simulated Environment)
    for t in range(TEST_HOURS):
        time_of_day = t % 24
        # Simulated TOU Price Logic (Peak 4 PM to 8 PM)
        if 16 <= time_of_day <= 20: 
            grid_price = 90
        elif 9 <= time_of_day <= 15: 
            grid_price = 30
        else: 
            grid_price = 10
            
        # Set Inputs
        _energy_sim.input['demand'] = fuzzy_demand[t]
        _energy_sim.input['solar'] = fuzzy_solar[t]
        _energy_sim.input['battery'] = current_battery_level
        _energy_sim.input['price'] = grid_price
        
        _energy_sim.compute()
        
        # Update Battery (simple linear model)
        soc_change = _energy_sim.output.get('batt_action', 0) / 100.0 * 5 # Max 5% change
        current_battery_level = np.clip(current_battery_level + soc_change, 0, 100)

        results.append({
            'Hour': t,
            'Demand_Score': fuzzy_demand[t],
            'Solar_Score': fuzzy_solar[t],
            'Battery_Level': current_battery_level,
            'Price_Score': grid_price,
            'Appliance_Reduction': _energy_sim.output.get('app_reduction', 0),
            'Battery_Action': _energy_sim.output.get('batt_action', 0),
            'Grid_Action': _energy_sim.output.get('grid_action', 0)
        })

    return pd.DataFrame(results)

# --- 6. STREAMLIT APP LAYOUT & ROUTING ---

@st.cache_data(ttl=1)
def load_weather_data():
    """
    Loads weather data from CSV. 
    TTL set to 1 second (effectively no cache for human interaction speeds) 
    to ensure we always get the latest data from the real-time scraper.
    """
    csv_path = os.path.join("the-weather-scraper-master", "IMONAS34.csv")
    if not os.path.exists(csv_path):
        return None
    
    try:
        df = pd.read_csv(csv_path)
        # Parse Date and Time into a single Datetime object for plotting
        df['datetime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
        return df
    except Exception as e:
        st.error(f"Error loading weather data: {e}")
        return None

def render_weather_dashboard():
    st.title("🌦️ Real-Time Weather Station Dashboard")
    st.caption("Data source: Local Weather Station (IMONAS34)")
    
    # Manual Refresh Button
    if st.button("🔄 Refresh Data"):
        load_weather_data.clear()
        st.rerun()

    df = load_weather_data()
    
    if df is None:
        st.warning("Weather data file not found. Please ensure the scraper is running.")
        return

    if df.empty:
        st.warning("Weather data file is empty.")
        return

    # Get latest reading
    latest = df.iloc[-1]
    
    st.markdown(f"### Latest Reading: {latest['datetime']}")
    
    # Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Temperature", f"{latest['Temperature_C']} °C")
    m2.metric("Humidity", f"{latest['Humidity_%']} %")
    m3.metric("Wind Speed", f"{latest['Speed_kmh']} km/h")
    m4.metric("Pressure", f"{latest['Pressure_hPa']} hPa")
    
    st.markdown("---")
    
    # Charts
    st.markdown("### 🌡️ Temperature & Dew Point")
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=df['datetime'], y=df['Temperature_C'], name='Temperature', line=dict(color='#ff4b4b')))
    fig1.add_trace(go.Scatter(x=df['datetime'], y=df['Dew_Point_C'], name='Dew Point', line=dict(color='#00d4ff', dash='dot')))
    fig1.update_layout(height=300, margin=dict(l=0,r=0,t=0,b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#fafafa'))
    st.plotly_chart(fig1, use_container_width=True)
    
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 💧 Humidity")
        fig2 = go.Figure(go.Scatter(x=df['datetime'], y=df['Humidity_%'], name='Humidity', fill='tozeroy', line=dict(color='#00d4ff')))
        fig2.update_layout(height=250, margin=dict(l=0,r=0,t=0,b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#fafafa'))
        st.plotly_chart(fig2, use_container_width=True)
        
        st.markdown("### ☀️ Solar Radiation")
        fig3 = go.Figure(go.Scatter(x=df['datetime'], y=df['Solar_w/m2'], name='Solar', fill='tozeroy', line=dict(color='#ffa500')))
        fig3.update_layout(height=250, margin=dict(l=0,r=0,t=0,b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#fafafa'))
        st.plotly_chart(fig3, use_container_width=True)
        
    with c2:
        st.markdown("### 💨 Wind Speed & Gust")
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=df['datetime'], y=df['Speed_kmh'], name='Speed', line=dict(color='#00ff00')))
        fig4.add_trace(go.Scatter(x=df['datetime'], y=df['Gust_kmh'], name='Gust', line=dict(color='#006400', dash='dot')))
        fig4.update_layout(height=250, margin=dict(l=0,r=0,t=0,b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#fafafa'))
        st.plotly_chart(fig4, use_container_width=True)
        
        st.markdown("### 🕶️ UV Index")
        fig5 = go.Figure(go.Bar(x=df['datetime'], y=df['UV'], name='UV', marker_color='#9400D3'))
        fig5.update_layout(height=250, margin=dict(l=0,r=0,t=0,b=0), paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#fafafa'))
        st.plotly_chart(fig5, use_container_width=True)


    st.subheader("Raw Data (Last 10 Entries)")
    st.dataframe(df.tail(10), use_container_width=True)


def render_smart_home_dashboard():
    st.title("🏡 Neuro-Fuzzy Smart Home Energy Management System")
    st.caption(f"Assets loaded from: {BASE_DIR}")
    st.markdown("---")

    # Load Models and Scaler
    model_cons, model_sol = load_assets()
    if model_cons is None:
        return # Stop if assets failed to load

    # Load Data & Setup Fuzzy Control
    # The '_' argument is just a placeholder, as the function generates data internally.
    # Load Data & Setup Fuzzy Control
    X_test, df_raw = load_and_preprocess_data(None) 
    energy_sim, fuzzy_vars = setup_fuzzy_controller()
    
    # Run Simulation
    results_df = run_simulation(X_test, model_cons, model_sol, energy_sim)
    
    # DEBUG: Check if results are zero
    with st.expander("🛠️ Debug System Internals"):
        st.write("Input (X_test) Stats:", pd.DataFrame(X_test.reshape(-1, 4), columns=['cons', 'sol', 'temp', 'hr']).describe())
        st.write("Results Head:", results_df.head())
        if results_df['Demand_Score'].sum() == 0:
            st.error("⚠️ Demand Prediction is all ZEROS.")
        if results_df['Grid_Action'].sum() == 0:
            st.warning("⚠️ Grid Action is all ZEROS (Fuzzy Logic might be idle).")
    
    # --- DASHBOARD LAYOUT ---
    
    # --- DASHBOARD LAYOUT ---
    
    st.markdown("### 1. Real-time Energy Flow & Prediction")
    
    # Create Plotly Chart for Predictions
    fig_pred = make_subplots(specs=[[{"secondary_y": True}]])
    
    # Add sequences
    fig_pred.add_trace(go.Scatter(y=results_df['Demand_Score'], name="Demand (Score)",
                         line=dict(color='#ff4b4b', width=2)), secondary_y=False)
    fig_pred.add_trace(go.Scatter(y=results_df['Solar_Score'], name="Solar (Score)",
                         line=dict(color='#ffa500', width=2)), secondary_y=False)
    fig_pred.add_trace(go.Scatter(y=results_df['Battery_Level'], name="Battery Level %",
                         line=dict(color='#00d4ff', width=2, dash='dot')), secondary_y=True)
                         
    fig_pred.update_layout(
        title_text="Forecast Overview (48h)",
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#fafafa'),
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    fig_pred.update_yaxes(title_text="Methods (0-100)", secondary_y=False, gridcolor='#333')
    fig_pred.update_yaxes(title_text="Battery %", secondary_y=True, showgrid=False)
    
    st.plotly_chart(fig_pred, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### System Actions")
        fig_act = go.Figure()
        fig_act.add_trace(go.Scatter(y=results_df['Battery_Action'], name="Battery (Charge/Discharge)",
                            fill='tozeroy', line=dict(color='#00ff00')))
        fig_act.add_trace(go.Scatter(y=results_df['Grid_Action'], name="Grid (Sell/Buy)",
                            fill='tozeroy', line=dict(color='#ff00ff')))
        
        fig_act.update_layout(
             plot_bgcolor='rgba(0,0,0,0)',
             paper_bgcolor='rgba(0,0,0,0)',
             font=dict(color='#fafafa'),
             height=300,
             margin=dict(l=20, r=20, t=30, b=20),
             legend=dict(orientation="h", y=-0.2)
        )
        st.plotly_chart(fig_act, use_container_width=True)

    with col2:
         st.markdown("#### Cost Analysis")
         # Simple aggregate metrics in a nice box
         total_buy = results_df[results_df['Grid_Action'] < 0]['Grid_Action'].abs().sum()
         avg_price = results_df[results_df['Grid_Action'] < 0]['Price_Score'].mean()
         
         st.metric("Grid Energy Bought", f"{total_buy:.1f} Units", delta_color="inverse")
         st.metric("Avg Price During Buy", f"{avg_price:.1f} (Index)", delta="-High Price")

    st.markdown("---")
    
    
    # --- METRICS AND EXPLANATION ---
    st.markdown("### 2. Fuzzy Logic Decision Explorer")


    # Fuzzy Logic Decision Explanation

    
    hour_to_inspect = st.slider("Select Hour to Inspect Decision:", 0, 47, 10)
    
    inputs = {
        'demand': results_df.iloc[hour_to_inspect]['Demand_Score'],
        'solar': results_df.iloc[hour_to_inspect]['Solar_Score'],
        'battery': results_df.iloc[hour_to_inspect]['Battery_Level'],
        'price': results_df.iloc[hour_to_inspect]['Price_Score']
    }
    
    # Re-run simulation for visualization
    # Note: We need a fresh simulation object or just re-compute on the existing one if we want to visualize "what if"
    # But for visualization of the *current* state in the loop, we can't easily jump back.
    # The 'energy_sim' passed in is the state at the END of the loop.
    
    # Let's create a temporary simulation for this interactive slider
    temp_sim = ctrl.ControlSystemSimulation(energy_sim.ctrl)
    
    temp_sim.input['demand'] = inputs['demand']
    temp_sim.input['solar'] = inputs['solar']
    temp_sim.input['battery'] = inputs['battery']
    temp_sim.input['price'] = inputs['price']
    temp_sim.compute()

    d1, d2, d3, d4 = st.columns(4)
    d1.info(f"Demand: **{inputs['demand']:.1f}**")
    d2.info(f"Solar: **{inputs['solar']:.1f}**")
    d3.info(f"Battery: **{inputs['battery']:.1f}**%")
    d4.info(f"Price: **{inputs['price']:.1f}** (TOU Score)")
    
    st.success(f"Final Decision at Hour {hour_to_inspect}:")
    st.code(f"""
    - Appliance Reduction: {temp_sim.output.get('app_reduction', 0):.1f} %
    - Battery Action: {temp_sim.output.get('batt_action', 0):.1f} (Charge > 0 / Discharge < 0)
    - Grid Interaction: {temp_sim.output.get('grid_action', 0):.1f} (Sell > 0 / Buy < 0)
    """)
    
    st.subheader("Decision Explanations (Membership View)")
    # Show one key input's membership for explanation
    try:
        fig, ax = plt.subplots(figsize=(8, 4))
        
        # Use the real 'demand' variable from the controller setup
        if 'demand' in fuzzy_vars:
             # Manual Plotting for Robustness in Streamlit
             var = fuzzy_vars['demand']
             
             # Plot each membership function
             for label, term in var.terms.items():
                 ax.plot(var.universe, term.mf, label=label, linewidth=1.5)
             
             # Format the plot
             ax.set_title('Input Variable: Demand')
             ax.legend()
             ax.grid(True, alpha=0.3)
             ax.set_ylim(-0.05, 1.05)
             
             # Plot Current Value
             current_val = inputs['demand']
             ax.vlines(current_val, 0, 1, colors='r', linestyles='dashed', label='Current Input')
             # Annotation
             ax.text(current_val + 2, 0.9, f"Input: {current_val:.1f}", color='r', fontweight='bold')
             
             st.pyplot(fig, clear_figure=True)
        else:
             st.warning("Demand variable not found for plotting.")
             
    except Exception as e:
        st.error(f"Plotting Error: {e}")


# --- 7. UI STYLING ---

def inject_custom_css():
    st.markdown("""
    <style>
        /* Main Container */
        .main {
            background-color: #0e1117;
            color: #fafafa;
        }
        
        /* Metric Cards */
        [data-testid="stMetricValue"] {
            font-size: 2rem;
            font-weight: 700;
            color: #00d4ff;
        }
        [data-testid="stMetricLabel"] {
            font-size: 1rem;
            color: #b0b0b0;
        }
        
        /* Sidebar */
        [data-testid="stSidebar"] {
            background-color: #161b22;
        }
        
        /* Custom Headers */
        h1, h2, h3 {
            font-family: 'Segoe UI', sans-serif;
            font-weight: 600;
        }
        h1 {
            color: #ffffff;
            background: linear-gradient(90deg, #00d4ff, #0055ff);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
    </style>
    """, unsafe_allow_html=True)


def main():
    st.set_page_config(layout="wide", page_title="Neuro-Fuzzy Energy System", page_icon="⚡")
    inject_custom_css()
    
    with st.sidebar:
        st.image("https://img.icons8.com/nucleo-color/96/smart-home-shield.png", width=64)
        st.title("Smart Home EMS")
        
        selected = option_menu(
            "Navigation",
            ["Dashboard", "Weather Station", "Settings"],
            icons=['speedometer', 'cloud-sun', 'gear'],
            menu_icon="cast",
            default_index=0,
            styles={
                "nav-link-selected": {"background-color": "#0055ff"},
            }
        )
        
        st.info(f"System Status: **ONLINE** 🟢")

    if selected == "Dashboard":
        render_smart_home_dashboard()
    elif selected == "Weather Station":
        render_weather_dashboard()
    elif selected == "Settings":
        st.title("⚙️ Settings")
        st.write("Configuration options coming soon.")

if __name__ == '__main__':
    main()
