# ==========================================================
# APP.PY - ABUJA ONLY - FINAL FIXED VERSION
# Fixes: NASA lag, Sunset != Cloudy, Open-Meteo demoted, PV 0.85 loss, RELATIVE thresholds
# ==========================================================
import random
import os
import streamlit as st
import pandas as pd
import numpy as np
import requests
import joblib
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

LAGOS_TZ = ZoneInfo("Africa/Lagos")
def lagos_now():
    return datetime.now(LAGOS_TZ)
def lagos_hour():
    return datetime.now(LAGOS_TZ).hour

RANDOM_STATE = 42
random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
os.environ['PYTHONHASHSEED'] = str(RANDOM_STATE)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SYSTEM_LOSS = 0.85  # 15% loss for inverter + cables + dust

st.set_page_config(page_title="Abuja Solar Forecast", page_icon="☀️", layout="wide")

st.markdown("""
<style>
.phone-banner { display: none !important; }
@media (max-width: 768px) {
    .phone-banner { display: block !important; animation: bannerPulse 1.5s infinite !important; }
    @keyframes bannerPulse {
        0% { transform: scale(1); box-shadow: 0 0 0px #FFA500; }
        50% { transform: scale(1.02); box-shadow: 0 0 20px #FFA500; }
        100% { transform: scale(1); box-shadow: 0 0 0px #FFA500; }
    }
    [data-testid="collapsedControl"],
    [data-testid="stSidebarCollapsedControl"],
    [data-testid="stSidebarCollapseButton"] {
        background-color: #FFA500 !important; border-radius: 12px !important; box-shadow: 0 0 15px #FFA500 !important;
    }
}
div[data-testid="stExpander"] summary { font-size: 0.9rem !important; color: #666 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="phone-banner" style="background-color:#FFF3CD; padding:12px; border-radius:8px; border:1px solid #FFA500; color:#664D03; font-weight:600;">
👈 TAP >> TOP-LEFT TO OPEN CONTROLS - Change Battery, User Type, Forecast Days
</div>
""", unsafe_allow_html=True)

@st.dialog("👈 Open Controls First!")
def show_controls_popup():
    st.markdown("""
    ### To use this app on phone:
    1. Tap **>>** at the TOP-LEFT corner
    2. Sidebar will open
    3. Change:
       - 🔋 Battery - Pick your battery type, how many, inverter lights
       - 👤 I am a... (Homeowner / Grid Operator)
       - 📅 Forecast Days
    4. Tap **🚀 Get Live Forecast**
    On laptop, sidebar is already open on the left.
    """)
    if st.button("✅ Got it, Show Me Forecast", use_container_width=True):
        st.rerun()

if "popup_shown" not in st.session_state:
    st.session_state.popup_shown = True
    show_controls_popup()

st.title("☀️ Abuja Solar Power Forecast")
st.markdown("Live solar prediction using NASA POWER API + Machine Learning | Capstone Project")
LAT, LON = 9.08, 7.49

@st.cache_data(ttl=3600)
def fetch_live_nasa_data(days_back=35):
    end_date = lagos_now() - timedelta(days=3)
    start_date = end_date - timedelta(days=days_back)
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    param_sets = [
        "ALLSKY_SFC_SW_DWN,T2M,RH2M,WS2M,PS,CLOUD_AMT_DAY",
        "ALLSKY_SFC_SW_DWN,T2M,RH2M,WS2M,PS",
        "ALLSKY_SFC_SW_DWN,T2M,RH2M,WS2M",
    ]
    headers = {"User-Agent": "Mozilla/5.0 Streamlit Abuja Solar App"}
    for param_str in param_sets:
        try:
            params = {
                "parameters": param_str, "community": "RE",
                "longitude": LON, "latitude": LAT,
                "start": start_date.strftime("%Y%m%d"),
                "end": end_date.strftime("%Y%m%d"),
                "format": "JSON"
            }
            response = requests.get(url, params=params, headers=headers, timeout=30)
            if response.status_code != 200:
                continue
            data = response.json()
            params_dict = data['properties']['parameter']
            df = pd.DataFrame(params_dict)
            df.index = pd.to_datetime(df.index, format='%Y%m%d')
            df = df.reset_index().rename(columns={'index': 'date'})
            rename_map = {
                'ALLSKY_SFC_SW_DWN': 'irradiance (kW-hr/m^2/day)', 'T2M': 'temperature (C)',
                'RH2M': 'humidity (%)', 'WS2M': 'wind_speed (m/s)', 'PS': 'pressure (kPa)',
                'CLOUD_AMT_DAY': 'cloud_cover (%)'
            }
            df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
            if 'cloud_cover (%)' not in df.columns:
                df['cloud_cover (%)'] = 20.0
            df = df.replace(-999, np.nan)
            df = df.dropna(subset=['irradiance (kW-hr/m^2/day)'])
            if len(df) < 10:
                continue
            df = df.sort_values('date').reset_index(drop=True)
            df = df.interpolate(limit_direction='both').ffill().bfill()
            df['month'] = df['date'].dt.month
            df['day_of_year'] = df['date'].dt.dayofyear
            df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
            df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
            df['day_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365.25)
            df['day_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365.25)
            for lag in [1, 2, 3, 7]:
                df[f'irradiance_lag_{lag}'] = df['irradiance (kW-hr/m^2/day)'].shift(lag)
            df['irradiance_roll_7'] = df['irradiance (kW-hr/m^2/day)'].shift(1).rolling(7).mean()
            df = df.dropna().reset_index(drop=True)
            if len(df) == 0:
                continue
            return df
        except Exception:
            continue
    return None

@st.cache_data(ttl=600)
def fetch_live_weather_openmeteo():
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": LAT, "longitude": LON,
        "current": "temperature_2m,relative_humidity_2m,cloud_cover,shortwave_radiation,wind_speed_10m",
        "hourly": "shortwave_radiation,temperature_2m,cloud_cover",
        "timezone": "Africa/Lagos", "forecast_days": 2
    }
    try:
        r = requests.get(url, params=params, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
        if r.status_code != 200:
            return None
        j = r.json()
        cur = j.get("current", {})
        hourly = j.get("hourly", {})
        return {
            "time": cur.get("time", ""), "temp_live": cur.get("temperature_2m"),
            "humidity_live": cur.get("relative_humidity_2m"), "cloud_live": cur.get("cloud_cover"),
            "radiation_live": cur.get("shortwave_radiation"), "wind_live": cur.get("wind_speed_10m"),
            "hourly_time": hourly.get("time", []), "hourly_radiation": hourly.get("shortwave_radiation", []),
            "hourly_temp": hourly.get("temperature_2m", []), "hourly_cloud": hourly.get("cloud_cover", []),
        }
    except Exception:
        return None

@st.cache_resource
def load_trained_model():
    try:
        model = joblib.load(os.path.join(BASE_DIR, 'best_model.pkl'))
        features = joblib.load(os.path.join(BASE_DIR, 'feature_list.pkl'))
        return model, features, True
    except Exception as e:
        st.error(f"Model load failed: {e}")
        return None, None, False

# --- SIDEBAR ---
st.sidebar.header("🎛️ User Controls")
location = st.sidebar.selectbox("📍 Location", ["Abuja, FCT"])
forecast_days = st.sidebar.slider("Forecast Days", 1, 7, 3)
user_type = st.sidebar.selectbox("👤 I am a...", ["Grid Operator", "Mini-Grid Operator", "Homeowner"])
get_forecast = st.sidebar.button("🚀 Get Live Forecast")

st.sidebar.markdown("---")
st.sidebar.header("☀️ Your Solar Panel")
st.sidebar.caption("Enter your own panel size - so it works for big or small panels.")
panel_area = st.sidebar.number_input("Panel Area (m²) - Check your panel label", min_value=1.0, max_value=100.0, value=10.0, step=1.0)
panel_eff_pct = st.sidebar.number_input("Panel Efficiency (%)", min_value=5.0, max_value=30.0, value=18.0, step=0.5)
PANEL_EFF = panel_eff_pct / 100.0
# FIX: RELATIVE THRESHOLDS - max power YOUR panel can ever make at 1000 W/m2
MAX_POSSIBLE_KW = panel_area * PANEL_EFF * SYSTEM_LOSS
st.sidebar.success(f"✅ Using: **{panel_area:.1f} m²** at **{panel_eff_pct:.1f}%** efficiency")
st.sidebar.caption(f"Your panel max: **{MAX_POSSIBLE_KW:.2f} kW** at perfect noon sun (after 15% loss)")

st.sidebar.markdown("---")
st.sidebar.header("🔋 Battery Advice")
st.sidebar.caption("Don't worry about kWh - just pick what you have, we calculate it for you.")
battery_type = st.sidebar.selectbox("What battery do you have? (Check label on battery)",
    ["200Ah 12V - Big Tubular / Inverter Battery (Common)", "220Ah 12V - Big Tubular",
     "150Ah 12V - Medium Battery", "100Ah 12V - Small Battery", "I don't know - Use Small House Default"])
if "200Ah" in battery_type:
    kwh_per_battery = 2.4
elif "220Ah" in battery_type:
    kwh_per_battery = 2.64
elif "150Ah" in battery_type:
    kwh_per_battery = 1.8
elif "100Ah" in battery_type:
    kwh_per_battery = 1.2
else:
    kwh_per_battery = 2.4
num_batteries = st.sidebar.selectbox("How many batteries do you have?", [1, 2, 3, 4], index=1)
battery_size = kwh_per_battery * num_batteries
st.sidebar.success(f"✅ Your battery can hold: **{battery_size:.1f} kWh** - Calculated automatically")
battery_bars = st.sidebar.selectbox("How full is your battery now? (Look at inverter lights)",
    ["🟩🟩🟩🟩 Full - 4 lights", "🟩🟩🟩⬜ Almost Full - 3 lights", "🟩🟩⬜⬜ Half - 2 lights", "🟩⬜⬜⬜ Low - 1 light", "⬜⬜⬜⬜ Empty - No light / Red light"], index=2)
if "4 lights" in battery_bars:
    battery_now_pct = 100
elif "3 lights" in battery_bars:
    battery_now_pct = 75
elif "2 lights" in battery_bars:
    battery_now_pct = 50
elif "1 light" in battery_bars:
    battery_now_pct = 25
else:
    battery_now_pct = 5
st.sidebar.caption(f"That's about {battery_now_pct}% full")
st.sidebar.markdown("What will you use today? (Tick all)")
use_fridge = st.sidebar.checkbox("🧊 Fridge", value=True)
use_fans = st.sidebar.checkbox("🌀 Fans (2 fans)", value=True)
use_lights = st.sidebar.checkbox("💡 Lights (5 bulbs)", value=True)
use_tv = st.sidebar.checkbox("📺 TV")
use_pump = st.sidebar.checkbox("💧 Water Pump")
use_washing = st.sidebar.checkbox("👕 Washing Machine")
daily_load = 0.0
if use_fridge: daily_load += 1.5
if use_fans: daily_load += 1.0
if use_lights: daily_load += 0.8
if use_tv: daily_load += 0.8
if use_pump: daily_load += 1.0
if use_washing: daily_load += 1.0
if daily_load == 0: daily_load = 2.0
st.sidebar.success(f"✅ You will use about: **{daily_load:.1f} kWh today** - Calculated automatically")

st.sidebar.markdown("---")
st.sidebar.header("🩺 Battery Health")
battery_age_months = st.sidebar.number_input("How long have you been using this battery? (months ago)", min_value=0, max_value=120, value=12, step=1)
charge_how_often = st.sidebar.selectbox("How often do you charge it?",
    ["Every day", "Every 2 days", "Every 3-4 days", "Only when NEPA goes off (about once a week)"])
days_old = battery_age_months * 30
if charge_how_often == "Every day":
    battery_cycles = days_old / 1
elif charge_how_often == "Every 2 days":
    battery_cycles = days_old / 2
elif charge_how_often == "Every 3-4 days":
    battery_cycles = days_old / 3.5
else:
    battery_cycles = days_old / 7

if not get_forecast:
    st.info("👈 Click **Get Live Forecast** to fetch live NASA data for Abuja")
    st.markdown("### ☀️ What This System Does")
    st.markdown("""
    - Fetches **live weather** for Abuja from NASA POWER API
    - Uses **Machine Learning** (Linear Regression vs XGBoost vs Random Forest) to predict solar irradiance
    - Converts irradiance to **YOUR power** using YOUR panel area & efficiency
    - Shows **hourly forecast**, **30-day trend**, and **recommendation** for your user type
    - Random State = 42 fixed, so results are reproducible
    """)
    st.stop()

with st.spinner("Fetching live NASA data for Abuja..."):
    df = fetch_live_nasa_data()
if df is None or len(df) == 0:
    st.error("No live data. Check internet and try again.")
    st.stop()

model, features, model_loaded = load_trained_model()
if model_loaded:
    x_live = df[features]
    pred_all_irradiance = model.predict(x_live)
    pred_irradiance = float(pred_all_irradiance[-1])
    pred_irradiance = max(0, pred_irradiance)
    last_temp = float(df.iloc[-1]['temperature (C)'])
    temp_factor = 1 - 0.004 * max(0, last_temp - 25)
    pred_pv = pred_irradiance * panel_area * PANEL_EFF * temp_factor / 5.5 * SYSTEM_LOSS
    pred_pv = max(0, float(pred_pv))
    st.success(f"✅ Model loaded: Predicted Irradiance = {pred_irradiance:.2f} kW-hr/m²/day → Your Power = {pred_pv:.2f} kW (after 15% inverter/cable loss)")
else:
    last = df.iloc[-1]
    pred_irradiance = float(last['irradiance (kW-hr/m^2/day)'])
    temp_factor = 1 - 0.004 * max(0, last['temperature (C)'] - 25)
    pred_pv = pred_irradiance * panel_area * PANEL_EFF * temp_factor / 5.5 * SYSTEM_LOSS
    pred_pv = max(0, float(pred_pv))
    st.warning("⚠️ best_model.pkl not found. Using physics formula as demo.")

live = fetch_live_weather_openmeteo()
now_hour_live = lagos_hour()
is_evening = now_hour_live >= 17 or now_hour_live < 6
is_sunset_soon = now_hour_live >= 16

hours = np.arange(24)
solar_curve = np.maximum(0, np.sin((hours - 6) / 12 * np.pi)) ** 1.5
hourly_forecast = np.round(solar_curve * pred_pv, 2)
if live is not None and live.get("hourly_radiation"):
    try:
        real_hourly = []
        for i in range(24):
            if i < len(live["hourly_radiation"]):
                rad = live["hourly_radiation"][i] or 0
                temp_h = live["hourly_temp"][i] if i < len(live.get("hourly_temp", [])) else 25
                temp_factor_h = 1 - 0.004 * max(0, temp_h - 25)
                pv_h = (rad / 1000.0) * panel_area * PANEL_EFF * temp_factor_h * SYSTEM_LOSS
                real_hourly.append(round(max(0, pv_h), 2))
            else:
                real_hourly.append(0.0)
        if sum(real_hourly) > 0:
            hourly_forecast = np.array(real_hourly)
    except Exception:
        pass

avg_power = hourly_forecast.mean()
daytime_hours = hourly_forecast[6:19]
avg_daytime = float(daytime_hours.mean()) if len(daytime_hours) > 0 else float(avg_power)
# FIX: Relative ratio for Homeowner / Mini-Grid
avg_daytime_ratio = avg_daytime / MAX_POSSIBLE_KW if MAX_POSSIBLE_KW > 0 else 0

pv_now = float(hourly_forecast[lagos_hour()]) if len(hourly_forecast) == 24 else float(pred_pv)
if live is not None and live.get("radiation_live") is not None:
    live_rad = live["radiation_live"] or 0
    live_temp_for_pv = live.get("temp_live") or 25
    temp_factor_live = 1 - 0.004 * max(0, live_temp_for_pv - 25)
    pv_from_live = (live_rad / 1000.0) * panel_area * PANEL_EFF * temp_factor_live * SYSTEM_LOSS
    pv_now = round(max(0, pv_from_live), 2)

# FIX: PV Now ratio
pv_now_ratio = pv_now / MAX_POSSIBLE_KW if MAX_POSSIBLE_KW > 0 else 0

# ==========================================================
# DISPLAY 1: MAIN FORECAST FIRST - NASA + ML
# ==========================================================
st.subheader(f"📊 Live Forecast for Abuja - {lagos_now().strftime('%d %b %Y')} | NASA + ML Model")
col1, col2, col3, col4 = st.columns(4)
last = df.iloc[-1]
irradiance_today = last['irradiance (kW-hr/m^2/day)']
pv_output = pv_now
now_hour_forecast = lagos_hour()
is_evening_forecast = now_hour_forecast >= 17 or now_hour_forecast < 6
with col1:
    st.metric("☀️ Sunlight Today", f"{irradiance_today:.2f} kWh")
    if is_evening_forecast or is_sunset_soon:
        if irradiance_today >= 5.5:
            st.caption("☀️ Today Was Sunny - Sun is setting")
        elif irradiance_today >= 3.5:
            st.caption("⛅ Today Was Fair - Sun is setting")
        else:
            st.caption("🌧️ Today Was Cloudy - Sun is setting")
    else:
        if irradiance_today >= 5.5:
            st.caption("☀️ Sunny Day - Plenty sun")
        elif irradiance_today >= 3.5:
            st.caption("⛅ Fair Day - Some sun")
        else:
            st.caption("🌧️ Cloudy Day - Less sun")
with col2:
    st.metric("🌡️ Temp (Today Avg)", f"{last['temperature (C)']:.1f} °C")
    if last['temperature (C)'] >= 35:
        st.caption("🥵 Very Hot")
    elif last['temperature (C)'] >= 28:
        st.caption("☀️ Hot")
    elif last['temperature (C)'] >= 22:
        st.caption("😊 Fine / Cool")
    else:
        st.caption("❄️ Cold")
with col3:
    st.metric("💧 Humidity (Today Avg)", f"{last['humidity (%)']:.1f} %")
    if last['humidity (%)'] >= 70:
        st.caption("💧 Very Damp")
    elif last['humidity (%)'] >= 40:
        st.caption("😊 Normal")
    else:
        st.caption("🏜️ Dry Air")
with col4:
    st.metric("⚡ PV Power Now", f"{pv_output:.2f} kW")
    # FIX: Relative caption, not fixed 2.5 kW
    if is_evening_forecast or is_sunset_soon:
        st.caption("🌙 Sun is setting - Power dropping naturally")
    elif pv_now_ratio >= 0.75:
        st.caption(f"⭐ Excellence - {pv_now_ratio*100:.0f}% of your panel max")
    elif pv_now_ratio >= 0.4:
        st.caption(f"👍 Good - {pv_now_ratio*100:.0f}% of your panel max")
    elif pv_output > 0:
        st.caption(f"⚠️ Low - {pv_now_ratio*100:.0f}% of your panel max")
    else:
        st.caption("🌑 No power - Night")
st.caption(f"Model predicted irradiance: {pred_irradiance:.2f} kW-hr/m²/day | Your panel: {panel_area:.1f} m² at {panel_eff_pct:.1f}% → Predicted Power: {pred_pv:.2f} kW (includes 15% system loss) | Panel max: {MAX_POSSIBLE_KW:.2f} kW")

# ==========================================================
# DISPLAY 2: OPEN-METEO SECONDARY - COLLAPSED
# ==========================================================
if live is not None:
    with st.expander("🌤️ Live Right Now in Abuja - Open-Meteo (Secondary Check - Click to open)", expanded=False):
        st.caption("This is just a live sky check. Your main prediction above is from NASA + ML.")
        c1, c2, c3, c4 = st.columns(4)
        live_radiation = live['radiation_live'] if live['radiation_live'] is not None else 0
        with c1:
            st.metric("☀️ Live Radiation", f"{live_radiation:.0f} W/m²")
            if is_evening or is_sunset_soon:
                st.caption("🌙 Sun is setting - No more charging today")
            elif live_radiation >= 600:
                st.caption("🔥 Very Hot Sun - Charging very fast")
            elif live_radiation >= 300:
                st.caption("☀️ Hot Sun - Charging well")
            elif live_radiation >= 100:
                st.caption("🌤️ Small Sun - Charging slowly")
            else:
                st.caption("🌑 No Sun - Not charging")
        live_temp = live['temp_live'] if live['temp_live'] is not None else 0
        with c2:
            st.metric("🌡️ Live Temp", f"{live_temp:.1f} °C")
            if live_temp >= 35:
                st.caption("🥵 Very Hot")
            elif live_temp >= 28:
                st.caption("☀️ Hot")
            elif live_temp >= 22:
                st.caption("😊 Fine / Cool")
            else:
                st.caption("❄️ Cold")
        live_cloud = live['cloud_live'] if live['cloud_live'] is not None else 0
        with c3:
            st.metric("☁️ Cloud Cover", f"{live_cloud:.0f} %")
            if is_evening or is_sunset_soon:
                st.caption("🌙 Night time - Cloud does not matter now")
            elif live_cloud <= 10:
                st.caption("☀️ Clear Sky - No cloud")
            elif live_cloud <= 50:
                st.caption("⛅ Small Cloud")
            else:
                st.caption("☁️ Plenty Cloud - Sun is blocked")
        live_wind = live['wind_live'] if live['wind_live'] is not None else 0
        with c4:
            st.metric("💨 Wind", f"{live_wind:.1f} km/h")
            if live_wind >= 30:
                st.caption("💨 Strong Wind")
            elif live_wind >= 10:
                st.caption("🍃 Small Wind")
            else:
                st.caption("😊 Calm - No wind")
        if is_evening or is_sunset_soon:
            st.info("🌙 Evening / Night time - Sun is setting / already down. No more charging today. Use your battery / grid for tonight. Tomorrow sun will come again.")
        elif live['radiation_live'] is not None and live['radiation_live'] < 200 and pred_pv > 2.5:
            st.warning("⚠️ Live sky is cloudy right now, but daily forecast is high. Expect lower power for the next 1-2 hours, then it should recover.")
        st.caption(f"Live update: {live['time']} | Source: Open-Meteo (free, no key) | Location: Abuja 9.08, 7.49 | PV formula: (Radiation/1000) x Area x Efficiency x Temp Factor x 0.85 loss")
else:
    st.info("ℹ️ Live Open-Meteo data unavailable right now. Showing NASA forecast only. System still predicts from NASA + ML model (fallback).")

st.subheader("📈 24-Hour Solar Forecast - Abuja (From Open-Meteo Hourly)")
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(hours, hourly_forecast, marker='o', color='#FFA500', linewidth=2, label='Predicted PV Power (Open-Meteo)')
ax.fill_between(hours, hourly_forecast, alpha=0.3, color='#FFA500')
ax.set_xlabel("Hour of Day (Lagos Time)")
ax.set_ylabel("PV Power (kW)")
ax.set_title("Hourly Solar Power Forecast - Abuja")
ax.set_xticks(range(0, 24))
ax.set_xticklabels([f"{h}:00" for h in range(24)], rotation=45)
ax.grid(alpha=0.3)
ax.legend()
st.pyplot(fig)

st.subheader("📉 Last 30 Days Irradiance Trend - Abuja")
fig2, ax2 = plt.subplots(figsize=(12, 3))
ax2.plot(df['date'].tail(30), df['irradiance (kW-hr/m^2/day)'].tail(30), color='#1E90FF', marker='o')
ax2.set_ylabel("Irradiance")
ax2.set_title("Last 30 Days Sunlight - Abuja")
ax2.grid(alpha=0.3)
plt.xticks(rotation=45)
st.pyplot(fig2)

# --- TABLE - FIXED RELATIVE ---
st.subheader("📋 Hourly Breakdown")
# FIX: Status is now % of YOUR panel max, not fixed 2.5 kW
def _status(v):
    if v == 0:
        return 'Night'
    r = v / MAX_POSSIBLE_KW if MAX_POSSIBLE_KW > 0 else 0
    if r < 0.4:
        return 'Low'
    if r < 0.75:
        return 'Moderate'
    return 'High'
hourly_df = pd.DataFrame({
    'Hour': [f"{h}:00" for h in hours],
    'Predicted PV Power (kW)': hourly_forecast,
    'Status': [_status(v) for v in hourly_forecast]
})
st.dataframe(hourly_df, use_container_width=True)
st.caption(f"Status is relative to YOUR panel: High = >75% of {MAX_POSSIBLE_KW:.2f} kW max, Moderate = 40-75%, Low = <40%. So 1.21 kW at 1pm on a 10 m² panel = High.")

# --- RECOMMENDATION - FIXED ---
st.subheader("💡 Recommendation")
if is_evening_forecast or is_sunset_soon:
    st.info("🌙 It is evening now in Abuja. Today's sun is finished / setting. This is NOT cloudy weather - it's just sunset. Save your battery for tonight, use grid / generator if needed. Tomorrow's sun will charge again.")
elif user_type == "Grid Operator":
    # Grid keeps ABSOLUTE kW - grid cares about real kW
    if avg_daytime > 1.4:
        st.success("✅ High solar in Abuja. You can reduce reliance on grid / diesel today.")
    elif avg_daytime > 0.7:
        st.warning("⚠️ Moderate solar in Abuja. Keep backup ready, use solar + grid mix.")
    else:
        st.error("🔴 Low solar in Abuja. Expect cloudy / rainy. Switch to grid / battery backup.")
elif user_type == "Mini-Grid Operator":
    # Relative for Mini-Grid / Homeowner
    if avg_daytime_ratio > 0.75:
        st.success("✅ High solar in Abuja. Charge batteries fully, you can serve more households today.")
    elif avg_daytime_ratio > 0.4:
        st.warning("⚠️ Moderate solar in Abuja. Manage load, prioritize essential loads in evening.")
    else:
        st.error("🔴 Low solar in Abuja. Conserve battery, use diesel backup if available.")
else:
    if avg_daytime_ratio > 0.75:
        st.success("✅ Great day in Abuja! Run washing machine, pump water, charge devices with solar.")
    elif avg_daytime_ratio > 0.4:
        st.warning("⚠️ Okay day in Abuja. Use solar in afternoon, save battery for night.")
    else:
        st.error("🔴 Cloudy day in Abuja. Don't rely on solar alone, keep PHCN / generator ready.")

# --- BATTERY ADVICE - FIXED RELATIVE ---
st.subheader("🔋 Battery Advice - What To Do Now")
now_hour = lagos_hour()
remaining_energy = float(hourly_forecast[now_hour:].sum())
battery_now_kwh = battery_size * (battery_now_pct / 100.0)
battery_needed_kwh = battery_size - battery_now_kwh
solar_after_load = max(0, remaining_energy - daily_load)
if is_evening_forecast or is_sunset_soon:
    hours_to_full = 99
else:
    hours_to_full = (battery_needed_kwh / max(0.1, pv_now)) if pv_now > 0 else 99
b1, b2, b3 = st.columns(3)
b1.metric("🔋 Battery Now", f"{battery_now_kwh:.1f} / {battery_size:.1f} kWh")
b1.caption(f"{battery_now_pct}% full")
b2.metric("☀️ Solar Left", f"{remaining_energy:.1f} kWh")
b2.caption("Total sun left today, before your load")
b3.metric("⏱️ Time to Full", f"{hours_to_full:.1f} hrs" if hours_to_full < 20 else "Not today")
if is_evening_forecast or is_sunset_soon:
    st.error(f"🔴 SAVE BATTERY FOR TONIGHT - Sun has set / setting. No more charging today. You have {battery_now_kwh:.1f} kWh in battery. Use only lights / fan / phone. Use grid / generator if you must.")
elif pv_now_ratio > 0.75:
    st.success(f"✅ CHARGE NOW - Best window 11am to 3pm. You have ~{solar_after_load:.1f} kWh left after your load. Battery can be full in ~{hours_to_full:.1f} hrs. Run freezer / washing machine / pump now.")
elif pv_now_ratio > 0.4:
    st.warning(f"⚠️ CHARGE SLOWLY - Moderate sun. You have ~{solar_after_load:.1f} kWh left. Charge battery slowly, run only essential loads. Save battery for evening.")
else:
    st.error(f"🔴 SAVE BATTERY - Low sun. Only ~{solar_after_load:.1f} kWh left. Don't charge heavy loads. Keep battery for lights / fan / phone at night. Use grid / generator if you must.")
if solar_after_load >= battery_needed_kwh:
    st.info(f"💡 Good news: Today's remaining sun ({solar_after_load:.1f} kWh) is enough to fill your battery ({battery_needed_kwh:.1f} kWh needed).")
else:
    st.info(f"💡 Heads up: Today's remaining sun ({solar_after_load:.1f} kWh) is NOT enough to fill your battery ({battery_needed_kwh:.1f} kWh needed). Prioritize essentials.")

st.subheader("🩺 Battery Health - How Strong Is Your Battery?")
health_loss = (battery_age_months * 0.25) + (battery_cycles * 0.02)
health_pct = max(50.0, 100.0 - health_loss)
real_capacity = battery_size * (health_pct / 100.0)
lost_capacity = battery_size - real_capacity
h1, h2, h3 = st.columns(3)
h1.metric("🩺 Health", f"{health_pct:.0f}%")
h2.metric("🔋 Real Capacity", f"{real_capacity:.2f} kWh")
h2.caption(f"Was {battery_size:.1f} kWh when new")
h3.metric("📉 Lost", f"{lost_capacity:.2f} kWh")
st.progress(int(health_pct))
if health_pct >= 85:
    st.success(f"✅ GOOD HEALTH ({health_pct:.0f}%) - Your battery is still strong. It holds {real_capacity:.2f} kWh. Keep using normally. Avoid draining to 0% to keep it healthy.")
elif health_pct >= 70:
    st.warning(f"⚠️ FAIR HEALTH ({health_pct:.0f}%) - Your battery has lost {lost_capacity:.2f} kWh. Tip: Charge to 80% only, don't drain below 20%. It will still work, but won't last all night like before.")
else:
    st.error(f"🔴 WEAK BATTERY ({health_pct:.0f}%) - Your battery now holds only {real_capacity:.2f} kWh out of {battery_size:.1f} kWh. Consider replacing soon. Don't rely on it alone for the full night - keep grid / generator backup.")
st.caption(f"Based on: {battery_age_months} months old, charging {charge_how_often.lower()}. Estimate only, not a lab test.")

csv = hourly_df.to_csv(index=False)
st.download_button("⬇️ Download Forecast for Abuja (CSV)", csv, "solar_forecast_abuja.csv", "text/csv")
st.caption("Data: NASA POWER API (Live) + Open-Meteo Live Weather | Models: Linear Regression vs XGBoost vs Random Forest | Location: Abuja, FCT (9.08, 7.49) | Seed: 42 for reproducibility | PV includes 15% system loss | Status is % of your panel max")