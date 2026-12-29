# Solar Power Generation Forecasting using LSTM + Attention
# Run: streamlit run app.py
#
# Upload a solar-generation CSV containing a timestamp column and a numeric
# generation column (for example AC_POWER, DC_POWER, or power_generation).
# If no file is uploaded, the app creates a clearly labelled synthetic demo dataset.

import os
import tempfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras import layers, models

st.set_page_config(
    page_title="Solar Power Generation Forecasting",
    page_icon="☀️",
    layout="wide"
)

st.title("☀️ Solar Power Generation Forecasting")
st.caption("Deep Learning | LSTM + Attention Model")
st.write(
    "Forecast solar power generation from historical weather and generation "
    "measurements. Upload your own CSV or use the built-in demo data."
)

# ------------------------------------------------------------
# 1. DATA LOADING
# ------------------------------------------------------------

def make_demo_data(rows=24 * 90):
    """Create illustrative hourly solar data for a working demo."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", periods=rows, freq="h")
    hour = dates.hour.to_numpy()
    day = dates.dayofyear.to_numpy()

    daylight = np.maximum(0, np.sin(np.pi * (hour - 6) / 12))
    seasonal = 0.78 + 0.22 * np.sin(2 * np.pi * (day - 80) / 365)
    cloud = np.clip(rng.normal(0.88, 0.13, rows), 0.35, 1.08)
    temperature = 24 + 7 * np.sin(2 * np.pi * (hour - 8) / 24) + rng.normal(0, 2, rows)
    humidity = np.clip(60 - 18 * daylight + rng.normal(0, 7, rows), 20, 95)
    irradiance = np.maximum(0, 850 * daylight * seasonal * cloud)
    power = np.maximum(0, irradiance * 0.82 + rng.normal(0, 12, rows))
    power[daylight == 0] = 0

    return pd.DataFrame({
        "timestamp": dates,
        "irradiance_w_m2": irradiance,
        "temperature_c": temperature,
        "humidity_pct": humidity,
        "hour": hour,
        "day_of_year": day,
        "solar_power_w": power
    })


def find_timestamp_column(data):
    preferred = ["timestamp", "date_time", "datetime", "date", "time"]
    lower_map = {str(c).lower(): c for c in data.columns}
    for name in preferred:
        if name in lower_map:
            return lower_map[name]
    for col in data.columns:
        parsed = pd.to_datetime(data[col], errors="coerce")
        if parsed.notna().mean() > 0.8:
            return col
    return None


uploaded_file = st.file_uploader("Upload solar generation CSV", type=["csv"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.success("Your CSV was uploaded successfully.")
    except Exception as exc:
        st.error(f"Could not read CSV: {exc}")
        st.stop()
else:
    df = make_demo_data()
    st.info("Using synthetic demo data. Upload a real solar dataset for meaningful project results.")

if df.empty:
    st.error("The dataset is empty.")
    st.stop()

timestamp_col = find_timestamp_column(df)
if timestamp_col:
    df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")
    df = df.dropna(subset=[timestamp_col]).sort_values(timestamp_col).reset_index(drop=True)

# Convert columns that look numeric; keep timestamp separately.
for col in df.columns:
    if col != timestamp_col:
        df[col] = pd.to_numeric(df[col], errors="coerce")

numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if not numeric_cols:
    st.error("No numeric columns were found in the CSV.")
    st.stop()

suggested_targets = [
    c for c in numeric_cols
    if any(term in c.lower() for term in ["ac_power", "solar_power", "power_generation", "generation", "dc_power", "power"])
]
default_target = suggested_targets[0] if suggested_targets else numeric_cols[0]

st.header("1. Dataset Configuration")
target_col = st.selectbox(
    "Select the solar generation target column",
    numeric_cols,
    index=numeric_cols.index(default_target)
)

available_features = [c for c in numeric_cols if c != target_col]
if not available_features:
    st.error("At least one numeric feature column in addition to the target is required.")
    st.stop()

default_features = available_features[:min(6, len(available_features))]
feature_cols = st.multiselect(
    "Select input features",
    available_features,
    default=default_features
)
if not feature_cols:
    st.warning("Select at least one input feature.")
    st.stop()

lookback = st.slider("Past time steps used for each forecast", 6, 72, 24, 6)
forecast_steps = st.selectbox("Forecast horizon", [1], index=0)
st.caption("This version predicts the next available time step using the previous time window.")

required = feature_cols + [target_col]
df = df.dropna(subset=required).reset_index(drop=True)

if len(df) <= lookback + 20:
    st.error(f"Not enough valid rows. Need more than {lookback + 20} rows; found {len(df)}.")
    st.stop()

# ------------------------------------------------------------
# 2. DATASET OVERVIEW AND EDA
# ------------------------------------------------------------

st.header("2. Dataset Overview")
m1, m2, m3 = st.columns(3)
m1.metric("Valid records", f"{len(df):,}")
m2.metric("Input features", len(feature_cols))
m3.metric("Forecast target", target_col)

with st.expander("Preview dataset"):
    st.dataframe(df.head(20), use_container_width=True)

tab1, tab2, tab3 = st.tabs(["Generation Trend", "Distribution", "Correlation"])
with tab1:
    fig, ax = plt.subplots(figsize=(12, 4))
    x = df[timestamp_col] if timestamp_col else np.arange(len(df))
    ax.plot(x, df[target_col], linewidth=1)
    ax.set_title("Solar Power Generation Over Time")
    ax.set_xlabel("Time" if timestamp_col else "Record")
    ax.set_ylabel(target_col)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab2:
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(df[target_col], bins=35)
    ax.set_title("Solar Generation Distribution")
    ax.set_xlabel(target_col)
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tab3:
    corr = df[feature_cols + [target_col]].corr(numeric_only=True)
    st.dataframe(corr, use_container_width=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    corr[target_col].drop(target_col).sort_values().plot(kind="bar", ax=ax)
    ax.set_title("Feature Correlation with Solar Generation")
    ax.set_ylabel("Correlation")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ------------------------------------------------------------
# 3. PREPROCESSING AND SEQUENCE CREATION
# ------------------------------------------------------------

st.header("3. Data Preprocessing")
values_x = df[feature_cols].to_numpy(dtype=np.float32)
values_y = df[[target_col]].to_numpy(dtype=np.float32)

split_index = int(len(df) * 0.80)
x_scaler = MinMaxScaler()
y_scaler = MinMaxScaler()
x_scaler.fit(values_x[:split_index])
y_scaler.fit(values_y[:split_index])

x_scaled = x_scaler.transform(values_x).astype(np.float32)
y_scaled = y_scaler.transform(values_y).astype(np.float32)

X, y, target_indices = [], [], []
for i in range(lookback, len(df)):
    X.append(x_scaled[i - lookback:i])
    y.append(y_scaled[i, 0])
    target_indices.append(i)

X = np.asarray(X, dtype=np.float32)
y = np.asarray(y, dtype=np.float32)
target_indices = np.asarray(target_indices)

train_mask = target_indices < split_index
test_mask = target_indices >= split_index
X_train, y_train = X[train_mask], y[train_mask]
X_test, y_test = X[test_mask], y[test_mask]

if len(X_train) < 10 or len(X_test) < 5:
    st.error("Not enough training or testing sequences. Upload a larger dataset or reduce the lookback window.")
    st.stop()

a, b, c = st.columns(3)
a.metric("Training sequences", len(X_train))
b.metric("Testing sequences", len(X_test))
c.metric("Lookback window", lookback)

with st.expander("View first input sequence"):
    st.dataframe(pd.DataFrame(X_train[0], columns=feature_cols), use_container_width=True)

# ------------------------------------------------------------
# 4. LSTM + ATTENTION MODEL
# ------------------------------------------------------------

st.header("4. LSTM + Attention Architecture")

def build_model(window, feature_count):
    inputs = layers.Input(shape=(window, feature_count))
    x = layers.LSTM(64, return_sequences=True)(inputs)
    x = layers.Dropout(0.2)(x)
    attention_output = layers.Attention()([x, x])
    x = layers.GlobalAveragePooling1D()(attention_output)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1)(x)
    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model

model = build_model(lookback, len(feature_cols))
summary_lines = []
model.summary(print_fn=lambda line: summary_lines.append(line))
with st.expander("View model summary"):
    st.code("\n".join(summary_lines))

# ------------------------------------------------------------
# 5. TRAINING
# ------------------------------------------------------------

st.header("5. Train Forecasting Model")
epochs = st.sidebar.slider("Training epochs", 5, 80, 25, 5)
batch_size = st.sidebar.selectbox("Batch size", [16, 32, 64], index=1)

if st.button("🚀 Train LSTM + Attention Model", type="primary"):
    tf.keras.backend.clear_session()
    np.random.seed(42)
    tf.random.set_seed(42)
    model = build_model(lookback, len(feature_cols))

    progress = st.progress(0)
    status = st.empty()

    class ProgressCallback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            progress.progress(min((epoch + 1) / epochs, 1.0))
            status.write(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Loss: {logs.get('loss', 0):.5f} | "
                f"Validation loss: {logs.get('val_loss', 0):.5f}"
            )

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )

    with st.spinner("Training the LSTM + Attention model..."):
        history = model.fit(
            X_train, y_train,
            validation_split=0.15,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop, ProgressCallback()],
            shuffle=False,
            verbose=0
        )

        pred_scaled = model.predict(X_test, verbose=0)
        actual = y_scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()
        predicted = y_scaler.inverse_transform(pred_scaled).ravel()

        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))
        r2 = r2_score(actual, predicted) if len(actual) > 1 else float("nan")

        next_input = x_scaled[-lookback:].reshape(1, lookback, len(feature_cols))
        next_scaled = model.predict(next_input, verbose=0)
        next_prediction = float(y_scaler.inverse_transform(next_scaled)[0, 0])

    st.session_state["solar_trained"] = True
    st.session_state["solar_history"] = history.history
    st.session_state["solar_actual"] = actual
    st.session_state["solar_predicted"] = predicted
    st.session_state["solar_mae"] = mae
    st.session_state["solar_rmse"] = rmse
    st.session_state["solar_r2"] = r2
    st.session_state["solar_next"] = next_prediction
    st.session_state["solar_model"] = model
    st.success("Training completed successfully!")

# ------------------------------------------------------------
# 6. RESULTS
# ------------------------------------------------------------

if st.session_state.get("solar_trained", False):
    st.header("6. Model Performance")
    actual = st.session_state["solar_actual"]
    predicted = st.session_state["solar_predicted"]

    p1, p2, p3 = st.columns(3)
    p1.metric("MAE", f"{st.session_state['solar_mae']:.3f}")
    p2.metric("RMSE", f"{st.session_state['solar_rmse']:.3f}")
    p3.metric("R² Score", f"{st.session_state['solar_r2']:.4f}")

    st.subheader("Training and Validation Loss")
    hist = st.session_state["solar_history"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(hist["loss"], label="Training loss")
    ax.plot(hist["val_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Actual vs Predicted Solar Generation")
    count = min(250, len(actual))
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(actual[:count], label="Actual")
    ax.plot(predicted[:count], label="Predicted")
    ax.set_xlabel("Test record")
    ax.set_ylabel(target_col)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.header("7. Next Time-Step Forecast")
    st.metric("Predicted next-step generation", f"{st.session_state['solar_next']:.3f}")
    st.caption(
        "This forecast uses the most recent input-feature rows. It assumes the "
        "selected feature values are available for the next prediction window."
    )

    results = pd.DataFrame({
        "Actual Generation": actual,
        "Predicted Generation": predicted
    })
    st.subheader("Prediction Results")
    st.dataframe(results.head(100), use_container_width=True)
    st.download_button(
        "Download Prediction Results CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="solar_power_prediction_results.csv",
        mime="text/csv"
    )

    with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as temp_file:
        model_path = temp_file.name
    try:
        st.session_state["solar_model"].save(model_path)
        with open(model_path, "rb") as f:
            model_bytes = f.read()
        st.download_button(
            "Download Trained LSTM + Attention Model",
            data=model_bytes,
            file_name="solar_lstm_attention_model.keras",
            mime="application/octet-stream"
        )
    finally:
        if os.path.exists(model_path):
            os.remove(model_path)

st.divider()
st.caption("Solar Power Generation Forecasting | LSTM + Attention | Deep Learning Project")
