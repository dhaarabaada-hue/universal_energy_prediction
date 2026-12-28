import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(
    page_title="Energy Monitoring Dashboard",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Universal Energy Monitoring Dashboard")
st.caption("Dataset analysis and LSTM-only energy prediction")

# ---------------- DATA UPLOAD ----------------

st.sidebar.header("Upload Dataset")

files = st.sidebar.file_uploader(
    "Upload one or multiple CSV files",
    type=["csv"],
    accept_multiple_files=True
)

if not files:
    st.info("Upload your October, November or another CSV dataset to begin.")
    st.stop()

frames = []

for file in files:
    try:
        temp = pd.read_csv(file)
        temp["Source_File"] = file.name
        frames.append(temp)
    except Exception as e:
        st.error(f"Could not read {file.name}: {e}")

if not frames:
    st.stop()

df = pd.concat(frames, ignore_index=True)

# ---------------- DATE AND TIME ----------------

st.sidebar.header("Date and Time Settings")

date_options = ["None"] + list(df.columns)

date_default = (
    date_options.index("Date")
    if "Date" in date_options else 0
)

date_col = st.sidebar.selectbox(
    "Date column",
    date_options,
    index=date_default
)

time_options = ["None"] + list(df.columns)

time_default = (
    time_options.index("Time")
    if "Time" in time_options else 0
)

time_col = st.sidebar.selectbox(
    "Time column",
    time_options,
    index=time_default
)

if date_col != "None":

    if time_col != "None":
        combined = (
            df[date_col].astype(str).str.strip()
            + " "
            + df[time_col].astype(str).str.strip()
        )

        df["Detected_Timestamp"] = pd.to_datetime(
            combined,
            dayfirst=True,
            errors="coerce"
        )

    else:
        df["Detected_Timestamp"] = pd.to_datetime(
            df[date_col],
            dayfirst=True,
            errors="coerce"
        )

elif "Timestamp" in df.columns:

    if pd.api.types.is_numeric_dtype(df["Timestamp"]):
        df["Detected_Timestamp"] = pd.to_datetime(
            df["Timestamp"],
            unit="s",
            errors="coerce"
        )
    else:
        df["Detected_Timestamp"] = pd.to_datetime(
            df["Timestamp"],
            errors="coerce"
        )

else:
    df["Detected_Timestamp"] = pd.NaT


# ---------------- NUMERICAL COLUMNS ----------------

for col in df.columns:

    if col != "Detected_Timestamp":

        converted = pd.to_numeric(
            df[col],
            errors="coerce"
        )

        if converted.notna().sum() > 0:
            df[col] = converted

numeric_cols = [
    c for c in df.select_dtypes(include=np.number).columns
    if c != "Timestamp"
]

if not numeric_cols:
    st.error("No usable numerical columns were detected.")
    st.stop()

preferred = (
    "Total_Energy_kWh"
    if "Total_Energy_kWh" in numeric_cols
    else numeric_cols[0]
)

target = st.sidebar.selectbox(
    "Numerical target column for LSTM",
    numeric_cols,
    index=numeric_cols.index(preferred)
)


# ---------------- DATA OVERVIEW ----------------

st.header("Dataset Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Rows", f"{len(df):,}")
c2.metric("Total Columns", len(df.columns))
c3.metric("Missing Values", int(df.isna().sum().sum()))
c4.metric("Uploaded Files", len(files))

st.subheader("Uploaded Dataset")

st.dataframe(
    df.head(100),
    use_container_width=True
)

st.subheader("Numerical Data Summary")

st.dataframe(
    df[numeric_cols].describe(),
    use_container_width=True
)


# ---------------- TIME SERIES ----------------

st.header("Energy Monitoring Analysis")

if df["Detected_Timestamp"].notna().any():

    df = df.sort_values("Detected_Timestamp")

    fig = px.line(
        df,
        x="Detected_Timestamp",
        y=target,
        title=f"{target} over Time"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

else:
    st.warning(
        "No valid date/time values detected. "
        "Check your date and time selections."
    )


# ---------------- NUMERICAL CHART ----------------

selected_columns = st.multiselect(
    "Select numerical columns to compare",
    numeric_cols,
    default=[target]
)

if selected_columns:

    fig = px.line(
        df,
        y=selected_columns,
        title="Numerical Column Comparison"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# ---------------- LSTM PREDICTION ----------------

st.header("LSTM Energy Prediction")

st.write(
    "Only the LSTM model is used for prediction."
)

lookback = st.slider(
    "Previous time steps used by LSTM",
    min_value=3,
    max_value=48,
    value=12
)

epochs = st.slider(
    "Training epochs",
    min_value=5,
    max_value=100,
    value=20
)

forecast_steps = st.number_input(
    "Future time steps to predict",
    min_value=1,
    max_value=168,
    value=24
)

if st.button("Train LSTM and Predict"):

    try:

        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout

        values = pd.to_numeric(
            df[target],
            errors="coerce"
        ).dropna().values.reshape(-1, 1)

        if len(values) <= lookback + 10:

            st.error(
                "Not enough numerical rows for LSTM training."
            )
            st.stop()

        split = int(len(values) * 0.8)

        if split <= lookback:

            st.error(
                "Not enough training rows. Reduce the lookback value."
            )
            st.stop()

        scaler = MinMaxScaler()

        train_scaled = scaler.fit_transform(
            values[:split]
        )

        all_scaled = scaler.transform(values)

        X_train, y_train = [], []

        for i in range(lookback, len(train_scaled)):

            X_train.append(
                train_scaled[i-lookback:i, 0]
            )

            y_train.append(
                train_scaled[i, 0]
            )

        X_test, y_test = [], []

        for i in range(split, len(all_scaled)):

            X_test.append(
                all_scaled[i-lookback:i, 0]
            )

            y_test.append(
                all_scaled[i, 0]
            )

        X_train = np.array(X_train).reshape(
            -1, lookback, 1
        )

        X_test = np.array(X_test).reshape(
            -1, lookback, 1
        )

        y_train = np.array(y_train)
        y_test = np.array(y_test)

        # LSTM MODEL

        model = Sequential([
            LSTM(
                64,
                return_sequences=True,
                input_shape=(lookback, 1)
            ),

            Dropout(0.2),

            LSTM(32),

            Dense(1)
        ])

        model.compile(
            optimizer="adam",
            loss="mean_squared_error"
        )

        with st.spinner("Training LSTM model..."):

            model.fit(
                X_train,
                y_train,
                epochs=epochs,
                batch_size=32,
                verbose=0
            )

        # PREDICTION

        predictions = model.predict(
            X_test,
            verbose=0
        )

        actual = scaler.inverse_transform(
            y_test.reshape(-1, 1)
        ).flatten()

        predicted = scaler.inverse_transform(
            predictions
        ).flatten()

        # PERFORMANCE METRICS

        mae = mean_absolute_error(
            actual,
            predicted
        )

        rmse = np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        )

        nonzero = actual != 0

        mape = (
            np.mean(
                np.abs(
                    (actual[nonzero] - predicted[nonzero])
                    / actual[nonzero]
                )
            ) * 100
            if nonzero.any()
            else np.nan
        )

        st.success("LSTM training completed!")

        a, b, c = st.columns(3)

        a.metric("MAE", f"{mae:.4f}")
        b.metric("RMSE", f"{rmse:.4f}")

        c.metric(
            "MAPE",
            f"{mape:.2f}%" if np.isfinite(mape) else "N/A"
        )

        # ---------------- ACTUAL VS PREDICTED ----------------

        result = pd.DataFrame({
            "Actual": actual,
            "LSTM_Predicted": predicted
        })

        st.subheader("Actual vs Predicted")

        fig = px.line(
            result,
            x=result.index,
            y=["Actual", "LSTM_Predicted"],
            title="Actual vs Predicted Energy Consumption",

            color_discrete_map={
               "Actual": "#FFA500",          # Orange
                "LSTM_Predicted": "#9370DB"   # Purple
             },

            labels={
                "x": "Time Steps",
                "value": "Energy Consumption (kWh)",
                "variable": "Legend"
            }
        )

        fig.update_traces(
            line=dict(width=3)
        )

        fig.update_layout(
            template="plotly_dark",
            height=500,
            xaxis_title="Time Steps",
            yaxis_title="Energy Consumption (kWh)",
            legend_title="Comparison",
            hovermode="x unified"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ---------------- FUTURE PREDICTION ----------------

        sequence = all_scaled[-lookback:].flatten().tolist()

        future = []

        for _ in range(int(forecast_steps)):

            x = np.array(
                sequence[-lookback:]
            ).reshape(
                1, lookback, 1
            )

            next_value = float(
                model.predict(
                    x,
                    verbose=0
                )[0, 0]
            )

            future.append(next_value)

            sequence.append(next_value)

        future_values = scaler.inverse_transform(
            np.array(future).reshape(-1, 1)
        ).flatten()

        future_df = pd.DataFrame({
            "Forecast_Step": range(
                1,
                int(forecast_steps) + 1
            ),

            "LSTM_Predicted": future_values
        })

        st.subheader("Future Energy Prediction")

        st.dataframe(
            future_df,
            use_container_width=True
        )

        st.download_button(
            "Download LSTM Predictions",
            future_df.to_csv(index=False),
            file_name="LSTM_Energy_Predictions.csv",
            mime="text/csv"
        )

    except ImportError:

        st.error(
            "TensorFlow is missing. Run: "
            "python -m pip install tensorflow"
        )

    except Exception as e:

        st.error(f"LSTM error: {e}")


# ---------------- DOWNLOAD DATASET ----------------

st.header("Download Dataset")

st.download_button(
    "Download Combined Dataset",
    df.to_csv(index=False),
    file_name="Combined_Energy_Dataset.csv",
    mime="text/csv"
)

