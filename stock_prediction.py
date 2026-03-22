# Stock Price Prediction with Streamlit (Simple Working Version)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("📈 Stock Price Prediction")

# -------------------------------
# Load Data
# -------------------------------
try:
    df = pd.read_csv("prices.csv")
    comp_info = pd.read_csv("securities.csv")
except:
    st.error("❌ CSV files not found. Keep them in same folder.")
    st.stop()

# -------------------------------
# Select Company
# -------------------------------
ticker = st.selectbox("Select Ticker", df["symbol"].unique())

# -------------------------------
# Prepare Data
# -------------------------------
stocks = df[df["symbol"] == ticker]["close"].values.reshape(-1, 1)

if len(stocks) < 20:
    st.error("Not enough data")
    st.stop()

scaler = MinMaxScaler()
stocks_scaled = scaler.fit_transform(stocks)

train_size = int(len(stocks_scaled) * 0.8)
train = stocks_scaled[:train_size]
test = stocks_scaled[train_size:]

# -------------------------------
# Create Dataset
# -------------------------------
def create_dataset(data, n_features=10):
    X, y = [], []
    for i in range(len(data) - n_features):
        X.append(data[i:i+n_features, 0])
        y.append(data[i+n_features, 0])
    return np.array(X), np.array(y)

n_features = 10

trainX, trainY = create_dataset(train, n_features)
testX, testY = create_dataset(test, n_features)

# Reshape for LSTM
trainX = trainX.reshape(trainX.shape[0], n_features, 1)
testX = testX.reshape(testX.shape[0], n_features, 1)

# -------------------------------
# Train Model
# -------------------------------
if st.button("Train Model"):

    model = Sequential()
    model.add(GRU(64, return_sequences=True, input_shape=(n_features, 1)))
    model.add(Dropout(0.2))
    model.add(LSTM(64))
    model.add(Dense(1))

    model.compile(loss="mean_squared_error", optimizer="adam")

    st.write("⏳ Training...")
    model.fit(trainX, trainY, epochs=10, batch_size=32, verbose=0)

    st.success("✅ Training Done!")

    # -------------------------------
    # Predictions
    # -------------------------------
    preds = model.predict(testX)
    preds = scaler.inverse_transform(preds)
    actual = scaler.inverse_transform(testY.reshape(-1, 1))

    # -------------------------------
    # Evaluation
    # -------------------------------
    r2 = r2_score(actual, preds)
    st.write(f"R² Score: {r2:.4f}")

    # -------------------------------
    # Plot
    # -------------------------------
    fig, ax = plt.subplots()
    ax.plot(actual, label="Actual")
    ax.plot(preds, label="Predicted")
    ax.legend()
    ax.set_title("Actual vs Predicted")

    st.pyplot(fig)