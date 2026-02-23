# stockprice.py

import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import streamlit as st

# -------------------
# Streamlit App Start
# -------------------
st.title("Predict the Price of Your Favorite Stock 📈")

# User input
stock_symbol = st.text_input("Enter Stock Symbol", "NVDA")
start_date = st.date_input("Start Date", pd.to_datetime("2015-01-01"))
end_date = st.date_input("End Date", pd.to_datetime("2026-01-01"))

if st.button("Predict"):
    st.write(f"Fetching data for {stock_symbol}...")

    # Fetch data
    data = yf.download(stock_symbol, start=start_date, end=end_date)
    st.write("Data fetched successfully! Here's a preview:")
    st.dataframe(data.tail())

    # Features and Target
    data['MA5'] = data['Close'].rolling(5).mean()
    data['MA10'] = data['Close'].rolling(10).mean()
    data = data.dropna()

    X = data[['Open', 'High', 'Low', 'Volume', 'MA5', 'MA10']]
    y = data['Close']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    # Model training
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Prediction
    predictions = model.predict(X_test)

    # Evaluation
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    st.write(f"✅ Model trained successfully!")
    st.write(f"MAE: {mae:.2f}")
    st.write(f"RMSE: {rmse:.2f}")

    # Plot actual vs predicted
    st.write("📊 Actual vs Predicted Prices:")
    plt.figure(figsize=(12,6))
    plt.plot(y_test.values, label="Actual Price")
    plt.plot(predictions, label="Predicted Price")
    plt.legend()
    st.pyplot(plt)

    # Predict next day
    last_row = X.tail(1)
    next_price = model.predict(last_row)[0]
    st.success(f"Predicted next day closing price: ${next_price:.2f}")
