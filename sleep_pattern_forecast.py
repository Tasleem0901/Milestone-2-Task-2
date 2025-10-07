
# ===============================
# 1. Import Libraries
# ===============================
import pandas as pd
import numpy as np
from prophet import Prophet
import matplotlib.pyplot as plt

# ===============================
# 2. Generate Sample Sleep Data
# ===============================
np.random.seed(42)
dates = pd.date_range(start='2024-01-01', periods=90)

# Base sleep ~7 hours, add weekly seasonality: weekends higher
sleep_hours = 7 + 0.5*np.sin(2*np.pi*dates.dayofweek/7) + np.random.normal(0, 0.3, 90)

df = pd.DataFrame({'ds': dates, 'y': sleep_hours})
print("📊 Sample Sleep Data (First 5 Days):")
print(df.head(), "\n")

# Save data
df.to_csv("sleep_data.csv", index=False)
print("✅ Saved sleep data as 'sleep_data.csv'\n")

# ===============================
# 3. Initialize Prophet Model with Weekly Seasonality
# ===============================
model = Prophet(weekly_seasonality=True, daily_seasonality=False)
model.fit(df)

# ===============================
# 4. Forecast Next 7 Days
# ===============================
future = model.make_future_dataframe(periods=7)
forecast = model.predict(future)

# Save forecast
forecast[['ds','yhat','yhat_lower','yhat_upper']].to_csv("sleep_forecast.csv", index=False)
print("✅ Saved forecast as 'sleep_forecast.csv'\n")
# yhat = predicted sleep hours
# yhat_lower = lower bound of prediction of sleep hours
# yhat_upper = upper bound of prediction of sleep hours


# ===============================
# 5. Plot Components (Trend + Weekly)
# ===============================
model.plot_components(forecast)
plt.show()

# ===============================
# 6. Identify Best/Worst Sleep Days
# ===============================
# Extract weekly component (Prophet automatically calculates)
weekly = forecast[['ds','weekly']].dropna()

best_day = weekly.iloc[weekly['weekly'].idxmax()]['ds'].day_name()
worst_day = weekly.iloc[weekly['weekly'].idxmin()]['ds'].day_name()

print(f"✅ Best sleep day of the week: {best_day}")
print(f"✅ Worst sleep day of the week: {worst_day}")

# ===============================
# 7. Determine Trend Direction
# ===============================
if forecast['yhat'].iloc[-1] > forecast['yhat'].iloc[0]:
    print("✅ Sleep duration is increasing over time.")
else:
    print("✅ Sleep duration is decreasing over time.")

# ===============================
# 8. Plot Forecast
# ===============================
fig = model.plot(forecast)
plt.title("Sleep Duration Forecast (Next 7 Days)", fontsize=14)
plt.ylabel("Sleep Hours")
plt.xlabel("Date")
plt.savefig("sleep_forecast_plot.png")
plt.show()
print("✅ Saved forecast plot as 'sleep_forecast_plot.png'")
