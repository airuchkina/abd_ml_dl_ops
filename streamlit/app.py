import os
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.title("Сравнение моделей: Random Forest и Ridge")

folder = os.path.dirname(__file__)

df_rf = pd.read_csv(os.path.join(folder, "predictions_random_forest.csv"))
df_ridge = pd.read_csv(os.path.join(folder, "predictions_ridge.csv"))

df_rf["model"] = "random_forest"
df_ridge["model"] = "ridge"

st.header("Общая информация")

st.write("Random Forest:", len(df_rf), "объектов")
st.write("Ridge:", len(df_ridge), "объектов")

st.write(df_rf["predicted_price"].describe())
st.write(df_ridge["predicted_price"].describe())

st.header("Метрики качества")

for name, df in [("random_forest", df_rf), ("ridge", df_ridge)]:
    mae = mean_absolute_error(df["real_price"], df["predicted_price"])
    rmse = mean_squared_error(df["real_price"], df["predicted_price"]) ** 0.5
    r2 = r2_score(df["real_price"], df["predicted_price"])
    st.write(f"{name}: MAE = {mae:.2f}, RMSE = {rmse:.2f}, R2 = {r2:.3f}")

st.header("Графики")

fig, ax = plt.subplots()
ax.hist(df_rf["predicted_price"], bins=40, alpha=0.5, label="random_forest")
ax.hist(df_ridge["predicted_price"], bins=40, alpha=0.5, label="ridge")
ax.set_xlabel("Предсказанная цена")
ax.set_ylabel("Частота")
ax.legend()
st.pyplot(fig)

fig, ax = plt.subplots()
data = [df_rf["predicted_price"], df_ridge["predicted_price"]]
ax.boxplot(data, label=["random_forest", "ridge"])
ax.set_ylabel("Предсказанная цена")
st.pyplot(fig)

fig, ax = plt.subplots()
ax.scatter(df_rf["real_price"], df_rf["predicted_price"], alpha=0.3, label="random_forest")
ax.scatter(df_ridge["real_price"], df_ridge["predicted_price"], alpha=0.3, label="ridge")
lo = min(df_rf["real_price"].min(), df_ridge["real_price"].min())
hi = max(df_rf["real_price"].max(), df_ridge["real_price"].max())
ax.set_xlabel("Реальная цена")
ax.set_ylabel("Предсказанная цена")
ax.legend()
st.pyplot(fig)
