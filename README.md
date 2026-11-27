# Social-Media-Reach-Analysis
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# ==========================================
# 1. DATA GENERATION / LOADING
# ==========================================
# Replace this block with `df = pd.read_csv("your_dataset.csv")` if using a Kaggle CSV.
np.random.seed(42)
n_posts = 500

platforms = ["Instagram", "LinkedIn", "X", "YouTube"]
content_types = ["Reel/Short", "Carousel", "Static Image", "Text Post"]
posting_hours = np.random.randint(6, 23, size=n_posts)
days_of_week = np.random.choice(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    size=n_posts,
)

data = pd.DataFrame({
    "Post_ID": [f"POST_{i:04d}" for i in range(1, n_posts + 1)],
    "Platform": np.random.choice(platforms, size=n_posts, p=[0.4, 0.25, 0.2, 0.15]),
    "Content_Type": np.random.choice(content_types, size=n_posts, p=[0.35, 0.3, 0.2, 0.15]),
    "Posting_Hour": posting_hours,
    "Day_of_Week": days_of_week,
    "Hashtag_Count": np.random.randint(0, 15, size=n_posts),
    "Caption_Length": np.random.randint(20, 400, size=n_posts),
    "Likes": np.random.randint(50, 2500, size=n_posts),
    "Comments": np.random.randint(5, 300, size=n_posts),
    "Shares": np.random.randint(2, 500, size=n_posts),
    "Saves": np.random.randint(5, 600, size=n_posts),
})

# Simulate realistic Reach & Impressions driven by engagement signals and format multipliers
format_multiplier = data["Content_Type"].map({
    "Reel/Short": 1.45,
    "Carousel": 1.20,
    "Static Image": 0.95,
    "Text Post": 0.80,
})

base_reach = (
    data["Likes"] * 4.2
    + data["Comments"] * 12.5
    + data["Shares"] * 18.0
    + data["Saves"] * 15.0
    + np.random.normal(1500, 600, size=n_posts)
)

data["Reach"] = np.maximum(500, (base_reach * format_multiplier).astype(int))
data["Impressions"] = (data["Reach"] * np.random.uniform(1.15, 1.65, size=n_posts)).astype(int)

# ==========================================
# 2. FEATURE ENGINEERING (KPIs)
# ==========================================
data["Total_Engagements"] = data["Likes"] + data["Comments"] + data["Shares"] + data["Saves"]
data["Engagement_Rate_by_Reach (%)"] = round((data["Total_Engagements"] / data["Reach"]) * 100, 2)
data["Avg_Frequency"] = round(data["Impressions"] / data["Reach"], 2)
data["Virality_Score"] = round(((data["Shares"] + data["Saves"]) / data["Reach"]) * 100, 2)

print("--- Dataset Overview ---")
print(data.head())
print("\n--- Summary Statistics ---")
print(data[["Reach", "Impressions", "Engagement_Rate_by_Reach (%)", "Avg_Frequency"]].describe())

# ==========================================
# 3. EXPLORATORY DATA ANALYSIS (VISUALS)
# ==========================================
# A. Average Reach by Platform & Content Type
grouped_reach = (
    data.groupby(["Platform", "Content_Type"], as_index=False)["Reach"]
    .mean()
    .round(0)
)
fig1 = px.bar(
    grouped_reach,
    x="Platform",
    y="Reach",
    color="Content_Type",
    barmode="group",
    title="Average Reach by Platform & Content Format",
    template="plotly_dark",
)
fig1.show()

# B. Engagement Drivers vs. Reach (Scatter + Trendline)
fig2 = px.scatter(
    data,
    x="Shares",
    y="Reach",
    color="Content_Type",
    size="Saves",
    hover_data=["Platform", "Engagement_Rate_by_Reach (%)"],
    title="Impact of Shares & Saves on Total Reach",
    template="plotly_dark",
)
fig2.show()

# C. Optimal Posting Hour Heatmap
hourly_perf = (
    data.groupby(["Day_of_Week", "Posting_Hour"], as_index=False)["Reach"]
    .mean()
    .pivot(index="Day_of_Week", columns="Posting_Hour", values="Reach")
)
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
hourly_perf = hourly_perf.reindex(day_order)

fig3 = px.imshow(
    hourly_perf,
    labels=dict(x="Posting Hour (24h)", y="Day of Week", color="Avg Reach"),
    title="Reach Heatmap: Day of Week vs. Posting Hour",
    color_continuous_scale="Viridis",
    template="plotly_dark",
)
fig3.show()

# ==========================================
# 4. PREDICTIVE MODELING (REACH FORECASTING)
# ==========================================
features = [
    "Platform",
    "Content_Type",
    "Posting_Hour",
    "Hashtag_Count",
    "Caption_Length",
    "Likes",
    "Comments",
    "Shares",
    "Saves",
]
target = "Reach"

X = pd.get_dummies(data[features], drop_first=True)
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n--- Model Evaluation (Random Forest Regressor) ---")
print(f"R² Score: {r2_score(y_test, y_pred):.4f}")
print(f"Mean Absolute Error (MAE): {mean_absolute_error(y_test, y_pred):.2f} users")

# Feature Importance Plot
importances = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_,
}).sort_values(by="Importance", ascending=True).tail(10)

fig4 = px.bar(
    importances,
    x="Importance",
    y="Feature",
    orientation="h",
    title="Top 10 Features Driving Social Media Reach",
    template="plotly_dark",
)
fig4.show()
