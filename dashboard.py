import pandas as pd
import plotly.express as px
from dash import Dash, dcc, html
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder
import numpy as np

# -----------------------------
# CARD STYLE FUNCTION (FIXED POSITION)
# -----------------------------
def card_style(color):
    return {
        "background": color,
        "color": "white",
        "padding": "16px 24px",
        "borderRadius": "12px",
        "textAlign": "center",
        "minWidth": "160px",
        "margin": "8px"
    }

# Load dataset
df = pd.read_csv("food_orders.csv")

# Clean column names
df.columns = df.columns.str.strip().str.lower()
df["order_date"] = pd.to_datetime(df["order_date"])
df["month"] = df["order_date"].dt.month

# -----------------------------
# DATA PREPARATION
# -----------------------------
city_counts = df["city"].value_counts().reset_index()
city_counts.columns = ["city", "orders"]

cuisine_counts = df["cuisine"].value_counts().reset_index()
cuisine_counts.columns = ["cuisine", "orders"]

platform_counts = df["platform"].value_counts().reset_index()
platform_counts.columns = ["platform", "orders"]

payment_counts = df["payment_method"].value_counts().reset_index()
payment_counts.columns = ["payment_method", "orders"]

status_counts = df["order_status"].value_counts().reset_index()
status_counts.columns = ["order_status", "count"]

monthly_revenue = df.groupby("month")["order_amount"].sum().reset_index()
monthly_revenue.columns = ["month", "revenue"]

# -----------------------------
# KMEANS CLUSTERING
# -----------------------------
city_stats = df.groupby("city").agg(
    orders=("order_id", "count"),
    avg_amount=("order_amount", "mean")
).reset_index()

X_cluster = city_stats[["orders", "avg_amount"]]
kmeans = KMeans(n_clusters=3, random_state=42, n_init="auto")
city_stats["cluster"] = kmeans.fit_predict(X_cluster).astype(str)

# -----------------------------
# LINEAR REGRESSION
# -----------------------------
monthly_revenue["month_id"] = np.arange(len(monthly_revenue))

X_lr = monthly_revenue[["month_id"]]
y_lr = monthly_revenue["revenue"]

model = LinearRegression()
model.fit(X_lr, y_lr)
monthly_revenue["predicted_revenue"] = model.predict(X_lr)

# -----------------------------
# CHARTS
# -----------------------------
bar_chart = px.bar(
    city_counts,
    x="city", y="orders",
    title="Orders by City",
    color="city",
    color_discrete_sequence=px.colors.qualitative.Vivid
)

pie_chart = px.pie(
    cuisine_counts,
    names="cuisine", values="orders",
    title="Order Share by Cuisine"
)

platform_chart = px.bar(
    platform_counts,
    x="platform", y="orders",
    title="Orders by Platform",
    color="platform"
)

payment_chart = px.pie(
    payment_counts,
    names="payment_method", values="orders",
    title="Payment Method Distribution",
    hole=0.4
)

status_chart = px.bar(
    status_counts,
    x="order_status", y="count",
    title="Order Status Breakdown",
    color="order_status"
)

cluster_chart = px.scatter(
    city_stats,
    x="orders", y="avg_amount",
    color="cluster",
    text="city",
    title="KMeans Cluster Analysis — City Orders vs Avg Amount"
)
cluster_chart.update_traces(textposition="top center")

lr_chart = px.scatter(
    monthly_revenue,
    x="month", y="revenue",
    title="Monthly Revenue — Actual vs Predicted (Linear Regression)",
    labels={"month": "Month", "revenue": "Revenue (₹)"}
)
lr_chart.add_scatter(
    x=monthly_revenue["month"],
    y=monthly_revenue["predicted_revenue"],
    mode="lines",
    name="Predicted"
)

rating_chart = px.histogram(
    df, x="rating",
    title="Customer Rating Distribution",
    nbins=5,
    color_discrete_sequence=["#f59e0b"]
)

delivery_chart = px.box(
    df, x="city", y="delivery_time_min",
    title="Delivery Time by City (minutes)",
    color="city"
)

# -----------------------------
# DASH APP
# -----------------------------
app = Dash(__name__)

app.layout = html.Div([
    html.H1("🍔 Online Food Order Analysis & Prediction Dashboard",
            style={"textAlign": "center", "fontFamily": "Arial", "color": "#1e293b", "padding": "20px"}),

    html.Div([
        html.Div([html.H3("Total Orders"), html.P(f"{len(df):,}")], style=card_style("#6366f1")),
        html.Div([html.H3("Total Revenue"), html.P(f"₹{df['order_amount'].sum():,.0f}")], style=card_style("#10b981")),
        html.Div([html.H3("Avg Order Value"), html.P(f"₹{df['order_amount'].mean():,.2f}")], style=card_style("#f59e0b")),
        html.Div([html.H3("Avg Delivery Time"), html.P(f"{df['delivery_time_min'].mean():.1f} min")], style=card_style("#ef4444")),
        html.Div([html.H3("Avg Rating"), html.P(f"⭐ {df['rating'].mean():.2f}")], style=card_style("#3b82f6")),
    ], style={"display": "flex", "justifyContent": "space-around", "flexWrap": "wrap", "padding": "10px"}),

    dcc.Graph(figure=bar_chart),
    dcc.Graph(figure=pie_chart),
    dcc.Graph(figure=platform_chart),
    dcc.Graph(figure=payment_chart),
    dcc.Graph(figure=status_chart),
    dcc.Graph(figure=cluster_chart),
    dcc.Graph(figure=lr_chart),
    dcc.Graph(figure=rating_chart),
    dcc.Graph(figure=delivery_chart),
])

if __name__ == "__main__":
    app.run(debug=True)