"""Ice cream sales dashboard: the finished example for the Streamlit lesson.

Start it from this folder with:

    streamlit run example_app.py

All data comes from fake_data.py and is artificial.
"""

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fake_data import SHOPS, load_forecast, load_sales, predict_sales

# One fixed colour per shop, so a shop looks the same in every chart.
SHOP_COLORS = {"Beach": "#257de0", "Downtown": "#f47230", "Park": "#00b894"}
# Friendlier names for the chart axes.
LABELS = {
    "date": "",
    "shop": "Shop",
    "sales": "Scoops sold",
    "predicted": "Predicted scoops",
    "temperature": "Temperature (°C)",
}

st.set_page_config(page_title="Ice Cream Dashboard!!!", page_icon="🍦", layout="wide")


# ---------- Load the data (cached, so it only happens once) ----------
@st.cache_data
def get_sales():
    return load_sales()


@st.cache_data
def get_forecast():
    return load_forecast()


sales = get_sales()
forecast = get_forecast()

# ---------- Sidebar: filters ----------
st.sidebar.header("Filters")
shops = st.sidebar.multiselect("Shops", SHOPS, default=SHOPS)
first_day = sales["date"].min().to_pydatetime()
last_day = sales["date"].max().to_pydatetime()
start, end = st.sidebar.slider(
    "Dates", min_value=first_day, max_value=last_day, value=(first_day, last_day), format="D MMM"
)
smooth = st.sidebar.toggle("Smooth lines (7-day average)", value=True)

filtered = sales[
    sales["shop"].isin(shops) & (sales["date"] >= start) & (sales["date"] <= end)
]

# ---------- Title ----------
st.title("🍦 Ice Cream Sales Dashboard")
st.caption("Artificial data for three shops in 2025. The model is pretend too. Deployed by Tatiana")

if filtered.empty:
    st.warning("No data to show. Pick at least one shop in the sidebar.")
    st.stop()

# ---------- Key numbers ----------
total = filtered["sales"].sum()
per_day = filtered.groupby("date")["sales"].sum().mean()
best_shop = filtered.groupby("shop")["sales"].sum().idxmax()
model_error = (filtered["sales"] - filtered["predicted"]).abs().mean()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Scoops sold", f"{total:,}", border=True)
col2.metric("Average per day", f"{per_day:,.0f}", border=True)
col3.metric("Best shop", best_shop, border=True)
col4.metric("Typical model error", f"{model_error:.0f} scoops", border=True)

# ---------- Tabs ----------
tab_trends, tab_model, tab_whatif, tab_data = st.tabs(
    ["Trends", "Model predictions", "What-if", "Data"]
)

with tab_trends:
    chart_data = filtered.copy()
    if smooth:
        # Replace each day by the average of the last 7 days, shop by shop.
        chart_data["sales"] = chart_data.groupby("shop")["sales"].transform(
            lambda s: s.rolling(7, min_periods=1).mean()
        )
    fig = px.line(
        chart_data,
        x="date",
        y="sales",
        color="shop",
        color_discrete_map=SHOP_COLORS,
        labels=LABELS,
        title="Scoops sold per day",
    )
    st.plotly_chart(fig)

    left, right = st.columns(2)

    by_shop = filtered.groupby("shop", as_index=False)["sales"].sum()
    fig = px.bar(
        by_shop,
        x="shop",
        y="sales",
        color="shop",
        color_discrete_map=SHOP_COLORS,
        labels=LABELS,
        title="Total scoops by shop",
    )
    fig.update_layout(showlegend=False)
    left.plotly_chart(fig)

    fig = px.scatter(
        filtered,
        x="temperature",
        y="sales",
        color="shop",
        color_discrete_map=SHOP_COLORS,
        labels=LABELS,
        opacity=0.5,
        title="Warmer days sell more ice cream",
    )
    right.plotly_chart(fig)

with tab_model:
    shop = st.selectbox("Shop", SHOPS)
    color = SHOP_COLORS[shop]
    history = sales[sales["shop"] == shop].tail(60)
    future = forecast[forecast["shop"] == shop]

    fig = go.Figure()
    # The uncertainty band: an invisible upper line, then a lower line filled up to it.
    fig.add_scatter(
        x=future["date"], y=future["upper"], line_width=0, showlegend=False, hoverinfo="skip"
    )
    fig.add_scatter(
        x=future["date"],
        y=future["lower"],
        line_width=0,
        fill="tonexty",
        fillcolor="rgba(128, 128, 128, 0.25)",
        name="Uncertainty range",
    )
    # What really happened, then what the model expects.
    fig.add_scatter(x=history["date"], y=history["sales"], line_color=color, name="Actual sales")
    fig.add_scatter(
        x=future["date"],
        y=future["predicted"],
        line_color=color,
        line_dash="dash",
        name="Forecast",
    )
    fig.update_layout(
        title=f"{shop}: the last 60 days and the 30-day forecast",
        yaxis_title="Scoops sold",
        legend_traceorder="normal",
    )
    st.plotly_chart(fig)

    with st.expander("How good was the model in 2025?"):
        shop_sales = sales[sales["shop"] == shop]
        fig = px.scatter(
            shop_sales,
            x="predicted",
            y="sales",
            opacity=0.5,
            color_discrete_sequence=[color],
            labels=LABELS,
            title="Each dot is one day. Dots on the dotted line are perfect predictions.",
        )
        low = shop_sales["predicted"].min()
        high = shop_sales["predicted"].max()
        fig.add_shape(type="line", x0=low, y0=low, x1=high, y1=high, line_dash="dot")
        st.plotly_chart(fig)

with tab_whatif:
    st.subheader("What would we sell on a day like this?")
    left, right = st.columns([1, 2])

    with left:
        whatif_shop = st.selectbox("Shop", SHOPS, key="whatif_shop")
        temperature = st.slider("Temperature (°C)", 0, 35, 22)
        is_weekend = st.toggle("Weekend")
        promo = st.toggle("Two-for-one promotion")

    # Ask the model twice: for this day, and for a normal weekday at the same temperature.
    prediction = predict_sales(temperature, is_weekend, promo, whatif_shop)
    normal_day = predict_sales(temperature, shop=whatif_shop)

    with right:
        st.metric("Predicted scoops", f"{prediction:,}", delta=prediction - normal_day)
        st.caption("The small number compares with a normal weekday at the same temperature.")

        temperatures = list(range(0, 36))
        predictions = [predict_sales(t, is_weekend, promo, whatif_shop) for t in temperatures]
        fig = px.line(
            x=temperatures,
            y=predictions,
            color_discrete_sequence=[SHOP_COLORS[whatif_shop]],
            labels={"x": "Temperature (°C)", "y": "Predicted scoops"},
            title="Prediction for every temperature",
        )
        fig.add_scatter(
            x=[temperature],
            y=[prediction],
            mode="markers",
            marker_size=14,
            marker_color="#191919",
            name="Your day",
        )
        st.plotly_chart(fig)

with tab_data:
    st.dataframe(filtered, hide_index=True)
    st.download_button(
        "Download as CSV", filtered.to_csv(index=False), file_name="ice_cream_sales.csv"
    )
