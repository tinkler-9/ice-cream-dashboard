"""Artificial data for the Streamlit lesson.

NOTHING IN THIS FILE IS REAL. We invent one year of daily ice cream sales for
three shops, plus the output of a pretend "model". That way the lesson can
focus on Streamlit instead of on data cleaning or machine learning.

In a real project you would replace these functions with
`pd.read_csv(...)`, a database query, or `model.predict(...)`.

Three things to import in your app:

    from fake_data import load_sales, load_forecast, predict_sales
"""

import numpy as np
import pandas as pd

SHOPS = ["Beach", "Downtown", "Park"]

# The "model": scoops sold = base + extra scoops for every degree of warmth.
_BASE = {"Beach": 60, "Downtown": 220, "Park": 110}
_PER_DEGREE = {"Beach": 22, "Downtown": 6, "Park": 13}
_WEEKEND_BOOST = 1.35
_PROMO_BOOST = 1.20


def _formula(shop, temperature, is_weekend, promo=False):
    """The made-up rule behind both the data and the predictions."""
    scoops = _BASE[shop] + _PER_DEGREE[shop] * np.maximum(temperature, 0)
    scoops = scoops * np.where(is_weekend, _WEEKEND_BOOST, 1.0)
    scoops = scoops * np.where(promo, _PROMO_BOOST, 1.0)
    return scoops


def _seasonal_temperature(dates):
    """Cold in January (about 3 °C), warm in July (about 25 °C)."""
    day_of_year = dates.dayofyear.to_numpy()
    return 14 + 11 * np.sin(2 * np.pi * (day_of_year - 105) / 365)


def load_sales():
    """Daily sales for 2025, one row per day and shop.

    Columns:
        date         the day
        shop         "Beach", "Downtown" or "Park"
        temperature  that day's temperature in °C
        is_weekend   True on Saturday and Sunday
        sales        scoops actually sold
        predicted    scoops our pretend model predicted for that day
    """
    rng = np.random.default_rng(42)
    dates = pd.date_range("2025-01-01", "2025-12-31", freq="D")
    temperature = _seasonal_temperature(dates) + rng.normal(0, 3, len(dates))
    is_weekend = dates.dayofweek.to_numpy() >= 5

    frames = []
    for shop in SHOPS:
        # What really happened: the rule, plus random day-to-day noise.
        actual = _formula(shop, temperature, is_weekend) * rng.normal(1, 0.10, len(dates))
        # What the model predicted: the rule, using an imperfect weather forecast.
        forecast_temperature = temperature + rng.normal(0, 2, len(dates))
        predicted = _formula(shop, forecast_temperature, is_weekend)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "shop": shop,
                    "temperature": temperature.round(1),
                    "is_weekend": is_weekend,
                    "sales": actual.round().astype(int),
                    "predicted": predicted.round().astype(int),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def load_forecast():
    """The model's forecast for the 30 days after the sales data ends.

    Columns:
        date       the future day
        shop       "Beach", "Downtown" or "Park"
        predicted  scoops the model expects to sell
        lower      low end of the model's uncertainty range
        upper      high end of the model's uncertainty range
    """
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    temperature = _seasonal_temperature(dates)
    is_weekend = dates.dayofweek.to_numpy() >= 5
    # The further ahead we look, the less sure the model is.
    uncertainty = 0.08 + 0.006 * np.arange(len(dates))

    frames = []
    for shop in SHOPS:
        predicted = _formula(shop, temperature, is_weekend)
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "shop": shop,
                    "predicted": predicted.round().astype(int),
                    "lower": (predicted * (1 - uncertainty)).round().astype(int),
                    "upper": (predicted * (1 + uncertainty)).round().astype(int),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def predict_sales(temperature, is_weekend=False, promo=False, shop="Beach"):
    """Ask the pretend model: how many scoops will this shop sell?

    Example:
        predict_sales(temperature=28, is_weekend=True, shop="Beach")
    """
    return int(round(float(_formula(shop, temperature, is_weekend, promo))))
