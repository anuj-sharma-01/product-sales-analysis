"""
generate_data.py
Synthetic 3-year retail sales dataset with realistic seasonality and YoY growth.
"""

import numpy as np
import pandas as pd

CATEGORIES = {
    "Electronics":       {"margin": 0.22, "season": [.90,.85,.95,1,.95,.90,.88,.92,1,1.05,1.50,1.70]},
    "Apparel":           {"margin": 0.38, "season": [.80,.75,1.1,1.15,1,.90,.85,1.2,1.1,1,1.30,1.40]},
    "Home & Kitchen":    {"margin": 0.31, "season": [.95,.90,1.05,1.1,1.15,1,.95,.95,1,1.05,1.35,1.45]},
    "Beauty":            {"margin": 0.45, "season": [1,.95,1.05,1,1,.95,.90,.95,1,1.1,1.30,1.50]},
    "Sports & Outdoors": {"margin": 0.28, "season": [.85,.95,1.2,1.3,1.35,1.25,1.1,1,.95,.85,1.1,1.2]},
    "Books & Media":     {"margin": 0.18, "season": [1,.95,1,.95,.95,1,1,1.05,1.1,1.05,1.25,1.40]},
    "Toys & Games":      {"margin": 0.25, "season": [.70,.65,.75,.80,.85,.95,.95,.90,.95,1.1,1.90,2.20]},
    "Grocery":           {"margin": 0.15, "season": [1,.95,1,1,1,1.05,1.05,1,1,1.05,1.2,1.35]},
}
REGIONS   = ["North", "South", "East", "West", "Central"]
CITIES    = {"North":"Delhi","South":"Chennai","East":"Kolkata","West":"Mumbai","Central":"Bhopal"}
ADJ = ["Aurora","Summit","Drift","Nimbus","Cobalt","Linen","Harbor","Brisk","Quartz","Verve",
       "Atlas","Onyx","Maple","Tidal","Vesper","Crest","Frost","Ember","Spark","Zephyr"]
NOUN = ["Pack","Chair","Blender","Jacket","Lamp","Backpack","Headphones","Skillet","Notebook",
        "Sneaker","Tent","Mug","Speaker","Serum","Board","Kit","Set","Bundle","Pro","Lite"]
PRICE_RANGE = {
    "Electronics":(1500,65000), "Apparel":(499,8999), "Grocery":(99,1999),
    "Beauty":(299,4999), "Home & Kitchen":(599,18999),
    "Sports & Outdoors":(799,24999), "Books & Media":(149,1499), "Toys & Games":(299,8999),
}


def generate_data(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Build product catalog
    products = []
    pid = 0
    for cat, info in CATEGORIES.items():
        lo, hi = PRICE_RANGE[cat]
        for _ in range(int(rng.integers(5, 8))):
            pid += 1
            products.append({
                "product_id":   f"P{pid:03d}",
                "product_name": f"{rng.choice(ADJ)} {rng.choice(NOUN)}",
                "category":     cat,
                "price":        round(float(rng.uniform(lo, hi)), -1),
                "margin":       round(float(info["margin"]) + float(rng.uniform(-0.04, 0.04)), 3),
            })
    prod_df = pd.DataFrame(products)

    # Build transactions
    rows = []
    customer_ids = [f"C{i+1:04d}" for i in range(500)]
    for yi, year in enumerate([2023, 2024, 2025]):
        growth = 1 + yi * 0.12
        for month in range(12):
            for cat, info in CATEGORIES.items():
                cat_prods = prod_df[prod_df["category"] == cat]
                n_orders = max(5, int(round(float(rng.uniform(20, 30)) * growth * info["season"][month])))
                for _ in range(n_orders):
                    prod  = cat_prods.sample(1, random_state=int(rng.integers(0, 999999))).iloc[0]
                    qty   = int(rng.integers(1, 5))
                    day   = int(rng.integers(1, 29))
                    cust  = rng.choice(customer_ids)
                    region = rng.choice(REGIONS)
                    rev   = round(prod["price"] * qty, 2)
                    prof  = round(rev * prod["margin"], 2)
                    rows.append({
                        "date":         pd.Timestamp(year, month + 1, day),
                        "year":         year,
                        "month":        month + 1,
                        "month_name":   pd.Timestamp(year, month + 1, 1).strftime("%b"),
                        "day_of_week":  pd.Timestamp(year, month + 1, day).day_name(),
                        "customer_id":  cust,
                        "product_id":   prod["product_id"],
                        "product_name": prod["product_name"],
                        "category":     cat,
                        "region":       region,
                        "city":         CITIES[region],
                        "qty":          qty,
                        "revenue":      rev,
                        "profit":       prof,
                        "margin_pct":   prod["margin"],
                    })

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    return df
