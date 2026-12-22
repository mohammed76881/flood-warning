"""مولّد بيانات محاكاة لتجمع مياه الأمطار في 12 موقعاً على طرق حضرية.
البيانات ليست قياسات حقيقية. التشغيل: python generate_data.py"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N_SITES, N_STORMS, STEPS = 12, 80, 18   # كل خطوة = 10 دقائق

sites = [dict(site_id=f"S{i+1:02d}",
              depression_m=rng.uniform(0.1, 1.5),       # عمق انخفاض الموقع
              drain_capacity=rng.uniform(1.5, 5.0),     # سم لكل 10 دقائق
              base_blockage=rng.uniform(5, 60))         # نسبة انسداد التصريف
         for i in range(N_SITES)]

rows = []
start = pd.Timestamp("2023-01-01")
for storm in range(N_STORMS):
    t0 = start + pd.Timedelta(days=9 * storm)
    peak, center, width = rng.gamma(2, 2.2), rng.uniform(4, 13), rng.uniform(2, 6)
    rain = peak * np.exp(-((np.arange(STEPS) - center) / width) ** 2)
    for s in sites:
        r = np.clip(rain * rng.lognormal(0, 0.25, STEPS), 0, None)  # مطر الموقع
        block = np.clip(s["base_blockage"] + rng.normal(0, 10), 0, 95)
        depth, d = [], 0.0
        for k in range(STEPS):
            inflow = 0.55 * r[k] * (1 + s["depression_m"])
            outflow = s["drain_capacity"] * (1 - block / 100)
            d = max(0.0, d + inflow - outflow + rng.normal(0, 0.8))
            depth.append(d)
        for k in range(STEPS - 3):   # آخر 3 خطوات لا يُعرف مستقبلها
            rows.append(dict(
                time=t0 + pd.Timedelta(minutes=10 * k), storm_id=storm, site_id=s["site_id"],
                rain_10min_mm=r[k], rain_60min_mm=r[max(0, k - 5):k + 1].sum(),
                water_level_cm=depth[k], water_rise_cm=depth[k] - (depth[k - 1] if k else 0),
                depression_m=s["depression_m"], drain_capacity=s["drain_capacity"],
                drain_blockage_pct=block,
                flood_next_30min=int(max(depth[k + 1:k + 4]) >= 15)))

df = pd.DataFrame(rows)
num = df.select_dtypes("float").columns
df[num] = df[num].round(2)

# أعطال حساسات مقصودة: قيم ناقصة وقيم مستحيلة
def pick(frac):
    return rng.random(len(df)) < frac
df.loc[pick(.03), "water_level_cm"] = np.nan
df.loc[pick(.02), "rain_10min_mm"] = np.nan
df.loc[pick(.02), "drain_blockage_pct"] = np.nan
df.loc[pick(.008), "water_level_cm"] = 999
df.loc[pick(.008), "rain_10min_mm"] = -5
df.loc[pick(.005), "drain_blockage_pct"] = 150

df.to_csv("road_water.csv", index=False)
print(df.shape, df.flood_next_30min.mean())
