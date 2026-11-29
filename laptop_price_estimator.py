# =====================================================================
#  USED LAPTOP PRICE ESTIMATOR  -  Machine Learning Group Project
#  Paste this whole code into ONE Google Colab cell and press Run.
#  When asked, upload the file "EbayPcLaptopsAndNetbooksClean.csv".
# =====================================================================

# ---------------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ---------------------------------------------------------------------
import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 200)
RANDOM_STATE = 42   # keeps results the same every time we run


# ---------------------------------------------------------------------
# 2. UPLOAD AND LOAD THE DATASET
#    eBay listings of used / refurbished / new laptops scraped in 2024.
#    Each row is one listing with its price and specifications.
# ---------------------------------------------------------------------
FILE = "EbayPcLaptopsAndNetbooksClean.csv"
if os.path.exists(FILE):
    file_name = FILE
else:
    from google.colab import files
    print(f"Please upload the file {FILE}")
    uploaded = files.upload()
    file_name = list(uploaded.keys())[0]

raw = pd.read_csv(file_name)

print("\n========== DATASET LOADED ==========")
print("Shape (rows, columns):", raw.shape)
print(raw.head())


# ---------------------------------------------------------------------
# 3. FIRST LOOK AT THE RAW DATA
# ---------------------------------------------------------------------
print("\n========== COLUMN TYPES ==========")
print(raw.dtypes)

print("\n========== PRICE SUMMARY (US $) ==========")
print(raw["Price"].describe().round(2))

# 3.1 Missing values in each column
missing = raw.isnull().sum().sort_values(ascending=True)
missing = missing[missing > 0]
plt.figure(figsize=(9, 5))
plt.barh(missing.index, missing.values / len(raw) * 100, color="indianred")
plt.xlabel("% of rows missing")
plt.title("Missing values in the raw dataset")
plt.tight_layout()
plt.show()
print("Observation: many listings are missing important specs (RAM, storage, screen size).")
print("Note: missing text values are also written as 'unknown', 'undefined' or 'other'.")


# ---------------------------------------------------------------------
# 4. DATA CLEANING AND FEATURE ENGINEERING
#    The raw columns are messy text. We turn them into clean, useful
#    features that a model can learn from.
# ---------------------------------------------------------------------

def to_number(series):
    """Convert text to numbers; anything that is not a number becomes NaN (missing)."""
    return pd.to_numeric(series, errors="coerce")


def cpu_family(text):
    """Group the long processor names into families, e.g. 'intel core i5 8th generation' -> 'Core i5'."""
    text = str(text).lower()
    patterns = [
        (r"i9", "Core i9"), (r"i7", "Core i7"), (r"i5", "Core i5"), (r"i3", "Core i3"),
        (r"ryzen\s*9", "Ryzen 9"), (r"ryzen\s*7", "Ryzen 7"), (r"ryzen\s*5", "Ryzen 5"), (r"ryzen\s*3", "Ryzen 3"),
        (r"celeron", "Celeron"), (r"pentium", "Pentium"), (r"atom", "Atom"), (r"core\s*2", "Core 2 Duo"),
        (r"xeon", "Xeon"), (r"amd", "AMD other"),
    ]
    for pattern, name in patterns:
        if re.search(pattern, text):
            return name
    if text in ("undefined", "not applicable", "nan"):
        return "unknown"
    return "other"


def cpu_generation(text):
    """Find the processor generation, e.g. '8th generation' -> 8, 'i5-6300u' -> 6, 'i7-10510u' -> 10."""
    text = str(text).lower()
    match = re.search(r"(\d+)(?:st|nd|rd|th)\s*gen", text)
    if match:
        return float(match.group(1))
    match = re.search(r"i[3579][\s-]*(\d{4,5})", text)
    if match:
        digits = match.group(1)
        return float(digits[:2]) if len(digits) == 5 else float(digits[0])
    return np.nan


def condition_group(text):
    """Merge the many condition labels into 5 simple groups."""
    text = str(text).lower()
    if "refurb" in text:
        return "Refurbished"
    if text == "new":
        return "New"
    if text == "open box":
        return "Open box"
    if text == "used":
        return "Used"
    return "Unknown"


# Step 4.1 - remove listings that are not working laptops
print("\n========== CLEANING ==========")
print("Rows at start:", len(raw))
data = raw[raw["Condition"] != "For parts or not working"].copy()
print("After removing 'for parts or not working' listings:", len(data))

# Step 4.2 - build clean features
df = pd.DataFrame()
df["brand"] = data["Brand"]
df["condition"] = data["Condition"].map(condition_group)
df["gpu"] = data["GPU"]
df["os"] = data["OS"]
df["storage_type"] = data["Storage Type"]
df["cpu_family"] = data["Processor"].map(cpu_family)
df["cpu_generation"] = data["Processor"].map(cpu_generation)

speed = to_number(data["Processor Speed"])
df["cpu_speed_ghz"] = np.where(data["Processor Speed Unit"] == "MHz", speed / 1000, speed)

ram = to_number(data["Ram Size"])
ram = np.where(data["Ram Size Unit"] == "mb", ram / 1024, ram)
df["ram_gb"] = np.where(ram > 128, np.nan, ram)          # values above 128 GB are typing errors

ssd = to_number(data["SSD Capacity"])
df["ssd_gb"] = np.where(data["SSD Capacity Unit"] == "tb", ssd * 1024, ssd)

hdd = to_number(data["Hard Drive Capacity"])
df["hdd_gb"] = np.where(data["Hard Drive Capacity Unit"] == "tb", hdd * 1024, hdd)

screen = to_number(data["Screen Size (inch)"])
df["screen_inch"] = np.where((screen < 7) | (screen > 20), np.nan, screen)   # remove impossible sizes

df["resolution_width"] = to_number(data["Width of the Display"])

features_text = data["Features"].fillna("").str.lower()
df["touchscreen"] = features_text.str.contains("touch").astype(int)
df["backlit_keyboard"] = features_text.str.contains("backlit").astype(int)
df["num_features"] = data["Features"].fillna("").map(lambda s: len([x for x in s.split(",") if x.strip()]))
df["is_laptop_type"] = (data["Type"] == "notebook/laptop").astype(int)

df["price"] = data["Price"]

# Step 4.3 - remove listings with almost no specifications
#   (many are accessories, parts or listings with no details - a model cannot price them)
spec_cols = ["cpu_generation", "cpu_speed_ghz", "ram_gb", "ssd_gb", "hdd_gb", "screen_inch", "resolution_width"]
known_specs = df[spec_cols].notna().sum(axis=1) + (df["cpu_family"] != "unknown")
df = df[known_specs >= 3]
print("After removing listings with fewer than 3 known specs:", len(df))

# Step 4.4 - remove extreme prices (outliers)
df = df[(df["price"] >= 30) & (df["price"] <= 3000)]
print("After keeping prices between $30 and $3,000:", len(df))
df = df.reset_index(drop=True)

print("\nCleaned dataset (first 5 rows):")
print(df.head())


# ---------------------------------------------------------------------
# 5. EXPLORATORY DATA ANALYSIS (EDA) ON THE CLEAN DATA
# ---------------------------------------------------------------------

# 5.1 Price distribution
plt.figure(figsize=(8, 4))
plt.hist(df["price"], bins=50, color="steelblue", edgecolor="white")
plt.axvline(df["price"].median(), color="black", linestyle="--", label=f"Median = ${df['price'].median():.0f}")
plt.xlabel("Price (US $)")
plt.ylabel("Number of laptops")
plt.title("Distribution of laptop prices")
plt.legend()
plt.show()
print("Observation: most laptops sell for under $500; a few expensive ones make the distribution right-skewed.")

# 5.2 Median price by condition
by_condition = df.groupby("condition")["price"].median().sort_values()
plt.figure(figsize=(8, 4))
plt.barh(by_condition.index, by_condition.values, color="steelblue")
plt.xlabel("Median price (US $)")
plt.xlim(0, by_condition.max() * 1.15)
plt.title("Median price by condition")
for i, v in enumerate(by_condition.values):
    plt.text(v + 5, i, f"${v:.0f}", va="center")
plt.show()

# 5.3 Median price by processor family (most common families only)
top_cpu = df["cpu_family"].value_counts()
top_cpu = top_cpu[(top_cpu >= 15) & (~top_cpu.index.isin(["unknown", "other"]))].index
by_cpu = df[df["cpu_family"].isin(top_cpu)].groupby("cpu_family")["price"].median().sort_values()
plt.figure(figsize=(8, 4.5))
plt.barh(by_cpu.index, by_cpu.values, color="steelblue")
plt.xlabel("Median price (US $)")
plt.xlim(0, by_cpu.max() * 1.15)
plt.title("Median price by processor family")
for i, v in enumerate(by_cpu.values):
    plt.text(v + 5, i, f"${v:.0f}", va="center")
plt.show()

# 5.4 Median price by RAM size
ram_common = df[df["ram_gb"].isin([4, 8, 16, 32])]
by_ram = ram_common.groupby("ram_gb")["price"].median()
plt.figure(figsize=(7, 4))
plt.bar([f"{int(r)} GB" for r in by_ram.index], by_ram.values, color="steelblue")
plt.ylabel("Median price (US $)")
plt.title("Median price by RAM size")
for i, v in enumerate(by_ram.values):
    plt.text(i, v + 5, f"${v:.0f}", ha="center")
plt.show()
print("Observation: more RAM clearly goes with a higher price. Powerful processors (Core i7, Ryzen 7)")
print("cost more than budget ones (Celeron, Pentium). Core i3 looks slightly higher than Core i5 only because")
print("many i5 listings are older generations - that is why processor GENERATION is also an important feature.")

# 5.5 Correlation between numeric features and price
numeric_df = df.select_dtypes(include="number")
corr = numeric_df.corr()
plt.figure(figsize=(9, 7))
plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
plt.colorbar(label="Correlation")
plt.xticks(range(len(corr)), corr.columns, rotation=90)
plt.yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
plt.title("Correlation between numeric features")
plt.tight_layout()
plt.show()
print("Correlation of each feature with price:")
print(corr["price"].drop("price").sort_values(ascending=False).round(2))


# ---------------------------------------------------------------------
# 6. PREPARE DATA FOR MACHINE LEARNING
#    - Numeric columns: fill missing values with the median and add a
#      "was missing" flag (missing info itself can affect price).
#    - Text (categorical) columns: one-hot encoding turns each category
#      into its own 0/1 column.
#    - 80% of rows for training, 20% kept hidden for testing.
# ---------------------------------------------------------------------
categorical_cols = ["brand", "condition", "gpu", "os", "storage_type", "cpu_family"]
numeric_cols = [c for c in df.columns if c not in categorical_cols + ["price"]]

X = df.drop(columns="price")
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

print("\n========== TRAIN / TEST SPLIT ==========")
print("Training set:", X_train.shape)
print("Test set    :", X_test.shape)


def make_preprocessor(scale_numbers):
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale_numbers:   # Linear Regression and KNN work better with scaled numbers
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(numeric_steps), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ])


def evaluate(y_true, y_pred):
    return {
        "MAE ($)": mean_absolute_error(y_true, y_pred),
        "RMSE ($)": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


# ---------------------------------------------------------------------
# 7. TRAIN AND COMPARE FIVE REGRESSION MODELS
#    MAE  = average error in dollars (lower is better)
#    RMSE = like MAE but punishes big mistakes more (lower is better)
#    R2   = how much of the price variation the model explains (1.0 = perfect)
# ---------------------------------------------------------------------
models = {
    "Linear Regression": make_pipeline(make_preprocessor(True), LinearRegression()),
    "K-Nearest Neighbours": make_pipeline(make_preprocessor(True), KNeighborsRegressor(n_neighbors=7)),
    "Decision Tree": make_pipeline(make_preprocessor(False), DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE)),
    "Random Forest": make_pipeline(make_preprocessor(False), RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)),
    "Gradient Boosting": make_pipeline(make_preprocessor(False), GradientBoostingRegressor(random_state=RANDOM_STATE)),
}

print("\n========== MODEL COMPARISON (test set) ==========")
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    scores = evaluate(y_test, model.predict(X_test))
    scores["CV R2 (5-fold)"] = cross_val_score(model, X_train, y_train, cv=5, scoring="r2").mean()
    scores["Model"] = name
    results.append(scores)
    print(f"{name:22s} MAE = ${scores['MAE ($)']:6.1f}   RMSE = ${scores['RMSE ($)']:6.1f}   "
          f"R2 = {scores['R2']:.3f}   CV R2 = {scores['CV R2 (5-fold)']:.3f}")

results_df = pd.DataFrame(results).set_index("Model").sort_values("R2", ascending=False)
print("\n", results_df.round(3))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].barh(results_df.index, results_df["R2"], color="steelblue")
axes[0].invert_yaxis()
axes[0].set_xlabel("R2 score (higher is better)")
axes[0].set_title("R2 on the test set")
axes[0].set_xlim(0, 1)
for i, v in enumerate(results_df["R2"]):
    axes[0].text(v + 0.01, i, f"{v:.2f}", va="center")
axes[1].barh(results_df.index, results_df["MAE ($)"], color="darkorange")
axes[1].invert_yaxis()
axes[1].set_xlabel("Mean absolute error in $ (lower is better)")
axes[1].set_title("Average prediction error")
for i, v in enumerate(results_df["MAE ($)"]):
    axes[1].text(v + 1, i, f"${v:.0f}", va="center")
plt.tight_layout()
plt.show()
print("Observation: Random Forest is the best model. Linear Regression is weakest because")
print("laptop prices do not change in a simple straight-line way with the specs.")


# ---------------------------------------------------------------------
# 8. IMPROVE THE BEST MODEL (HYPERPARAMETER TUNING WITH GRIDSEARCHCV)
#    max_depth        = how deep each tree can grow
#    min_samples_leaf = minimum number of laptops at the end of a branch
#    max_features     = share of features each tree looks at when splitting
#    (this step takes about 1 minute)
# ---------------------------------------------------------------------
print("\n========== TUNING RANDOM FOREST (please wait ~1 minute) ==========")
rf_pipeline = make_pipeline(make_preprocessor(False),
                            RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))
param_grid = {
    "randomforestregressor__max_depth": [None, 15],
    "randomforestregressor__min_samples_leaf": [1, 3],
    "randomforestregressor__max_features": [1.0, 0.5],
}
grid = GridSearchCV(rf_pipeline, param_grid, cv=5, scoring="r2", n_jobs=-1)
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
y_pred = best_model.predict(X_test)
final_scores = evaluate(y_test, y_pred)

print("Best parameters :", grid.best_params_)
print(f"Best CV R2      : {grid.best_score_:.3f}")
print("\nFINAL MODEL ON THE TEST SET:")
print(f"  MAE  = ${final_scores['MAE ($)']:.2f}  (on average, the prediction is this far from the real price)")
print(f"  RMSE = ${final_scores['RMSE ($)']:.2f}")
print(f"  R2   = {final_scores['R2']:.3f}")


# ---------------------------------------------------------------------
# 9. EVALUATE THE FINAL MODEL
# ---------------------------------------------------------------------

# 9.1 Actual vs predicted prices (points close to the red line = good predictions)
plt.figure(figsize=(6.5, 6.5))
plt.scatter(y_test, y_pred, alpha=0.4, color="steelblue")
max_val = max(y_test.max(), y_pred.max())
plt.plot([0, max_val], [0, max_val], "r--", label="Perfect prediction")
plt.xlabel("Actual price (US $)")
plt.ylabel("Predicted price (US $)")
plt.title("Actual vs predicted price - tuned Random Forest")
plt.legend()
plt.show()

# 9.2 How big are the errors?
errors = y_pred - y_test
plt.figure(figsize=(8, 4))
plt.hist(errors, bins=50, color="steelblue", edgecolor="white")
plt.axvline(0, color="red", linestyle="--")
plt.xlabel("Prediction error (predicted - actual) in US $")
plt.ylabel("Number of laptops")
plt.title("Distribution of prediction errors")
plt.show()
within_100 = (np.abs(errors) <= 100).mean() * 100
print(f"{within_100:.0f}% of test laptops were predicted within $100 of their real price.")

# 9.3 Which features matter most?
feature_names = best_model.named_steps["columntransformer"].get_feature_names_out()
importances = best_model.named_steps["randomforestregressor"].feature_importances_
imp = pd.Series(importances, index=feature_names)
# combine one-hot columns (e.g. cat__brand_dell, cat__brand_hp) back into their original feature
original = [n.split("__", 1)[1] for n in imp.index]
grouped = {}
for name, value in zip(original, imp.values):
    base = name.replace("missingindicator_", "")
    for c in categorical_cols:
        if base.startswith(c + "_"):
            base = c
    grouped[base] = grouped.get(base, 0) + value
grouped = pd.Series(grouped).sort_values()

plt.figure(figsize=(8, 6))
plt.barh(grouped.index, grouped.values * 100, color="steelblue")
plt.xlabel("Importance (%)")
plt.title("Which features matter most for price?")
plt.tight_layout()
plt.show()
print("Top 5 most important features:")
top5 = grouped.sort_values(ascending=False).head(5)
for name, value in top5.items():
    print(f"  {name:18s} {value * 100:.1f} %")


# ---------------------------------------------------------------------
# 10. USE THE MODEL: ESTIMATE THE PRICE OF NEW LAPTOPS
#     Change the values below to try your own laptop.
#     Use np.nan for anything you don't know.
# ---------------------------------------------------------------------
new_laptops = pd.DataFrame([
    {   # a typical used office laptop
        "brand": "dell", "condition": "Used", "gpu": "intel", "os": "windows", "storage_type": "ssd",
        "cpu_family": "Core i5", "cpu_generation": 8, "cpu_speed_ghz": 1.6, "ram_gb": 8,
        "ssd_gb": 256, "hdd_gb": np.nan, "screen_inch": 14, "resolution_width": 1920,
        "touchscreen": 0, "backlit_keyboard": 0, "num_features": 4, "is_laptop_type": 1,
    },
    {   # a newer, more powerful refurbished laptop
        "brand": "lenovo", "condition": "Refurbished", "gpu": "intel", "os": "windows", "storage_type": "ssd",
        "cpu_family": "Core i7", "cpu_generation": 12, "cpu_speed_ghz": 2.8, "ram_gb": 16,
        "ssd_gb": 512, "hdd_gb": np.nan, "screen_inch": 14, "resolution_width": 1920,
        "touchscreen": 1, "backlit_keyboard": 1, "num_features": 8, "is_laptop_type": 1,
    },
    {   # an old budget laptop
        "brand": "hp", "condition": "Used", "gpu": "intel", "os": "chrome", "storage_type": "emmc",
        "cpu_family": "Celeron", "cpu_generation": np.nan, "cpu_speed_ghz": 1.1, "ram_gb": 4,
        "ssd_gb": np.nan, "hdd_gb": 16, "screen_inch": 11.6, "resolution_width": 1366,
        "touchscreen": 0, "backlit_keyboard": 0, "num_features": 3, "is_laptop_type": 1,
    },
])[X.columns]

predicted = best_model.predict(new_laptops)
print("\n========== PRICE ESTIMATES FOR NEW LAPTOPS ==========")
for (_, row), price in zip(new_laptops.iterrows(), predicted):
    ram_txt = f"{row['ram_gb']:.0f}GB RAM" if pd.notna(row["ram_gb"]) else "RAM unknown"
    print(f"{row['brand'].upper():7s} {row['cpu_family']:8s} {ram_txt:10s} {row['condition']:12s} -> estimated price: ${price:,.0f}")


# ---------------------------------------------------------------------
# 11. CONCLUSION
# ---------------------------------------------------------------------
print(f"""
========== CONCLUSION ==========
- We built a model that estimates the price of a used laptop from its specifications,
  using {len(raw):,} real eBay listings.
- The raw data was very messy: many missing values, mixed units (GB/TB, MHz/GHz) and
  long processor names. Cleaning turned it into {len(df):,} usable listings with
  {X.shape[1]} clean features.
- We compared five regression models. Random Forest performed best and Linear
  Regression worst, showing that price depends on the specs in a non-linear way.
- After tuning, the Random Forest explains about {final_scores['R2']*100:.0f}% of the variation in price
  (R2 = {final_scores['R2']:.2f}) with an average error of about ${final_scores['MAE ($)']:.0f}.
- The most important features were: {", ".join(top5.index[:4])}.
  Condition also matters: new, open-box and refurbished laptops sell for more than used ones.

Limitations: many listings are missing specs, sellers price differently, and listing prices
are not always the final selling price.
Future work: collect more complete data, add features such as model year and battery health,
and try more advanced models such as XGBoost.
""")
