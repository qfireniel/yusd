import json
import math
import os
import re
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "EbayPcLaptopsAndNetbooksClean.csv"
ALLOWED_ORIGINS = {
    origin.strip().rstrip("/")
    for origin in os.environ.get("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
}
CATEGORICAL_COLUMNS = ["brand", "condition", "gpu", "os", "storage_type", "cpu_family"]
NUMERIC_COLUMNS = [
    "cpu_generation",
    "cpu_speed_ghz",
    "ram_gb",
    "ssd_gb",
    "hdd_gb",
    "screen_inch",
    "resolution_width",
    "touchscreen",
    "backlit_keyboard",
    "num_features",
    "is_laptop_type",
]
FEATURE_COLUMNS = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
MODEL_STATE = {"ready": False, "error": None, "model": None, "options": {}, "rows": 0}
STATE_LOCK = threading.Lock()


def cpu_family(text):
    text = str(text).lower()
    patterns = [
        (r"i9", "Core i9"),
        (r"i7", "Core i7"),
        (r"i5", "Core i5"),
        (r"i3", "Core i3"),
        (r"ryzen\s*9", "Ryzen 9"),
        (r"ryzen\s*7", "Ryzen 7"),
        (r"ryzen\s*5", "Ryzen 5"),
        (r"ryzen\s*3", "Ryzen 3"),
        (r"celeron", "Celeron"),
        (r"pentium", "Pentium"),
        (r"atom", "Atom"),
        (r"core\s*2", "Core 2 Duo"),
        (r"xeon", "Xeon"),
        (r"amd", "AMD other"),
    ]
    for pattern, name in patterns:
        if re.search(pattern, text):
            return name
    if text in ("undefined", "not applicable", "nan"):
        return "unknown"
    return "other"


def cpu_generation(text):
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


def build_training_data(raw):
    data = raw[raw["Condition"] != "For parts or not working"].copy()
    features = pd.DataFrame(index=data.index)
    features["brand"] = data["Brand"]
    features["condition"] = data["Condition"].map(condition_group)
    features["gpu"] = data["GPU"]
    features["os"] = data["OS"]
    features["storage_type"] = data["Storage Type"]
    features["cpu_family"] = data["Processor"].map(cpu_family)
    features["cpu_generation"] = data["Processor"].map(cpu_generation)

    speed = pd.to_numeric(data["Processor Speed"], errors="coerce")
    features["cpu_speed_ghz"] = np.where(data["Processor Speed Unit"] == "MHz", speed / 1000, speed)

    ram = pd.to_numeric(data["Ram Size"], errors="coerce")
    ram = np.where(data["Ram Size Unit"] == "mb", ram / 1024, ram)
    features["ram_gb"] = np.where(ram > 128, np.nan, ram)

    ssd = pd.to_numeric(data["SSD Capacity"], errors="coerce")
    features["ssd_gb"] = np.where(data["SSD Capacity Unit"] == "tb", ssd * 1024, ssd)
    hdd = pd.to_numeric(data["Hard Drive Capacity"], errors="coerce")
    features["hdd_gb"] = np.where(data["Hard Drive Capacity Unit"] == "tb", hdd * 1024, hdd)

    screen = pd.to_numeric(data["Screen Size (inch)"], errors="coerce")
    features["screen_inch"] = np.where((screen < 7) | (screen > 20), np.nan, screen)
    features["resolution_width"] = pd.to_numeric(data["Width of the Display"], errors="coerce")
    feature_text = data["Features"].fillna("").str.lower()
    features["touchscreen"] = feature_text.str.contains("touch").astype(int)
    features["backlit_keyboard"] = feature_text.str.contains("backlit").astype(int)
    features["num_features"] = data["Features"].fillna("").map(
        lambda value: len([item for item in value.split(",") if item.strip()])
    )
    features["is_laptop_type"] = (data["Type"] == "notebook/laptop").astype(int)
    features["price"] = data["Price"]

    spec_columns = [
        "cpu_generation",
        "cpu_speed_ghz",
        "ram_gb",
        "ssd_gb",
        "hdd_gb",
        "screen_inch",
        "resolution_width",
    ]
    known_specs = features[spec_columns].notna().sum(axis=1) + (features["cpu_family"] != "unknown")
    features = features[known_specs >= 3]
    features = features[(features["price"] >= 30) & (features["price"] <= 3000)]
    return features.reset_index(drop=True)


def train_model():
    try:
        raw = pd.read_csv(DATASET)
        training_data = build_training_data(raw)
        numeric_pipeline = Pipeline(
            [("impute", SimpleImputer(strategy="median", add_indicator=True))]
        )
        preprocessor = ColumnTransformer(
            [
                ("num", numeric_pipeline, NUMERIC_COLUMNS),
                ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ]
        )
        model = Pipeline(
            [
                ("columntransformer", preprocessor),
                (
                    "randomforestregressor",
                    RandomForestRegressor(
                        n_estimators=300, random_state=42, n_jobs=-1
                    ),
                ),
            ]
        )
        model.fit(training_data[FEATURE_COLUMNS], training_data["price"])
        options = {
            column: sorted(
                training_data[column].dropna().astype(str).unique().tolist(),
                key=str.casefold,
            )
            for column in CATEGORICAL_COLUMNS
        }
        with STATE_LOCK:
            MODEL_STATE.update(
                {
                    "ready": True,
                    "model": model,
                    "options": options,
                    "rows": len(training_data),
                }
            )
        print("Laptop price model is ready.")
    except Exception as error:
        traceback.print_exc()
        with STATE_LOCK:
            MODEL_STATE["error"] = str(error)


def numeric_input(payload, name, minimum=None, maximum=None):
    value = payload.get(name)
    if value is None or value == "":
        return np.nan
    if isinstance(value, bool):
        raise ValueError("{} must be a number.".format(name))
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("{} must be a number.".format(name))
    if not math.isfinite(number):
        raise ValueError("{} must be a finite number.".format(name))
    if minimum is not None and number < minimum:
        raise ValueError("{} must be at least {}.".format(name, minimum))
    if maximum is not None and number > maximum:
        raise ValueError("{} must be no more than {}.".format(name, maximum))
    return number


def prediction_row(payload):
    for field in CATEGORICAL_COLUMNS:
        if not isinstance(payload.get(field), str) or not payload[field].strip():
            raise ValueError("{} is required.".format(field.replace("_", " ")))

    return {
        "brand": payload["brand"].strip().lower(),
        "condition": payload["condition"],
        "gpu": payload["gpu"].strip().lower(),
        "os": payload["os"].strip().lower(),
        "storage_type": payload["storage_type"].strip().lower(),
        "cpu_family": payload["cpu_family"],
        "cpu_generation": numeric_input(payload, "cpu_generation", 1, 30),
        "cpu_speed_ghz": numeric_input(payload, "cpu_speed_ghz", 0.1, 10),
        "ram_gb": numeric_input(payload, "ram_gb", 1, 128),
        "ssd_gb": numeric_input(payload, "ssd_gb", 1, 100000),
        "hdd_gb": numeric_input(payload, "hdd_gb", 1, 100000),
        "screen_inch": numeric_input(payload, "screen_inch", 7, 20),
        "resolution_width": numeric_input(payload, "resolution_width", 320, 10000),
        "touchscreen": int(bool(payload.get("touchscreen"))),
        "backlit_keyboard": int(bool(payload.get("backlit_keyboard"))),
        "num_features": numeric_input(payload, "num_features", 0, 100),
        "is_laptop_type": 1,
    }


class EstimatorHandler(BaseHTTPRequestHandler):
    def send_json(self, status, value):
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.add_cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def add_cors_headers(self):
        origin = self.headers.get("Origin")
        if origin and origin.rstrip("/") in ALLOWED_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Vary", "Origin")

    def origin_is_allowed(self):
        origin = self.headers.get("Origin")
        return not origin or origin.rstrip("/") in ALLOWED_ORIGINS

    def do_OPTIONS(self):
        if not self.origin_is_allowed():
            self.send_json(403, {"error": "This website is not allowed to use the estimator API."})
            return
        self.send_response(204)
        self.add_cors_headers()
        self.end_headers()

    def do_GET(self):
        if not self.origin_is_allowed():
            self.send_json(403, {"error": "This website is not allowed to use the estimator API."})
            return
        path = urlparse(self.path).path
        with STATE_LOCK:
            ready = MODEL_STATE["ready"]
            error = MODEL_STATE["error"]
            rows = MODEL_STATE["rows"]
            options = MODEL_STATE["options"]
        if path == "/api/health":
            self.send_json(
                200,
                {"ready": ready, "error": error, "training_rows": rows},
            )
        elif path == "/api/options":
            if not ready:
                self.send_json(503, {"error": error or "Model is still starting."})
            else:
                self.send_json(200, {"options": options})
        else:
            self.send_json(404, {"error": "Not found."})

    def do_POST(self):
        if not self.origin_is_allowed():
            self.send_json(403, {"error": "This website is not allowed to use the estimator API."})
            return
        if urlparse(self.path).path != "/api/predict":
            self.send_json(404, {"error": "Not found."})
            return

        with STATE_LOCK:
            model = MODEL_STATE["model"]
            rows = MODEL_STATE["rows"]
            error = MODEL_STATE["error"]
        if model is None:
            self.send_json(503, {"error": error or "Model is still starting."})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 16384:
                raise ValueError("Request body must be a valid JSON object.")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("Request body must be a JSON object.")
            row = pd.DataFrame([prediction_row(payload)], columns=FEATURE_COLUMNS)
            estimate = float(model.predict(row)[0])
            self.send_json(
                200,
                {
                    "estimated_price": round(estimate, 2),
                    "training_rows": rows,
                },
            )
        except (ValueError, json.JSONDecodeError) as error:
            self.send_json(400, {"error": str(error)})
        except Exception:
            traceback.print_exc()
            self.send_json(500, {"error": "The prediction failed. Check the server log."})

    def log_message(self, format_string, *args):
        print("{} - {}".format(self.address_string(), format_string % args))


if __name__ == "__main__":
    if not DATASET.exists():
        raise FileNotFoundError("Dataset not found: {}".format(DATASET))
    threading.Thread(target=train_model, daemon=True).start()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), EstimatorHandler)
    print("API server listening on http://{}:{}".format(host, port))
    server.serve_forever()
