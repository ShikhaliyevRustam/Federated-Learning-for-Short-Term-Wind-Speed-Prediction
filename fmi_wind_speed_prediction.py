"""
Federated Learning project using FMI weather station data.

Task:
Predict wind speed one hour ahead using:
- current wind speed
- temperature
- relative humidity
- air pressure

The script compares:
1. Local-only baseline
2. Nearest-neighbour FL graph
3. Fully-connected FL graph
"""

from pathlib import Path
DATA_FOLDER = Path("data")

STATION_FILES = {
    "Helsinki Kaisaniemi": DATA_FOLDER / "Helsinki Kaisaniemi_ 1.1.2025 - 1.1.2026_b620dcad-426d-44fe-95a7-4a5af376e706.csv",
    "Turku Airport": DATA_FOLDER / "Turku airport_ 1.1.2025 - 1.1.2026_254a5f07-deb3-449b-953f-dd75df06f52a.csv",
    "Jyväskylä Airport": DATA_FOLDER / "Jyväskylä airport AWOS_ 1.1.2025 - 1.1.2026_1d1ace9c-dca3-4d29-acbc-646161da0135.csv",
    "Kuopio Airport": DATA_FOLDER / "Siilinjärvi Kuopio airport_ 1.1.2025 - 1.1.2026_7d3fea61-a03f-44f2-ab35-dd97a74eccd6.csv",
    "Oulu Airport": DATA_FOLDER / "Oulu airport_ 1.1.2025 - 1.1.2026_91772cbc-66ad-4438-969f-23a23685b308.csv",
}

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler


# -----------------------------
# Basic project settings
# -----------------------------

RANDOM_SEED = 42
RIDGE_ALPHA = 1.0
FL_ALPHA = 0.05
FL_ROUNDS = 5

RESULTS_FOLDER = Path("results")
RESULTS_FOLDER.mkdir(exist_ok=True)


FEATURE_COLUMNS = [
    "wind_speed",
    "humidity",
    "temperature",
    "air_pressure",
]


# Approximate station coordinates used only for graph construction
STATION_COORDINATES = {
    "Helsinki Kaisaniemi": (60.175, 24.944),
    "Turku Airport": (60.514, 22.263),
    "Jyväskylä Airport": (62.399, 25.678),
    "Kuopio Airport": (63.007, 27.798),
    "Oulu Airport": (64.930, 25.354),
}


def find_column(columns, keyword):
    """Find the first column name containing a keyword."""
    for column in columns:
        if keyword.lower() in column.lower():
            return column
    raise ValueError(f"Could not find column containing: {keyword}")


def load_station_data(file_path):
    """Load one station CSV and create the one-hour-ahead target."""
    df = pd.read_csv(file_path)

    wind_col = find_column(df.columns, "wind speed")
    humidity_col = find_column(df.columns, "relative humidity")
    temperature_col = find_column(df.columns, "temperature")
    pressure_col = find_column(df.columns, "air pressure")

    clean_df = pd.DataFrame()
    clean_df["wind_speed"] = pd.to_numeric(df[wind_col], errors="coerce")
    clean_df["humidity"] = pd.to_numeric(df[humidity_col], errors="coerce")
    clean_df["temperature"] = pd.to_numeric(df[temperature_col], errors="coerce")
    clean_df["air_pressure"] = pd.to_numeric(df[pressure_col], errors="coerce")

    # Target: wind speed one hour later
    clean_df["target"] = clean_df["wind_speed"].shift(-1)

    clean_df = clean_df.dropna().reset_index(drop=True)
    return clean_df


def chronological_split(df):
    """Split time-series data without shuffling."""
    train_end = int(len(df) * 0.70)
    val_end = int(len(df) * 0.85)

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df


def prepare_all_data():
    """Load and scale all station datasets."""
    all_data = {}

    for station_name, file_name in STATION_FILES.items():
        df = load_station_data(file_name)
        train_df, val_df, test_df = chronological_split(df)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(train_df[FEATURE_COLUMNS])
        X_val = scaler.transform(val_df[FEATURE_COLUMNS])
        X_test = scaler.transform(test_df[FEATURE_COLUMNS])

        all_data[station_name] = {
            "train": (X_train, train_df["target"].values),
            "val": (X_val, val_df["target"].values),
            "test": (X_test, test_df["target"].values),
        }

    return all_data


def train_local_models(all_data):
    """Train one Ridge model per station."""
    models = {}

    for station_name, data in all_data.items():
        X_train, y_train = data["train"]

        model = Ridge(alpha=RIDGE_ALPHA)
        model.fit(X_train, y_train)

        models[station_name] = model

    return models


def evaluate_models(models, all_data, system_name):
    """Calculate train, validation, and test MSE for all stations."""
    rows = []

    for station_name, model in models.items():
        row = {
            "System": system_name,
            "Station": station_name,
        }

        for split_name in ["train", "val", "test"]:
            X, y = all_data[station_name][split_name]
            predictions = model.predict(X)
            row[f"{split_name}_mse"] = mean_squared_error(y, predictions)

        rows.append(row)

    return pd.DataFrame(rows)


def haversine_distance(coord_a, coord_b):
    """Calculate distance between two latitude/longitude points in km."""
    lat1, lon1 = np.radians(coord_a)
    lat2, lon2 = np.radians(coord_b)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )

    return 6371 * 2 * np.arcsin(np.sqrt(a))


def build_nearest_neighbour_graph(station_names):
    """Connect the stations as a simple north-south chain."""
    graph = {station: [] for station in station_names}

    chain = [
        "Helsinki Kaisaniemi",
        "Turku Airport",
        "Jyväskylä Airport",
        "Kuopio Airport",
        "Oulu Airport",
    ]

    for i in range(len(chain) - 1):
        station_a = chain[i]
        station_b = chain[i + 1]

        distance = haversine_distance(
            STATION_COORDINATES[station_a],
            STATION_COORDINATES[station_b],
        )

        weight = 1 / distance

        graph[station_a].append((station_b, weight))
        graph[station_b].append((station_a, weight))

    return graph


def build_fully_connected_graph(station_names):
    """Connect every station to every other station."""
    graph = {station: [] for station in station_names}

    for station_a in station_names:
        for station_b in station_names:
            if station_a == station_b:
                continue

            distance = haversine_distance(
                STATION_COORDINATES[station_a],
                STATION_COORDINATES[station_b],
            )

            weight = 1 / distance
            graph[station_a].append((station_b, weight))

    return graph


def copy_models(models):
    """Create independent copies of fitted Ridge models."""
    copied_models = {}

    for station_name, model in models.items():
        new_model = Ridge(alpha=RIDGE_ALPHA)
        new_model.coef_ = model.coef_.copy()
        new_model.intercept_ = float(model.intercept_)
        new_model.n_features_in_ = model.n_features_in_
        copied_models[station_name] = new_model

    return copied_models


def average_with_neighbours(models, graph):
    """Move each model slightly toward the models of neighbouring stations."""
    new_coefficients = {}
    new_intercepts = {}

    for station_name, neighbours in graph.items():
        current_model = models[station_name]

        weighted_coef_sum = np.zeros_like(current_model.coef_)
        weighted_intercept_sum = 0.0
        total_weight = 0.0

        for neighbour_name, edge_weight in neighbours:
            neighbour_model = models[neighbour_name]
            weighted_coef_sum += edge_weight * neighbour_model.coef_
            weighted_intercept_sum += edge_weight * neighbour_model.intercept_
            total_weight += edge_weight

        if total_weight == 0:
            new_coefficients[station_name] = current_model.coef_
            new_intercepts[station_name] = current_model.intercept_
            continue

        neighbour_coef = weighted_coef_sum / total_weight
        neighbour_intercept = weighted_intercept_sum / total_weight

        new_coefficients[station_name] = (
            (1 - FL_ALPHA) * current_model.coef_
            + FL_ALPHA * neighbour_coef
        )

        new_intercepts[station_name] = (
            (1 - FL_ALPHA) * current_model.intercept_
            + FL_ALPHA * neighbour_intercept
        )

    for station_name in models:
        models[station_name].coef_ = new_coefficients[station_name]
        models[station_name].intercept_ = new_intercepts[station_name]

    return models


def run_fl_system(local_models, all_data, graph, system_name):
    """Run synchronous FL rounds and track validation loss."""
    models = copy_models(local_models)
    history = []

    for round_number in range(FL_ROUNDS + 1):
        result_df = evaluate_models(models, all_data, system_name)
        mean_val_mse = result_df["val_mse"].mean()

        history.append({
            "round": round_number,
            "system": system_name,
            "mean_val_mse": mean_val_mse,
        })

        if round_number < FL_ROUNDS:
            models = average_with_neighbours(models, graph)

    final_results = evaluate_models(models, all_data, system_name)
    history_df = pd.DataFrame(history)

    return models, final_results, history_df


def save_prediction_plot(models, all_data):
    """Save one predicted-vs-actual plot for the test set."""
    station_name = "Helsinki Kaisaniemi"
    X_test, y_test = all_data[station_name]["test"]
    predictions = models[station_name].predict(X_test)

    plt.figure(figsize=(6, 5))
    plt.scatter(y_test, predictions, alpha=0.4)

    min_value = min(y_test.min(), predictions.min())
    max_value = max(y_test.max(), predictions.max())
    plt.plot([min_value, max_value], [min_value, max_value])

    plt.xlabel("Actual wind speed one hour later [m/s]")
    plt.ylabel("Predicted wind speed one hour later [m/s]")
    plt.title(f"Predicted vs actual wind speed: {station_name}")
    plt.tight_layout()
    plt.savefig(RESULTS_FOLDER / "predicted_vs_actual_helsinki.png", dpi=200)
    plt.close()


def save_loss_curve(history_df):
    """Save validation loss curve for both FL systems."""
    plt.figure(figsize=(7, 5))

    for system_name in history_df["system"].unique():
        system_history = history_df[history_df["system"] == system_name]
        plt.plot(system_history["round"], system_history["mean_val_mse"], label=system_name)

    plt.xlabel("FL round")
    plt.ylabel("Mean validation MSE")
    plt.title("Validation loss during FL rounds")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_FOLDER / "validation_loss_curve.png", dpi=200)
    plt.close()


def main():
    np.random.seed(RANDOM_SEED)

    all_data = prepare_all_data()
    station_names = list(all_data.keys())

    local_models = train_local_models(all_data)
    local_results = evaluate_models(local_models, all_data, "Local-only baseline")

    nearest_graph = build_nearest_neighbour_graph(station_names)
    full_graph = build_fully_connected_graph(station_names)

    nearest_models, nearest_results, nearest_history = run_fl_system(
        local_models,
        all_data,
        nearest_graph,
        "Nearest-neighbour FL",
    )

    full_models, full_results, full_history = run_fl_system(
        local_models,
        all_data,
        full_graph,
        "Fully-connected FL",
    )

    all_results = pd.concat(
        [local_results, nearest_results, full_results],
        ignore_index=True,
    )

    all_history = pd.concat(
        [nearest_history, full_history],
        ignore_index=True,
    )

    summary = (
        all_results
        .groupby("System")[["train_mse", "val_mse", "test_mse"]]
        .mean()
        .reset_index()
    )

    all_results.to_csv(RESULTS_FOLDER / "station_results.csv", index=False)
    summary.to_csv(RESULTS_FOLDER / "summary_results.csv", index=False)
    all_history.to_csv(RESULTS_FOLDER / "fl_validation_history.csv", index=False)

    save_loss_curve(all_history)
    save_prediction_plot(nearest_models, all_data)

    print("\nSummary results:")
    print(summary.round(4))

    print("\nFiles saved in the 'results' folder.")


if __name__ == "__main__":
    main()
