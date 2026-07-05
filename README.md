# Federated Learning for Short-Term Wind Speed Prediction

## Project Overview

This project investigates the use of Federated Learning (FL) for short-term wind speed prediction using weather observations from the Finnish Meteorological Institute (FMI) Open Data service.

The objective is to predict wind speed one hour ahead using weather measurements collected from five Finnish weather stations. Three learning approaches are compared:

- Local-only baseline
- Nearest-neighbour Federated Learning
- Fully-connected Federated Learning

The project was completed for the **Federated Machine Learning** course.

---

## Dataset

The data was downloaded from the Finnish Meteorological Institute (FMI) Open Data service:

https://en.ilmatieteenlaitos.fi/open-data

The following weather stations were used:

- Helsinki Kaisaniemi
- Turku Airport
- Jyväskylä Airport
- Kuopio Airport
- Oulu Airport

Each station contains approximately one year of hourly observations.

### Features

- Wind speed
- Temperature
- Relative humidity
- Air pressure

### Target

- Wind speed one hour later
## Methodology

Each weather station is treated as an independent node in a federated learning network.

The project compares three systems:

1. Local-only baseline
2. Nearest-neighbour Federated Learning
3. Fully-connected Federated Learning

Each station trains a Ridge Regression model locally. During federated learning, model parameters are exchanged between neighbouring stations over five communication rounds.

---

## Requirements

Python 3.10+

Required Python packages:

```
numpy
pandas
matplotlib
scikit-learn
```

Install with:

```bash
pip install numpy pandas matplotlib scikit-learn
```

---

## Running the Project

Run the main script:

```bash
python fmi_wind_speed_prediction.py
```

The script automatically:

- Loads the weather station data
- Trains all models
- Runs federated learning
- Evaluates model performance
- Saves plots and result tables

---

## Results

The generated output is saved inside the `results` folder:

- Prediction scatter plot
- Validation loss plot
- Per-station results
- Summary performance table

The local-only baseline achieved the lowest test Mean Squared Error (MSE), while both federated learning approaches produced slightly higher errors.

---