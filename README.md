# Routing Optimization for Amazon Last Mile Routing Research Challenge 2021

This repository contains the code developed for the reconstruction and optimization of delivery routes in the Amazon Last Mile Routing Research Challenge (ALMRC 2021).

The project focuses on learning route structure from historical data and reconstructing delivery sequences using machine learning and combinatorial optimization techniques.

---
## Data Preparation and Preprocessing

The notebooks contained in 
the `data_exploration_preprocessing` folder are used to generate 
all intermediate datasets required by the route reconstruction and optimization experiments starting from the original Amazon Last Mile Routing Research Challenge 2021 (ALMRC2021) data. 
Notebook `RF_zones` contains the code that implements the random forest model that is later called
by the reconstruction functions.
## Repository Structure

```text
.
├── metrics.py
├── route_reconstruction.py
├── README.md
│
├── data_exploration_preprocessing
│   ├── esplorazione_dta.ipynb
│   ├── preprocess_zones.ipynb
│   ├── RF_zones.ipynb
│   ├── validazione_zone_transition_ML.ipynb
│   └── dataset_finale.ipynb
│
├── analisi comparativa.ipynb
├── analisi_matrice_transizione.ipynb
├── analisi_geometrica_route14.ipynb
├── analisi_scalabilità_route2.ipynb
├── analisi_scalabilità_route3.ipynb
├── analisi_scalabilità_route13.ipynb
├── analisi_scalabilità_route14.ipynb
└── analisi_scalabilità_route14_gridsearch.ipynb
```

---

## Project Description

The goal is to reconstruct delivery routes from historical Amazon routing data.

The methodology combines:

- Zone-level route prediction
- Machine learning models for transition scoring
- Route reconstruction heuristics
- Traveling Salesman Problem (TSP) based optimization
- Comparative evaluation against historical routes

Several notebooks are included to analyze:

- Zone transition patterns
- Scalability behaviour
- Geometric characteristics of routes
- Comparative performance of alternative reconstruction methods

---

## Requirements

Recommended Python version:

```bash
Python 3.9
```

Main packages:

```bash
pandas
numpy
scikit-learn
networkx
matplotlib
seaborn
joblib
pulp
jupyter
```

Install dependencies with:

```bash
pip install pandas numpy scikit-learn networkx matplotlib seaborn joblib pulp jupyter
```

---

## Data

The original ALMRC datasets are not included in this repository because of their size.

Expected datasets include:

- Route information
- Travel times
- Package information
- Historical route sequences

Data files should be downloaded separately and placed in the appropriate project folders.

---

## Main Components

### metrics.py

Functions for evaluating reconstructed routes and computing performance metrics.

### route_reconstruction.py

Core route reconstruction procedures and optimization algorithms.

### Notebooks

The notebooks contain experiments, analyses and benchmarks used throughout the project.

Examples:

- Transition matrix analysis
- Route reconstruction experiments
- Scalability studies
- Geometric route analysis

---

## Typical Workflow

### 1. Prepare data

Load and preprocess:

- Route data
- Travel times
- Package data
- Historical sequences

### 2. Train predictive models

Generate features and fit machine learning models for zone transition prediction.

### 3. Reconstruct routes

Apply reconstruction algorithms and optimization procedures.

### 4. Evaluate performance

Compare reconstructed routes against historical routes using evaluation metrics.

---

## Notes

Large datasets and trained models are intentionally excluded from version control.

If required, they can be regenerated from the original ALMRC datasets.

---

## Author

Ginevra Biondi

