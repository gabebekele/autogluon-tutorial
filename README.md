# AutoGluon Tutorial: Predicting NYC Airbnb Prices

Learn AutoGluon's automated machine learning (AutoML) workflow by training models to predict Airbnb listing prices. The tutorial covers model training, evaluation, comparison, and saving and loading models. It includes an introduction to the AutoGluon API and a hands-on example using real NYC Airbnb listings.

**Tech Stack:** Python 3.11, AutoGluon 1.6.3, scikit-learn, pandas, NumPy, Matplotlib, Seaborn, JupyterLab, Docker

## Learning Objectives

In this tutorial, you will learn how to:

- Define a tabular regression problem
- Train an AutoGluon predictor
- Generate predictions and evaluate MAE, RMSE, and R²
- Compare models using validation and test results
- Interpret feature importance and its limitations
- Save and reload a trained predictor
- Compare AutoGluon with a Linear Regression baseline
- Investigate how feature selection affects predictions

## Key Results

### NYC Airbnb Price Prediction

The results below are from the recorded course Docker execution of the same notebooks. After filtering the original 48,895 listings, 19,630 observations remained. The data was split into 15,704 training observations and 3,926 held-out test observations.

| Model | Test MAE ($) | Test RMSE ($) | Test R² |
|---|---:|---:|---:|
| AutoGluon (with listing titles) | **42.19** | **83.21** | **0.56** |
| AutoGluon (without listing titles) | 46.38 | 89.34 | 0.49 |
| Linear Regression | 57.60 | 99.74 | 0.36 |

AutoGluon reduced test MAE by 19.5% compared with Linear Regression when both approaches used the same input features. The AutoGluon experiment with listing titles achieved a 9.0% lower MAE than the experiment without them.

AutoGluon generated 564 processed features from 11 original input features when listing titles were included. The number of text-derived features was automatically reduced during preprocessing due to available memory constraints.

Both AutoGluon predictors used the `medium` preset and a 300-second training time limit. Training took approximately 301 seconds with listing titles and 62 seconds without them. The predictors used the same training and test observations, although different candidate models completed training within the time budget. The comparison therefore reflects the performance of the two time-constrained workflows rather than an isolated measurement of the effect of title text.

### AutoGluon API Demonstration

The introductory notebook uses 240 synthetic observations, divided into 192 training and 48 test observations. Seven base models and a weighted ensemble completed training in the reported run.

| Metric | Result |
|---|---:|
| Best validation model | WeightedEnsemble_L2 |
| Validation MAE | $15.30 |
| Test MAE | $16.93 |
| Test RMSE | $20.17 |
| Test R² | 0.8921 |
| Training runtime | 11.61 seconds |

The synthetic example is intended to demonstrate the API rather than benchmark performance on actual Airbnb listings.

## Repository Structure

```text
autogluon-tutorial/
├── autogluon.API.ipynb
├── autogluon.example.ipynb
├── Dockerfile
├── requirements.txt
├── .dockerignore
├── .gitignore
└── README.md
```

| File | Description |
|---|---|
| [`autogluon.API.ipynb`](autogluon.API.ipynb) | Introduction to the AutoGluon API with a self-contained example. |
| [`autogluon.example.ipynb`](autogluon.example.ipynb) | NYC Airbnb regression, baseline comparison, feature importance, and exploratory analysis. |
| `Dockerfile` | Defines the Python environment and JupyterLab launch configuration. |
| `requirements.txt` | Python package dependencies. |
| `.dockerignore` and `.gitignore` | Exclude local data, generated artifacts, and unnecessary files. |

The dataset and generated model directories are maintained locally and are not included in the repository.

## Requirements

- Git (to clone the repository)
- Docker Desktop
- Sufficient memory and disk space for the Docker image, dataset, and generated models (at least 10 GB of free disk space recommended)

The Docker image provides Python 3.11 and the required packages. A GPU and a separate local Python installation are not required.

The following commands use Windows PowerShell.

## Setup and Execution

### 1. Clone the repository

```powershell
git clone https://github.com/gabebekele/autogluon-tutorial.git
cd autogluon-tutorial
```

### 2. Download the dataset

Download `AB_NYC_2019.csv` from [New York City Airbnb Open Data on Kaggle](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data).

Create the data directory from the project folder:

```powershell
mkdir data
```

Place the downloaded CSV at `data/AB_NYC_2019.csv`.

This step is only required for the Airbnb example notebook. The API notebook generates its own dataset.

### 3. Build the Docker image

Start Docker Desktop and run:

```powershell
docker build -t autogluon-tutorial .
```

To verify the main model dependencies:

```powershell
docker run --rm autogluon-tutorial python -c "import autogluon.tabular, lightgbm, catboost, xgboost; print('All model dependencies imported successfully')"
```

### 4. Launch JupyterLab

```powershell
docker run --rm -it --name autogluon-tutorial-jupyter -p 127.0.0.1:8888:8888 --mount "type=bind,source=$($PWD.Path),target=/workspace" autogluon-tutorial
```

Open the local JupyterLab URL displayed in the terminal using the provided token. Keep the terminal open while working in JupyterLab.

The repository is mounted at `/workspace`, so notebook changes and model artifacts are saved to the local project folder.

### 5. Run the notebooks

Start with `autogluon.API.ipynb`, followed by `autogluon.example.ipynb`. Run the cells in order or select **Kernel → Restart Kernel and Run All Cells**. Review the outputs and complete the checkpoint questions as you progress through the tutorial.

Press `Ctrl+C` in the terminal and confirm shutdown when finished. The container will be removed, but local files and the Docker image will remain available.

## Notebook Walkthrough

### 1. AutoGluon API Introduction

The API notebook introduces the main methods used throughout the tutorial:

| API | Purpose |
|---|---|
| `TabularPredictor()` | Define the target, prediction task, evaluation metric, and save path. |
| `.fit()` | Train candidate models and construct an ensemble. |
| `.predict()` | Generate predictions for unseen observations. |
| `.evaluate()` | Calculate prediction performance on labeled data. |
| `.leaderboard()` | Compare individual models and ensembles. |
| `.feature_importance()` | Calculate permutation feature importance. |
| `TabularPredictor.load()` | Reload a saved predictor. |

The example uses synthetic nightly prices based on room type, borough, and minimum nights. It concludes with a model-reloading demonstration and checkpoint questions.

### 2. NYC Airbnb Hands-on Example

The second notebook applies the same workflow to real data through ten lessons:

1. Load and inspect the dataset.
2. Clean the data and create a reproducible train/test split.
3. Train an AutoGluon regression model.
4. Generate predictions and evaluate model performance.
5. Interpret permutation feature importance.
6. Compare AutoGluon with a Linear Regression baseline under equivalent input features.
7. Analyze mean and median prices by borough and room type.
8. Examine pricing patterns associated with amenities mentioned in listing titles.
9. Experiment with a different set of input features.
10. Review the methods, findings, and limitations.

## Modeling Approach

### Data Preparation

The prediction target is `price`, measured in US dollars per night. The tutorial retains listings with nightly prices between $15 and $1,000, availability of at least 52 days per year, and a non-missing `reviews_per_month` value.

Missing listing titles are filled with `No Name`. Identifiers, host names, and last-review dates are removed. The resulting dataset is split into 80% training data and 20% test data using a random seed of 42, with an explicit check that the two sets do not overlap.

### Model Training and Comparison

Three approaches are evaluated:

- **AutoGluon with listing titles:** Uses numerical, categorical, and text features.
- **AutoGluon without listing titles:** Removes the `name` column for a controlled comparison with Linear Regression.
- **Linear Regression:** Uses the same input columns as the controlled AutoGluon predictor. Its scikit-learn pipeline applies median imputation, Min-Max scaling, and one-hot encoding. Preprocessing is fitted on training data only.

All AutoGluon predictors use `presets="medium"` and `excluded_model_types=["NN_TORCH", "FASTAI"]`. The API demonstration has a 90-second training limit; each Airbnb predictor has a 300-second limit.

### Evaluation and Interpretation

| Metric | Description |
|---|---|
| MAE | Average absolute prediction error in dollars. Lower is better. |
| RMSE | Prediction error that places greater weight on larger mistakes. Lower is better. |
| R² | Performance relative to predicting the mean target value. Higher is better. |

AutoGluon reports MAE-based scores as negative values so that higher scores indicate better performance. The results tables use conventional positive MAE and RMSE values.

Use validation results to select models and make feature or hyperparameter changes. Reserve test data for final evaluation. For the feature-selection exercise, use a fixed validation split within the training data when comparing alternatives, rather than repeatedly selecting features based on test MAE.

Permutation feature importance measures how much predictive performance changes when individual feature values are shuffled. It does not establish causality, and correlated features can affect the rankings.

## Reproducibility and Model Dependencies

The environment includes LightGBM, CatBoost, XGBoost, Random Forest, and Extra Trees. PyTorch and FastAI are intentionally omitted to reduce dependencies, and their neural network model types are excluded from training. AutoGluon may still print PyTorch or CUDA availability warnings during hardware checks.

The Docker image was rebuilt without using cached layers, the main model dependencies were successfully imported, and both notebooks were rerun using the updated training configuration.

Model artifacts are saved locally under `AutogluonModels/`. Use a distinct save path for each new experiment to avoid overwriting earlier results. Restarting a notebook kernel does not delete saved predictors.

Although the train/test split uses a fixed random seed, exact model results are not guaranteed to be identical across runs. AutoGluon adjusts feature generation and model training based on available memory, CPU resources, and the specified time limit.

## Troubleshooting

| Issue | Solution |
|---|---|
| Dataset not found | Verify that `data/AB_NYC_2019.csv` exists relative to the project folder. |
| Port 8888 already in use | Replace `-p 127.0.0.1:8888:8888` with `-p 127.0.0.1:8889:8888` and open the corresponding host port. |
| Existing model path warning | Use a new predictor path if you need to preserve the previous model artifacts. |
| A candidate model is skipped | Inspect the training log for dependency, memory, or time-limit issues. |
| Dependencies changed | Rebuild the Docker image and launch a new container. |
| Insufficient memory or disk space | Free local resources or adjust Docker/WSL resource limits. |

## Limitations

- The dataset contains 2019 listings and does not represent current NYC Airbnb prices.
- The filtering criteria exclude some listings and limit the population to which the findings apply.
- Listing titles may mention nearby facilities or descriptive terms rather than actual property amenities.
- The time-constrained model comparisons depend on available hardware and candidate model completion.
- Feature importance and descriptive pricing differences should not be interpreted as causal relationships.

## Course Contribution

This tutorial was developed for MSML610 (Advanced Machine Learning) at the University of Maryland and adapted from my [Airbnb Price Prediction project](https://github.com/gabebekele/airbnb-price-predictor).

An earlier version of this tutorial was contributed to the course repository through [Pull Request #988](https://github.com/gpsaggese/gpsaggese.github.io/pull/988). This repository provides a standalone Docker environment for running the tutorial.

## References

- [AutoGluon Documentation](https://auto.gluon.ai/stable/)
- [AutoGluon Tabular Essentials](https://auto.gluon.ai/stable/tutorials/tabular/tabular-essentials.html)
- [New York City Airbnb Open Data](https://www.kaggle.com/datasets/dgomonov/new-york-city-airbnb-open-data)
