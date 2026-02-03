# Titanic Survival Prediction

A machine learning project for predicting passenger survival on the Titanic using Random Forest classification.

## Project Structure

```
.
├── data/
│   ├── raw/           # Raw data files
│   ├── processed/      # Processed data files
│   └── artifacts/     # Reference data and artifacts
├── notebooks/         # Jupyter notebooks for exploration
├── src/               # Source code
│   ├── app/           # Application interfaces
│   │   ├── api.py     # FastAPI REST API
│   │   └── streamlit_app.py  # Streamlit web interface
│   ├── data/          # Data utilities
│   │   ├── load.py    # Data loading
│   │   └── split.py   # Data splitting
│   ├── model.py       # Model creation and training
│   ├── evaluation.py  # Model evaluation
│   ├── train.py       # MLflow-integrated training script
│   ├── load_model.py  # Model loading utilities
│   ├── constants.py   # Project constants
│   └── main.py        # Main entry point
├── utils/             # Utility scripts
│   └── start_mlflow.py  # MLflow UI startup script
├── tests/             # Unit tests
│   ├── test_data.py   # Data loading tests
│   ├── test_model.py  # Model tests
│   └── test_training.py # Training tests
├── .github/
│   └── workflows/     # GitHub Actions CI/CD
├── Makefile           # Common tasks
├── Dockerfile         # Docker image definition
├── pyproject.toml     # Project dependencies
└── requirements.txt   # Python dependencies (alternative)
```

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd esilv-mlops-tp
```

2. Install dependencies using `uv`:
```bash
# Install uv if you don't have it
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install project dependencies
uv sync
```

3. Configure environment (optional):
```bash
cp example.env .env
# Edit .env with your configuration
```

## Usage

### Train the model with MLflow tracking

```bash
# Train with default parameters (20 trees, experiment name: titanic)
uv run python src/train.py

# Train with custom number of trees
uv run python src/train.py --n_trees 50

# Train with custom experiment name
uv run python src/train.py --experiment_name my_experiment
```

### Run the pipeline (without MLflow)

```bash
# Using Makefile (default: 20 trees)
make run

# Or directly with uv
uv run python src/main.py

# Or with standard python (after uv sync)
python src/main.py
```

### Start MLflow UI

```bash
# Start MLflow UI to view experiments and models
uv run python utils/start_mlflow.py

# Then open http://127.0.0.1:5000 in your browser
```

### Run Streamlit web interface

```bash
# Start Streamlit app for interactive predictions
uv run streamlit run src/app/streamlit_app.py

# Then open the URL shown in the terminal (usually http://localhost:8501)
```

### Run FastAPI server

```bash
# Start the REST API server
uv run uvicorn src.app.api:app --reload

# API will be available at http://127.0.0.1:8000
# View API docs at http://127.0.0.1:8000/docs
```

### Development tasks

```bash
# Format code (using black)
make format

# Lint code (using pylint)
make lint

# Check code (lint + format check)
make check

# Run tests
uv run pytest -v

# Run tests with coverage
uv run coverage run -m pytest tests/
uv run coverage report -m
```

## Features

- **Data preprocessing**: Automatic handling of missing values and feature encoding
- **Model training**: Random Forest classifier with configurable parameters
- **MLflow integration**: Experiment tracking, model versioning, and model registry
- **Model evaluation**: Comprehensive metrics including accuracy and confusion matrix
- **Multiple interfaces**:
  - **Streamlit app**: Interactive web interface for predictions
  - **FastAPI REST API**: RESTful API for model predictions
  - **Command-line interface**: Direct Python scripts for training and inference
- **Modular design**: Clean separation of data loading, splitting, modeling, and evaluation
- **Testing**: Unit tests with pytest and test coverage
- **CI/CD**: Automated testing and code quality checks with GitHub Actions
- **Docker support**: Containerized deployment with Dockerfile and Dev Containers

## GitHub Actions

This project uses GitHub Actions for continuous integration and deployment:

### Automated Workflows

1. **Tests** (`.github/workflows/tests.yml`)
   - Runs on: push and pull requests to `main` branch
   - Executes: pytest test suite
   - Python version: 3.10

2. **Code Quality** (`.github/workflows/codecheck.yml`)
   - Runs on: push and pull requests to `main` branch
   - Executes: ruff linting and formatting checks
   - Excludes: Jupyter notebooks (`*.ipynb`)

3. **Docker Build** (`.github/workflows/prod.yml`)
   - Runs on: push to `main` or `dev` branches
   - Executes: Builds and pushes Docker image to Docker Hub
   - Requires: `DOCKER_USERNAME` and `DOCKER_PASSWORD` secrets

### Viewing Workflow Status

Check the [Actions tab](https://github.com/alanliyue/esilv-mlops-tp/actions) in GitHub to see workflow runs and their status.

## Requirements

- Python >= 3.10, < 3.13
- `uv` package manager (recommended) or `pip`
- See `pyproject.toml` or `requirements.txt` for full dependency list

### Key Dependencies

- **MLflow** >= 2.0.0: Experiment tracking and model management
- **Streamlit** >= 1.0.0: Web interface for predictions
- **FastAPI** >= 0.128.0: REST API framework
- **scikit-learn** >= 1.7.2: Machine learning library
- **pandas** >= 2.3.3: Data manipulation
- **numpy** >= 2.2.6: Numerical computing

## License

This is an educational project for teaching purposes. The code is provided for learning and educational use only.
