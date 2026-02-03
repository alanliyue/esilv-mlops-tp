#!/usr/bin/env python3
"""
Starts MLflow UI using Flask development server (bypasses gunicorn issues on macOS).
"""
import os
from pathlib import Path
from mlflow.server import app

# Set up MLflow backend store
mlflow_dir = Path.home() / ".mlflow"
mlflow_dir.mkdir(exist_ok=True)
(mlflow_dir / "artifacts").mkdir(exist_ok=True)

os.environ["MLFLOW_BACKEND_STORE_URI"] = f"file://{mlflow_dir}"

print("Starting MLflow UI on http://127.0.0.1:5000")
print("Press Ctrl+C to stop the server\n")

# Start Flask development server
app.run(host="127.0.0.1", port=5000, debug=False)