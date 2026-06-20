# Iris Classifier API

A trained scikit-learn model (RandomForest, Iris dataset) wrapped in a FastAPI
service and containerized with Docker. Demonstrates the standard "model → API
→ container" deployment pattern, swappable for any other trained model.

## Project structure

```
model-api/
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app + endpoints
│   ├── schemas.py        # Pydantic request/response models
│   └── model.joblib      # Pre-trained model artifact (committed to repo)
├── train_model.py        # Script used to train & save the model
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── sample_requests.md     # Example curl/Python requests & responses
└── README.md
```

## Endpoints

| Method | Path        | Description                          |
|--------|-------------|---------------------------------------|
| GET    | `/`         | Service info                          |
| GET    | `/health`   | Liveness + model-loaded check         |
| POST   | `/predict`  | Run inference on one or more samples  |
| GET    | `/docs`     | Auto-generated Swagger UI (FastAPI)   |

### `POST /predict`

Request body:
```json
{
  "instances": [
    {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
  ]
}
```

Response:
```json
{
  "predictions": [
    {
      "predicted_class": "setosa",
      "predicted_class_index": 0,
      "probabilities": {"setosa": 1.0, "versicolor": 0.0, "virginica": 0.0}
    }
  ]
}
```

See `sample_requests.md` for more examples (batch requests, error cases, Python client).

## Run locally — without Docker

```bash
# 1. Create a virtual environment (optional but recommended)
python3 -m venv venv
source venv/bin/activate    # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Re)train the model — only needed if app/model.joblib is missing
python3 train_model.py

# 4. Start the API
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Visit `http://localhost:8000/docs` for interactive Swagger docs, or test with curl:

```bash
curl http://localhost:8000/health
```

## Run locally — with Docker

```bash
# 1. Build the image
docker build -t iris-classifier-api .

# 2. Run the container
docker run -d -p 8000:8000 --name iris-api iris-classifier-api

# 3. Test it
curl http://localhost:8000/health

# 4. View logs
docker logs -f iris-api

# 5. Stop & remove
docker stop iris-api && docker rm iris-api
```

The model artifact (`app/model.joblib`) is trained once and committed to the
repo, so the container doesn't need to retrain on every build/start — it just
loads the existing artifact at startup. If you change `train_model.py`, rerun
it locally to refresh `model.joblib` before rebuilding the image.

## Swapping in your own model

1. Replace `train_model.py` with your own training logic, saving whatever
   artifact your model needs (`joblib.dump(...)` works for any scikit-learn
   estimator; use the equivalent serialization for PyTorch/TensorFlow/XGBoost).
2. Update `app/schemas.py` to match your model's actual input features and
   output format.
3. Update the inference logic in `app/main.py`'s `/predict` handler.
4. Update `requirements.txt` with any new dependencies (e.g. `torch`, `xgboost`).
5. Rebuild the Docker image.

## Notes on production hardening (not included here, but worth knowing)

- Add authentication (API key / OAuth) before exposing publicly.
- Pin a non-`latest` base image digest for reproducible builds.
- Add request size limits and rate limiting.
- Use a process manager like `gunicorn -k uvicorn.workers.UvicornWorker` for
  multi-worker concurrency in production.
- Add structured logging / metrics (e.g. Prometheus) and proper monitoring.
- Store model artifacts in object storage (S3/GCS) rather than the image
  itself for large models, and load at startup.
