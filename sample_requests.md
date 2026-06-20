# Sample Requests

## 1. Health check

```bash
curl -s http://localhost:8000/health
```

Response:
```json
{
  "status": "ok",
  "model_loaded": true
}
```

## 2. Root / service info

```bash
curl -s http://localhost:8000/
```

Response:
```json
{
  "service": "Iris Classifier API",
  "docs": "/docs",
  "health": "/health",
  "predict_endpoint": "/predict"
}
```

## 3. Predict — single sample

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "instances": [
      {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
    ]
  }'
```

Response:
```json
{
  "predictions": [
    {
      "predicted_class": "setosa",
      "predicted_class_index": 0,
      "probabilities": {
        "setosa": 1.0,
        "versicolor": 0.0,
        "virginica": 0.0
      }
    }
  ]
}
```

## 4. Predict — batch (multiple samples in one request)

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "instances": [
      {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
      {"sepal_length": 6.7, "sepal_width": 3.1, "petal_length": 4.7, "petal_width": 1.5},
      {"sepal_length": 7.2, "sepal_width": 3.6, "petal_length": 6.1, "petal_width": 2.5}
    ]
  }'
```

Response:
```json
{
  "predictions": [
    {
      "predicted_class": "setosa",
      "predicted_class_index": 0,
      "probabilities": {"setosa": 1.0, "versicolor": 0.0, "virginica": 0.0}
    },
    {
      "predicted_class": "versicolor",
      "predicted_class_index": 1,
      "probabilities": {"setosa": 0.0, "versicolor": 1.0, "virginica": 0.0}
    },
    {
      "predicted_class": "virginica",
      "predicted_class_index": 2,
      "probabilities": {"setosa": 0.0, "versicolor": 0.0, "virginica": 1.0}
    }
  ]
}
```

## 5. Error case — missing field

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"instances": [{"sepal_length": 5.1, "sepal_width": 3.5}]}'
```

Response (422 Unprocessable Entity — FastAPI's automatic validation):
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": ["body", "instances", 0, "petal_length"],
      "msg": "Field required"
    }
  ]
}
```

## Python equivalent (using `requests`)

```python
import requests

resp = requests.post(
    "http://localhost:8000/predict",
    json={
        "instances": [
            {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
        ]
    },
)
print(resp.status_code)
print(resp.json())
```
