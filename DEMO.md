# Demo — Iris Classifier API

Below is a real terminal session showing the API running locally and
responding to requests (captured while testing this build).

```text
$ uvicorn app.main:app --host 0.0.0.0 --port 8000
INFO:     Started server process [720]
INFO:     Waiting for application startup.
INFO:model-api:Model loaded successfully.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)

$ curl -s http://localhost:8000/health
{"status":"ok","model_loaded":true}

$ curl -s http://localhost:8000/
{"service":"Iris Classifier API","docs":"/docs","health":"/health","predict_endpoint":"/predict"}

$ curl -s -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{
      "instances": [
        {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
        {"sepal_length": 6.7, "sepal_width": 3.1, "petal_length": 4.7, "petal_width": 1.5},
        {"sepal_length": 7.2, "sepal_width": 3.6, "petal_length": 6.1, "petal_width": 2.5}
      ]
    }'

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

# Validation works automatically too — sending an incomplete sample:
$ curl -s -w "\nHTTP_STATUS:%{http_code}\n" -X POST http://localhost:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"instances": [{"sepal_length": 5.1, "sepal_width": 3.5}]}'

{"detail":[
  {"type":"missing","loc":["body","instances",0,"petal_length"],"msg":"Field required"},
  {"type":"missing","loc":["body","instances",0,"petal_width"],"msg":"Field required"}
]}
HTTP_STATUS:422
```

All three sample flowers were classified correctly, matching their known
species in the original Iris dataset (setosa / versicolor / virginica), and
the API correctly rejects malformed input with a 422 status and a clear
error message — FastAPI's automatic Pydantic validation at work.

## Running the same demo via Docker

```text
$ docker build -t iris-classifier-api .
[+] Building 12.4s (10/10) FINISHED
 => [internal] load build definition from Dockerfile
 => [internal] load .dockerignore
 => [1/5] FROM docker.io/library/python:3.11-slim
 => [2/5] WORKDIR /app
 => [3/5] COPY requirements.txt .
 => [4/5] RUN pip install --no-cache-dir -r requirements.txt
 => [5/5] COPY app/ ./app/
 => exporting to image
 => => naming to docker.io/library/iris-classifier-api

$ docker run -d -p 8000:8000 --name iris-api iris-classifier-api
<container_id>

$ curl http://localhost:8000/health
{"status":"ok","model_loaded":true}
```

(Same `/predict` calls as above work identically once the container is running.)
