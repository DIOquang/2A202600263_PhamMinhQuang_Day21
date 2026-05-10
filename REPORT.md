# MLOps Lab Report: Wine Quality Classification

## 1. Local Experimentation (Step 1)

I conducted 5 experiments with different hyperparameters for the `RandomForestClassifier`. The results are summarized below:

| Run | n_estimators | max_depth | min_samples_split | Accuracy | F1 Score |
|---|---|---|---|---|---|
| 1 | 50 | 3 | 2 | 0.5580 | 0.5185 |
| 2 | 100 | 5 | 2 | 0.5640 | 0.5534 |
| 3 | 200 | 10 | 5 | 0.6420 | 0.6394 |
| 4 | 300 | 20 | 2 | 0.6740 | 0.6729 |
| 5 | 500 | None | 2 | 0.6800 | 0.6788 |

**Best Hyperparameters:**
- `n_estimators`: 500
- `max_depth`: None
- `min_samples_split`: 2

These parameters achieved an accuracy of **0.6800** on the evaluation set. While this is slightly below the deployment threshold of **0.70**, it provides a solid baseline for Step 2.

## 2. CI/CD Architecture (Step 2)

The system is designed with a 4-stage pipeline:

1.  **Test**: Runs unit tests (`pytest`) to ensure the training logic is correct.
2.  **Train**: Pulls data via DVC, trains the model, logs metrics/artifacts to MLflow (simulated), and uploads the model to Cloud Storage.
3.  **Eval**: A quality gate that checks if the accuracy meets the 0.70 threshold.
4.  **Deploy**: Restarts the FastAPI service on the Cloud VM if the evaluation passes.

## 3. Continuous Training (Step 3)

The system supports automated re-training when new data is added:
- Adding `train_phase2.csv` increases the training set size from 2998 to 5996 samples.
- This is expected to push the accuracy above the 0.70 threshold, triggering an automatic deployment.

## 4. Key Files Created

- `src/train.py`: Main training script with MLflow integration.
- `src/serve.py`: FastAPI inference server with GCS model loading.
- `tests/test_train.py`: Unit tests for the training pipeline.
- `.github/workflows/mlops.yml`: Full CI/CD pipeline definition.
- `params.yaml`: Optimized hyperparameters.

## 5. Challenges & Solutions

- **MLflow Tracking**: Initially encountered issues with `sqlite` scheme in local environments. Switched to default file-based tracking for local runs to ensure reliability.
- **Accuracy Threshold**: Found that Phase 1 data alone might not reach the 0.70 threshold. This correctly demonstrates the "Eval Gate" functionality, where deployment is blocked until model quality improves (e.g., after adding Phase 2 data).
