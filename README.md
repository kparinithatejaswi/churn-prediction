# Ecommerce Churn Prediction

A local React/Vite and FastAPI workspace for exploring ecommerce churn, training one artificial neural network (ANN), and managing retention recommendations. The existing project and SQLite database are retained; database startup adds the new customer fields and dataset tables without deleting existing customer rows.

## Run locally (Windows PowerShell)

Backend, from `D:\Ecommerce-Churn-Prediction\backend`:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --reload --port 8001
```

The API is at `http://127.0.0.1:8001`; interactive API documentation is at `http://127.0.0.1:8001/docs`.

Frontend, in a second terminal from `D:\Ecommerce-Churn-Prediction\frontend`:

```powershell
npm install
npm run dev
```

Open `http://localhost:5173`. The frontend defaults to `http://127.0.0.1:8001/api`; set `VITE_API_URL` only when using a different API address.

## Capabilities

- Navigation for Dashboard, Customer Dataset, Churn Prediction, Risk Classification, ANN Performance, Explainable AI (SHAP), Retention Strategies, and Dataset Management.
- Customer CRUD and non-persisting what-if predictions.
- Batch CSV predictions use the same trained ANN and do not write uploaded rows to the saved customer dataset.
- Behavioral features include purchase recency, spend, order frequency, order value, cart abandonment, returns, visits, email engagement, loyalty points, satisfaction, and discount usage. Rates use decimal values from 0 to 1; monetary amounts are displayed as INR without converting imported values.
- Risk bands default to low below 40%, medium from 40%, and high from 70%. Users can change and persist those thresholds; this changes categories, not model probabilities.
- Dataset management previews and validates CSVs before import, reports observed labels and blank values, and supports export. Three deterministic synthetic CSVs (500, 750, and 1,000 records) can be downloaded or activated. Switching datasets saves the current records and recommendation statuses as a separate snapshot.
- Churn prediction uses only a scikit-learn `MLPClassifier` feed-forward ANN (32/16 ReLU hidden layers and a sigmoid binary output). Training uses stratified train, validation, and test splits, training-only class balancing, early stopping, and actual held-out accuracy, precision, recall, F1, ROC-AUC, log loss, confusion counts, training history, and timing.
- ANN training settings (test split, epoch limit, patience, and selected behavioral features) can be changed on the ANN Performance page or through `POST /api/models/train`. The target is the observed `churned` label.
- The fitted ANN and preprocessing pipeline are persisted under `backend/saved_models/ann/ann_pipeline.joblib`. The artifact is re-used only when the labeled dataset and training configuration match; otherwise the ANN is retrained. SQLite customer and dataset data are not replaced.
- Explainability uses deterministic model-agnostic permutation Shapley attributions for the trained ANN, with signed per-customer effects and global mean absolute effects. A local Q&A endpoint answers a limited set of questions from current customer/model data; it does not call an external language model.
- Retention action status is saved per customer and action.

The ANN requires at least 10 labeled customers and at least two examples from each churn class, plus enough rows to create stratified train, validation, and test splits. Until those conditions are met, prediction scores, risk classifications, model metrics, recommendations, and SHAP values are explicitly unavailable; the API does not substitute heuristic scores or explanations.

The batch prediction endpoint accepts a validated CSV at `POST /api/predictions/batch` and returns per-customer churn probability and risk category without persisting the uploaded rows.

Run backend tests from the backend folder with `.\.venv\Scripts\python.exe -m pytest -q`. Frontend checks are `npm run lint` and `npm run build`.

## Responsible use

Predictions and model attributions describe patterns in the available dataset, not causes or guaranteed outcomes. Validate data quality and holdout metrics, and use scores to support—not replace—human judgment and respectful customer outreach.
