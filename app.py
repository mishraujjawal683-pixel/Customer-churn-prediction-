from functools import lru_cache
from io import BytesIO, StringIO
import math
from typing import Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


app = FastAPI(title="Customer Churn Prediction")
FEATURES = ["tenure", "monthly_charges", "contract"]
CONTRACTS = {"Month-to-month", "One year", "Two year"}
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_BATCH_ROWS = 5000


class CustomerInput(BaseModel):
    tenure: int = Field(ge=0, le=72)
    monthly_charges: float = Field(ge=0, le=1000)
    contract: Literal["Month-to-month", "One year", "Two year"]


def create_data():
    return pd.DataFrame(
        {
            "tenure": [
                2, 5, 12, 24, 36, 48, 3, 18, 30, 60,
                7, 15, 42, 9, 55, 1, 28, 33, 6, 50,
            ],
            "monthly_charges": [
                90, 85, 70, 60, 55, 50, 95, 75, 65, 45,
                88, 72, 52, 92, 48, 99, 62, 58, 86, 47,
            ],
            "contract": [
                "Month-to-month", "Month-to-month", "Month-to-month",
                "One year", "One year", "Two year", "Month-to-month",
                "One year", "Two year", "Two year", "Month-to-month",
                "One year", "Two year", "Month-to-month", "Two year",
                "Month-to-month", "One year", "Two year",
                "Month-to-month", "Two year",
            ],
            "churn": [
                1, 1, 1, 0, 0, 0, 1, 0, 0, 0,
                1, 0, 0, 1, 0, 1, 0, 0, 1, 0,
            ],
        }
    )


@lru_cache(maxsize=1)
def get_model():
    data = create_data()
    features = data[FEATURES]
    target = data["churn"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.25, random_state=42, stratify=target
    )

    preprocessor = ColumnTransformer(
        [
            (
                "contract",
                OneHotEncoder(handle_unknown="ignore"),
                ["contract"],
            )
        ],
        remainder="passthrough",
    )
    model = Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=100, random_state=42, class_weight="balanced"
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    importances = model.named_steps["classifier"].feature_importances_
    feature_importance = sorted(
        [
            {
                "feature": name.replace("contract__", "").replace("remainder__", ""),
                "importance": float(importance),
            }
            for name, importance in zip(feature_names, importances)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    return {
        "model": model,
        "data": data,
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": matrix.tolist(),
        "feature_importance": feature_importance,
    }


@app.get("/", response_class=HTMLResponse)
def home():
    return HTMLResponse(
        """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Customer Churn Prediction</title>
  <style>
    :root { color-scheme: light; font-family: Inter, ui-sans-serif, system-ui, sans-serif; color: #172033; background: #f3f6fb; }
    * { box-sizing: border-box; }
    body { margin: 0; padding: 40px 18px; }
    main { max-width: 820px; margin: auto; }
    header { margin: 0 0 24px; }
    h1 { margin: 0 0 8px; font-size: clamp(1.8rem, 5vw, 2.5rem); }
    p { color: #5c667a; line-height: 1.55; }
    .card { background: white; border: 1px solid #e1e7f0; border-radius: 16px; padding: 24px; margin: 16px 0; box-shadow: 0 8px 26px #2030500a; }
    label { display: block; font-weight: 650; margin: 16px 0 8px; }
    input, select { width: 100%; padding: 11px 12px; border: 1px solid #ccd4e0; border-radius: 8px; font: inherit; background: white; }
    button { border: 0; border-radius: 9px; background: #4f46e5; color: white; padding: 12px 18px; font: inherit; font-weight: 700; cursor: pointer; }
    button:hover { background: #4338ca; }
    button:disabled { opacity: .65; cursor: wait; }
    .result { margin-top: 20px; padding: 16px; border-radius: 10px; background: #f7f8fc; }
    .result strong { font-size: 1.4rem; }
    .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
    .metric { padding: 14px; background: #f7f8fc; border-radius: 10px; }
    .metric strong { display: block; font-size: 1.25rem; margin-top: 6px; }
    .muted { font-size: .9rem; }
    .table-wrap { overflow: auto; max-height: 300px; margin-top: 12px; }
    table { border-collapse: collapse; width: 100%; font-size: .9rem; }
    th, td { padding: 8px; border-bottom: 1px solid #e8ebf2; text-align: left; }
    th:last-child, td:last-child { text-align: right; }
    .bar { height: 8px; background: #e6e8f4; border-radius: 8px; overflow: hidden; min-width: 80px; }
    .bar span { display: block; height: 100%; background: #4f46e5; }
    .error { color: #b42318; }
    .batch-results { margin-top: 16px; }
    .download { display: inline-block; margin: 8px 0; color: #4338ca; font-weight: 700; }
    @media (max-width: 560px) { body { padding: 24px 12px; } .card { padding: 18px; } .metrics { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
<main>
  <header>
    <h1>Customer Churn Prediction</h1>
    <p>Explore how tenure, monthly charges, and contract type relate to customer churn.</p>
  </header>
  <section class="card">
    <h2>Predict a Customer</h2>
    <form id="prediction-form">
      <label for="tenure">Customer tenure (months)</label>
      <input id="tenure" name="tenure" type="number" min="0" max="72" step="1" value="6" required>
      <label for="monthly_charges">Monthly charges</label>
      <input id="monthly_charges" name="monthly_charges" type="number" min="0" max="1000" step="0.01" value="80" required>
      <label for="contract">Contract type</label>
      <select id="contract" name="contract">
        <option>Month-to-month</option>
        <option>One year</option>
        <option>Two year</option>
      </select>
      <p><button id="submit" type="submit">Predict Churn</button></p>
    </form>
    <div id="result" aria-live="polite"></div>
  </section>
  <section class="card">
    <h2>Batch Predictions</h2>
    <p>Upload a CSV with <code>tenure</code>, <code>monthly_charges</code>, and <code>contract</code> columns. Maximum 5,000 customers per file.</p>
    <p class="muted">Contract values: Month-to-month, One year, or Two year.</p>
    <form id="batch-form">
      <label for="csv-file">Customer CSV file</label>
      <input id="csv-file" name="file" type="file" accept=".csv,text/csv" required>
      <p><button id="batch-submit" type="submit">Predict CSV</button></p>
    </form>
    <div id="batch-result" aria-live="polite"></div>
  </section>
  <section class="card">
    <h2>Model Evaluation</h2>
    <p id="records" class="muted">Loading model evaluation…</p>
    <div class="metrics">
      <div class="metric">Test accuracy<strong id="accuracy">—</strong></div>
      <div class="metric">Churn precision<strong id="precision">—</strong></div>
      <div class="metric">Churn recall<strong id="recall">—</strong></div>
    </div>
    <h3>Confusion Matrix</h3>
    <p id="matrix" class="muted">Loading…</p>
    <h3>Feature Importance</h3>
    <div id="importance" class="table-wrap">Loading…</div>
    <p class="muted">This score uses a tiny synthetic dataset and is not a reliable estimate of real-world performance.</p>
    <details>
      <summary>View sample customer data</summary>
      <div id="dataset" class="table-wrap"></div>
    </details>
  </section>
</main>
<script>
  const form = document.querySelector("#prediction-form");
  const button = document.querySelector("#submit");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    button.disabled = true;
    document.querySelector("#result").textContent = "Calculating…";
    try {
      const values = Object.fromEntries(new FormData(form));
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          tenure: Number(values.tenure),
          monthly_charges: Number(values.monthly_charges),
          contract: values.contract
        })
      });
      const batchForm = document.querySelector("#batch-form");
      const batchButton = document.querySelector("#batch-submit");
      batchForm.addEventListener("submit", async (event) => {
        event.preventDefault();
        batchButton.disabled = true;
        const result = document.querySelector("#batch-result");
        result.textContent = "Processing customers…";
        try {
          const response = await fetch("/api/predict-batch", {
            method: "POST",
            body: new FormData(batchForm)
          });
          if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || "Batch prediction failed.");
          }
          const blob = await response.blob();
          const url = URL.createObjectURL(blob);
          const link = document.createElement("a");
          link.className = "download";
          link.href = url;
          link.download = "customer-churn-predictions.csv";
          link.textContent = "Download prediction results (CSV)";
          const message = document.createElement("p");
          message.textContent = "Predictions are ready.";
          result.replaceChildren(message, link);
          link.addEventListener("click", () => {
            window.setTimeout(() => URL.revokeObjectURL(url), 1000);
          }, { once: true });
        } catch (error) {
          const message = document.createElement("p");
          message.className = "error";
          message.textContent = error.message;
          result.replaceChildren(message);
        } finally {
          batchButton.disabled = false;
        }
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Prediction failed.");
      const result = document.createElement("div");
      result.className = "result";
      const heading = document.createElement("strong");
      heading.textContent = `Estimated churn probability: ${(data.churn_probability * 100).toFixed(1)}%`;
      const outcome = document.createElement("p");
      outcome.textContent = data.will_churn
        ? "The model predicts that this customer may churn."
        : "The model predicts that this customer may stay.";
      result.append(heading, outcome);
      document.querySelector("#result").replaceChildren(result);
    } catch (error) {
      const message = document.createElement("p");
      message.className = "error";
      message.textContent = error.message;
      document.querySelector("#result").replaceChildren(message);
    } finally {
      button.disabled = false;
    }
  });
  async function loadMetrics() {
    const response = await fetch("/api/metrics");
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Could not load evaluation.");
    document.querySelector("#records").textContent = `Evaluation uses a held-out test split from ${data.total_rows} synthetic sample records.`;
    document.querySelector("#accuracy").textContent = `${(data.accuracy * 100).toFixed(0)}%`;
    document.querySelector("#precision").textContent = `${(data.precision * 100).toFixed(0)}%`;
    document.querySelector("#recall").textContent = `${(data.recall * 100).toFixed(0)}%`;
    const matrix = data.confusion_matrix;
    document.querySelector("#matrix").textContent =
      `Actual stay → predicted stay: ${matrix[0][0]} · Actual stay → predicted churn: ${matrix[0][1]} · Actual churn → predicted stay: ${matrix[1][0]} · Actual churn → predicted churn: ${matrix[1][1]}`;
    const table = document.createElement("table");
    for (const item of data.feature_importance) {
      const row = table.insertRow();
      const name = row.insertCell();
      name.textContent = item.feature;
      const value = row.insertCell();
      value.textContent = `${(item.importance * 100).toFixed(1)}%`;
      const barCell = row.insertCell();
      const bar = document.createElement("div");
      bar.className = "bar";
      const fill = document.createElement("span");
      fill.style.width = `${item.importance * 100}%`;
      bar.append(fill);
      barCell.append(bar);
    }
    document.querySelector("#importance").replaceChildren(table);
  }
  async function loadDataset() {
    const response = await fetch("/api/data");
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Could not load sample data.");
    const table = document.createElement("table");
    const header = table.createTHead().insertRow();
    for (const column of data.columns) {
      const cell = document.createElement("th");
      cell.textContent = column;
      header.append(cell);
    }
    const body = table.createTBody();
    for (const record of data.rows) {
      const row = body.insertRow();
      for (const value of record) {
        const cell = row.insertCell();
        cell.textContent = value;
      }
    }
    document.querySelector("#dataset").replaceChildren(table);
  }
  loadMetrics().catch((error) => { document.querySelector("#records").textContent = error.message; });
  loadDataset().catch((error) => { document.querySelector("#dataset").textContent = error.message; });
</script>
</body>
</html>
"""
    )


@app.post("/api/predict")
def predict(customer: CustomerInput):
    model = get_model()["model"]
    customer_data = pd.DataFrame([customer.model_dump()], columns=FEATURES)
    classifier = model.named_steps["classifier"]
    probabilities = model.predict_proba(customer_data)[0]
    churn_index = list(classifier.classes_).index(1)
    probability = float(probabilities[churn_index])
    return {
        "will_churn": bool(model.predict(customer_data)[0]),
        "churn_probability": probability,
    }


@app.post("/api/predict-batch")
async def predict_batch(file: UploadFile = File(...)):
    if file.filename and not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a .csv file.")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV must be 2 MB or smaller.")
    if not content:
        raise HTTPException(status_code=400, detail="CSV file is empty.")

    try:
        customers = pd.read_csv(BytesIO(content))
    except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
        raise HTTPException(status_code=400, detail="Could not read the CSV file.") from error

    missing_columns = [column for column in FEATURES if column not in customers.columns]
    if missing_columns:
        raise HTTPException(
            status_code=400,
            detail=f"CSV is missing required columns: {', '.join(missing_columns)}.",
        )
    if customers.empty:
        raise HTTPException(status_code=400, detail="CSV has no customer rows.")
    if len(customers) > MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=400,
            detail=f"CSV can contain at most {MAX_BATCH_ROWS} customer rows.",
        )

    records = customers[FEATURES].copy()
    records["tenure"] = pd.to_numeric(records["tenure"], errors="coerce")
    records["monthly_charges"] = pd.to_numeric(
        records["monthly_charges"], errors="coerce"
    )
    invalid_tenure = (
        records["tenure"].isna()
        | ~records["tenure"].between(0, 72)
        | (records["tenure"] % 1 != 0)
    )
    invalid_charges = (
        records["monthly_charges"].isna()
        | ~records["monthly_charges"].between(0, 1000)
        | ~records["monthly_charges"].map(math.isfinite)
    )
    invalid_contract = ~records["contract"].isin(CONTRACTS)
    invalid_rows = invalid_tenure | invalid_charges | invalid_contract
    if invalid_rows.any():
        rows = (invalid_rows[invalid_rows].index + 2).tolist()[:10]
        raise HTTPException(
            status_code=400,
            detail=f"Invalid customer data on CSV row(s): {', '.join(map(str, rows))}. "
            "Check ranges and contract values.",
        )

    records["tenure"] = records["tenure"].astype(int)
    prediction_model = get_model()["model"]
    classifier = prediction_model.named_steps["classifier"]
    probabilities = prediction_model.predict_proba(records)[
        :, list(classifier.classes_).index(1)
    ]
    predictions = prediction_model.predict(records)
    output = records.copy()
    output["predicted_churn"] = ["Yes" if prediction else "No" for prediction in predictions]
    output["churn_probability"] = [round(float(probability), 4) for probability in probabilities]
    csv_content = output.to_csv(index=False)
    return Response(
        content=csv_content,
        media_type="text/csv",
        headers={
            "Content-Disposition": 'attachment; filename="customer-churn-predictions.csv"'
        },
    )


@app.get("/api/metrics")
def metrics():
    result = get_model()
    return {
        "total_rows": len(result["data"]),
        "accuracy": result["accuracy"],
        "precision": result["precision"],
        "recall": result["recall"],
        "confusion_matrix": result["confusion_matrix"],
        "feature_importance": result["feature_importance"],
    }


@app.get("/api/data")
def dataset():
    data = get_model()["data"]
    return {"columns": data.columns.tolist(), "rows": data.values.tolist()}
