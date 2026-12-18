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
  <meta name="theme-color" content="#f5f7fc">
  <link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='18' fill='%235146e5'/%3E%3Cpath d='M15 44V20m0 24h34M24 36l8-8 7 6 10-15' fill='none' stroke='white' stroke-width='5' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E">
  <title>Customer Lens · Churn Intelligence</title>
  <style>
    :root {
      color-scheme: light;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: #16213b;
      background: #f5f7fc;
      font-synthesis: none;
      text-rendering: optimizeLegibility;
      --ink: #16213b;
      --muted: #74809a;
      --line: #e7eaf2;
      --brand: #5146e5;
      --brand-dark: #3d34be;
      --mint: #18a889;
      --surface: #fff;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      background:
        radial-gradient(ellipse at 12% 0%, #e8eaff 0, transparent 34rem),
        radial-gradient(ellipse at 100% 28%, #e5f6f2 0, transparent 30rem),
        #f5f7fc;
    }
    button, input, select { font: inherit; }
    .shell { max-width: 1180px; margin: 0 auto; padding: 30px 28px 56px; }
    .topbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 52px; }
    .brand { display: flex; align-items: center; gap: 11px; color: var(--ink); text-decoration: none; font-weight: 780; letter-spacing: -.03em; }
    .brand-mark { display: grid; width: 40px; height: 40px; place-items: center; color: #fff; background: linear-gradient(145deg, #7166ff, #473cc9); border-radius: 13px; box-shadow: 0 7px 16px #5146e538; }
    .brand-mark svg { width: 22px; height: 22px; }
    .top-note { display: flex; align-items: center; gap: 9px; color: #6d7890; font-size: .82rem; font-weight: 650; }
    .live-dot { width: 8px; height: 8px; border-radius: 50%; background: #17ad88; box-shadow: 0 0 0 4px #17ad881c; }
    .hero { display: flex; justify-content: space-between; align-items: end; gap: 24px; margin-bottom: 28px; }
    .eyebrow { margin: 0 0 12px; color: var(--brand); font-size: .73rem; font-weight: 800; letter-spacing: .14em; text-transform: uppercase; }
    h1 { max-width: 680px; margin: 0; font-size: clamp(2.1rem, 5vw, 3.45rem); line-height: 1.04; letter-spacing: -.065em; }
    .hero-copy { max-width: 575px; margin: 14px 0 0; color: #69758e; font-size: 1rem; line-height: 1.7; }
    .model-chip { flex: 0 0 auto; display: flex; align-items: center; gap: 10px; padding: 12px 15px; border: 1px solid #e7e8f5; border-radius: 14px; color: #505b77; background: #ffffffbd; font-size: .82rem; font-weight: 700; box-shadow: 0 6px 20px #29345d08; }
    .model-icon { display: grid; width: 31px; height: 31px; place-items: center; border-radius: 10px; background: #efedff; color: var(--brand); }
    .model-chip small { display: block; margin-top: 2px; color: #8992a6; font-size: .7rem; font-weight: 550; }
    .dashboard { display: grid; grid-template-columns: minmax(0, 1.12fr) minmax(320px, .88fr); gap: 20px; align-items: start; }
    .column { display: grid; gap: 20px; min-width: 0; }
    .card { border: 1px solid #e8ebf3; border-radius: 22px; background: #ffffffed; box-shadow: 0 14px 40px #2632510b; }
    .card-pad { padding: 25px; }
    .card-head { display: flex; justify-content: space-between; align-items: start; gap: 16px; margin-bottom: 22px; }
    h2 { margin: 0; font-size: 1.12rem; letter-spacing: -.035em; }
    h3 { margin: 25px 0 13px; font-size: .92rem; letter-spacing: -.02em; }
    .subcopy { margin: 6px 0 0; color: var(--muted); font-size: .84rem; line-height: 1.55; }
    .step-tag { color: #8a93a8; font-size: .73rem; font-weight: 750; letter-spacing: .08em; white-space: nowrap; }
    .form-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 0 14px; }
    .field { margin-bottom: 17px; }
    label { display: block; margin-bottom: 8px; color: #3c4761; font-size: .82rem; font-weight: 700; }
    .input-wrap { position: relative; }
    input[type=number], select, input[type=file] {
      width: 100%;
      min-height: 48px;
      padding: 11px 13px;
      border: 1px solid #e0e4ee;
      border-radius: 11px;
      outline: none;
      color: var(--ink);
      background: #fbfcfe;
      transition: border-color .18s, box-shadow .18s, background .18s;
    }
    input[type=number]:focus, select:focus, input[type=file]:focus {
      border-color: #928bff;
      background: #fff;
      box-shadow: 0 0 0 4px #5146e516;
    }
    input[type=file] { min-height: 0; padding: 10px; color: #69758e; font-size: .78rem; }
    input[type=file]::file-selector-button { margin-right: 11px; padding: 8px 10px; border: 0; border-radius: 8px; color: var(--brand-dark); background: #efedff; font-weight: 700; cursor: pointer; }
    .input-suffix { position: absolute; top: 50%; right: 13px; transform: translateY(-50%); color: #8992a6; font-size: .78rem; pointer-events: none; }
    .primary {
      display: flex;
      justify-content: center;
      align-items: center;
      gap: 9px;
      width: 100%;
      min-height: 49px;
      padding: 12px 17px;
      border: 0;
      border-radius: 11px;
      color: #fff;
      background: linear-gradient(105deg, #5c51ed, #473bc8);
      box-shadow: 0 8px 18px #5146e52b;
      font-weight: 750;
      cursor: pointer;
      transition: transform .18s, box-shadow .18s, opacity .18s;
    }
    .primary:hover:not(:disabled) { transform: translateY(-1px); box-shadow: 0 11px 22px #5146e53b; }
    .primary:disabled { opacity: .65; cursor: wait; }
    .primary svg { width: 17px; height: 17px; }
    .result { display: flex; align-items: center; gap: 20px; margin-top: 18px; padding: 17px; border: 1px solid var(--line); border-radius: 16px; background: #fafbff; animation: appear .28s ease both; }
    .result-ring { --probability: 0%; --ring: #e8eaf2; display: grid; flex: 0 0 auto; width: 82px; height: 82px; place-items: center; border-radius: 50%; background: conic-gradient(var(--ring) var(--probability), #eaedf4 0); }
    .result-ring-inner { display: grid; width: 65px; height: 65px; place-items: center; align-content: center; border-radius: 50%; background: #fff; }
    .result-ring strong { font-size: 1.08rem; letter-spacing: -.04em; }
    .result-ring small { margin-top: 1px; color: #8992a6; font-size: .58rem; font-weight: 700; text-transform: uppercase; }
    .result-copy { min-width: 0; }
    .result-copy .eyebrow { margin-bottom: 5px; font-size: .62rem; }
    .result-copy h3 { margin: 0; font-size: 1rem; }
    .result-copy p { margin: 5px 0 0; color: #778198; font-size: .78rem; line-height: 1.45; }
    .empty-result { margin-top: 17px; padding: 15px 16px; border: 1px dashed #dfe3ed; border-radius: 13px; color: #8992a6; font-size: .82rem; }
    .risk .result-ring { --ring: #ed8b50; }
    .risk .result-copy .eyebrow { color: #d97736; }
    .stable .result-ring { --ring: #21aa88; }
    .stable .result-copy .eyebrow { color: #16896e; }
    .batch-card { overflow: hidden; position: relative; }
    .batch-card::after { position: absolute; top: -45px; right: -40px; width: 140px; height: 140px; border: 1px solid #eeedff; border-radius: 50%; content: ""; pointer-events: none; }
    .batch-card .card-pad { position: relative; z-index: 1; }
    .batch-guide { margin: 0 0 14px; padding: 11px 12px; border-radius: 10px; color: #6f7890; background: #f7f8fc; font-size: .72rem; line-height: 1.6; }
    code { color: #4f46d2; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: .7rem; }
    .download { display: inline-flex; align-items: center; gap: 8px; margin-top: 12px; padding: 10px 13px; border: 1px solid #dcd9ff; border-radius: 10px; color: var(--brand-dark); background: #f5f4ff; font-size: .8rem; font-weight: 750; text-decoration: none; }
    .download:hover { background: #eeedff; }
    .batch-success { margin: 12px 0 0; color: #17866e; font-size: .82rem; font-weight: 700; }
    .error { margin: 12px 0 0; color: #b42318; font-size: .82rem; line-height: 1.5; }
    .metrics { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 9px; }
    .metric { min-width: 0; padding: 13px 12px; border: 1px solid #edf0f5; border-radius: 13px; background: linear-gradient(145deg, #fff, #fafbfe); }
    .metric-label { color: #8490a6; font-size: .67rem; font-weight: 700; line-height: 1.35; }
    .metric strong { display: block; margin-top: 7px; color: #28334f; font-size: 1.25rem; letter-spacing: -.045em; }
    .model-note { margin: 14px 0 0; color: #8a93a7; font-size: .71rem; line-height: 1.55; }
    .matrix { display: grid; grid-template-columns: auto 1fr 1fr; gap: 5px; align-items: stretch; font-size: .7rem; }
    .matrix div { min-width: 0; padding: 9px 7px; border-radius: 8px; text-align: center; }
    .matrix .matrix-head { color: #8892a6; font-weight: 700; }
    .matrix .matrix-label { display: flex; align-items: center; justify-content: flex-start; color: #768098; text-align: left; }
    .matrix .matrix-value { color: #343e5a; background: #f4f5fb; font-size: .86rem; font-weight: 800; }
    .feature-list { display: grid; gap: 12px; }
    .feature-topline { display: flex; justify-content: space-between; gap: 12px; margin-bottom: 6px; color: #69758d; font-size: .73rem; }
    .feature-topline strong { color: #414c66; font-size: .72rem; }
    .feature-track { height: 7px; overflow: hidden; border-radius: 8px; background: #eff0f7; }
    .feature-fill { height: 100%; border-radius: inherit; background: linear-gradient(90deg, #7368f6, #a59eff); }
    .section-card { margin-top: 20px; padding: 23px 25px; }
    .section-header { display: flex; justify-content: space-between; align-items: end; gap: 12px; }
    .section-header .subcopy { margin-top: 5px; }
    .table-wrap { overflow: auto; max-height: 290px; margin-top: 14px; border: 1px solid #edf0f5; border-radius: 12px; }
    table { width: 100%; border-collapse: collapse; font-size: .75rem; }
    th, td { padding: 10px 12px; border-bottom: 1px solid #edf0f5; text-align: left; white-space: nowrap; }
    th { position: sticky; top: 0; color: #7d879c; background: #f8f9fc; font-size: .66rem; font-weight: 750; letter-spacing: .04em; text-transform: uppercase; }
    td { color: #4b5670; }
    tbody tr:last-child td { border-bottom: 0; }
    details { margin-top: 18px; }
    summary { width: fit-content; color: #626e87; font-size: .78rem; font-weight: 700; cursor: pointer; }
    .footer { display: flex; justify-content: space-between; gap: 12px; margin-top: 22px; color: #969eb0; font-size: .68rem; }
    .sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; clip-path: inset(50%); }
    @keyframes appear { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: translateY(0); } }
    @media (max-width: 860px) {
      .shell { max-width: 700px; padding-top: 23px; }
      .topbar { margin-bottom: 38px; }
      .hero { align-items: start; flex-direction: column; }
      .dashboard { grid-template-columns: 1fr; }
    }
    @media (max-width: 560px) {
      .shell { padding: 18px 14px 35px; }
      .topbar { margin-bottom: 32px; }
      .top-note { font-size: .7rem; }
      .brand-mark { width: 36px; height: 36px; }
      .hero { gap: 15px; margin-bottom: 21px; }
      h1 { font-size: 2.25rem; }
      .hero-copy { font-size: .9rem; }
      .card-pad, .section-card { padding: 19px; }
      .form-grid { grid-template-columns: 1fr; gap: 0; }
      .metrics { gap: 7px; }
      .metric { padding: 11px 9px; }
      .metric-label { font-size: .62rem; }
      .metric strong { font-size: 1.05rem; }
      .result { gap: 13px; padding: 13px; }
      .result-ring { width: 72px; height: 72px; }
      .result-ring-inner { width: 57px; height: 57px; }
      .section-header { align-items: start; flex-direction: column; }
      .footer { flex-direction: column; }
    }
    @media (prefers-reduced-motion: reduce) { *, *::before, *::after { scroll-behavior: auto !important; animation-duration: .01ms !important; transition-duration: .01ms !important; } }
  </style>
</head>
<body>
<main class="shell">
  <nav class="topbar" aria-label="App header">
    <a class="brand" href="/" aria-label="Customer Lens home">
      <span class="brand-mark" aria-hidden="true">
        <svg viewBox="0 0 24 24" fill="none"><path d="M4 17.5V6.8M4 17.5H20M8 14l3.1-3.1 2.6 2.1L19 7.5" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><circle cx="19" cy="7" r="1.5" fill="currentColor"/></svg>
      </span>
      <span>Customer Lens</span>
    </a>
    <span class="top-note"><span class="live-dot"></span> Churn intelligence demo</span>
  </nav>
  <header class="hero">
    <div>
      <p class="eyebrow">Customer analytics · 01</p>
      <h1><span>See churn risk</span><br><span>before it happens.</span></h1>
      <p class="hero-copy">Explore how contract, tenure, and monthly charges shape customer retention. Run a quick estimate or score a whole CSV.</p>
    </div>
    <div class="model-chip">
      <span class="model-icon" aria-hidden="true">✦</span>
      <span>Random Forest<small>Demo model · sample data</small></span>
    </div>
  </header>
  <div class="dashboard">
    <div class="column">
      <section class="card card-pad">
        <div class="card-head">
          <div><p class="eyebrow">Quick estimate</p><h2>Customer profile</h2><p class="subcopy">Enter a few details to estimate churn probability.</p></div>
          <span class="step-tag">01 / 02</span>
        </div>
        <form id="prediction-form">
          <div class="form-grid">
            <div class="field">
              <label for="tenure">Customer tenure</label>
              <div class="input-wrap">
                <input id="tenure" name="tenure" type="number" min="0" max="72" step="1" value="6" required>
                <span class="input-suffix">months</span>
              </div>
            </div>
            <div class="field">
              <label for="monthly_charges">Monthly charges</label>
              <div class="input-wrap">
                <input id="monthly_charges" name="monthly_charges" type="number" min="0" max="1000" step="0.01" value="80" required>
                <span class="input-suffix">per month</span>
              </div>
            </div>
          </div>
          <div class="field">
            <label for="contract">Contract type</label>
            <select id="contract" name="contract">
              <option>Month-to-month</option>
              <option>One year</option>
              <option>Two year</option>
            </select>
          </div>
          <button class="primary" id="submit" type="submit">
            <span>Estimate churn risk</span>
            <svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M4 10h12m-5-5 5 5-5 5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>
          </button>
        </form>
        <div id="result" aria-live="polite"><div class="empty-result">Your prediction will appear here.</div></div>
      </section>
      <section class="card batch-card">
        <div class="card-pad">
          <div class="card-head">
            <div><p class="eyebrow">For a customer list</p><h2>Batch predictions</h2><p class="subcopy">Score multiple customers and export the results.</p></div>
            <span class="model-icon" aria-hidden="true">↗</span>
          </div>
          <p class="batch-guide">Required columns: <code>tenure</code>, <code>monthly_charges</code>, <code>contract</code><br>Up to 5,000 rows · CSV up to 2 MB</p>
          <form id="batch-form">
            <div class="field">
              <label for="csv-file">Choose a customer CSV</label>
              <input id="csv-file" name="file" type="file" accept=".csv,text/csv" required>
            </div>
            <button class="primary" id="batch-submit" type="submit">
              <span>Score customer list</span>
              <svg viewBox="0 0 20 20" fill="none" aria-hidden="true"><path d="M10 3v9m0 0 3-3m-3 3L7 9m-3 7h12" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"/></svg>
            </button>
          </form>
          <div id="batch-result" aria-live="polite"></div>
        </div>
      </section>
    </div>
    <aside class="card card-pad">
      <div class="card-head">
        <div><p class="eyebrow">Model snapshot</p><h2>How the model performs</h2></div>
        <span class="step-tag">HOLDOUT</span>
      </div>
      <p id="records" class="subcopy">Loading model evaluation…</p>
      <div class="metrics">
        <div class="metric"><span class="metric-label">Accuracy</span><strong id="accuracy">—</strong></div>
        <div class="metric"><span class="metric-label">Churn precision</span><strong id="precision">—</strong></div>
        <div class="metric"><span class="metric-label">Churn recall</span><strong id="recall">—</strong></div>
      </div>
      <p class="model-note">These scores use a tiny synthetic dataset and are only for demonstration—not a reliable estimate of real-world performance.</p>
      <h3>Prediction breakdown</h3>
      <div id="matrix" class="matrix" aria-label="Confusion matrix">
        <div></div><div class="matrix-head">Pred. stay</div><div class="matrix-head">Pred. churn</div>
        <div class="matrix-label">Actual stay</div><div class="matrix-value">—</div><div class="matrix-value">—</div>
        <div class="matrix-label">Actual churn</div><div class="matrix-value">—</div><div class="matrix-value">—</div>
      </div>
      <h3>What influences the model</h3>
      <div id="importance" class="feature-list"><span class="subcopy">Loading feature importance…</span></div>
    </aside>
  </div>
  <section class="card section-card">
    <div class="section-header">
      <div><p class="eyebrow">Example data</p><h2>Meet the sample customers</h2><p class="subcopy">A small synthetic dataset used to train this demo model.</p></div>
      <span class="step-tag">20 RECORDS</span>
    </div>
    <details>
      <summary>Browse sample dataset</summary>
      <div id="dataset" class="table-wrap"></div>
    </details>
  </section>
  <footer class="footer">
    <span>Customer Lens · Churn prediction demo</span>
    <span>Predictions are estimates, not guarantees. Don’t use this synthetic demo for real customer decisions.</span>
  </footer>
</main>
<script>
  const form = document.querySelector("#prediction-form");
  const button = document.querySelector("#submit");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    button.disabled = true;
    document.querySelector("#result").textContent = "Calculating estimate…";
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
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Prediction failed.");
      const percent = Math.round(data.churn_probability * 100);
      const result = document.createElement("div");
      result.className = `result ${data.will_churn ? "risk" : "stable"}`;
      const ring = document.createElement("div");
      ring.className = "result-ring";
      ring.style.setProperty("--probability", `${percent}%`);
      ring.setAttribute("role", "img");
      ring.setAttribute("aria-label", `Estimated churn probability ${percent} percent`);
      const ringInner = document.createElement("div");
      ringInner.className = "result-ring-inner";
      const score = document.createElement("strong");
      score.textContent = `${percent}%`;
      const scoreLabel = document.createElement("small");
      scoreLabel.textContent = "risk";
      ringInner.append(score, scoreLabel);
      ring.append(ringInner);
      const copy = document.createElement("div");
      copy.className = "result-copy";
      const label = document.createElement("p");
      label.className = "eyebrow";
      label.textContent = data.will_churn ? "Attention recommended" : "Lower churn signal";
      const title = document.createElement("h3");
      title.textContent = data.will_churn ? "Customer may churn" : "Customer may stay";
      const description = document.createElement("p");
      description.textContent = "Based on the profile details and this demo model.";
      copy.append(label, title, description);
      result.append(ring, copy);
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
  const batchForm = document.querySelector("#batch-form");
  const batchButton = document.querySelector("#batch-submit");
  batchForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    batchButton.disabled = true;
    const result = document.querySelector("#batch-result");
    result.textContent = "Scoring customer list…";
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
      link.textContent = "Download prediction results";
      const message = document.createElement("p");
      message.className = "batch-success";
      message.textContent = "Your customer results are ready.";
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
  async function loadMetrics() {
    const response = await fetch("/api/metrics");
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Could not load evaluation.");
    document.querySelector("#records").textContent = `Held-out evaluation · ${data.total_rows} synthetic records`;
    document.querySelector("#accuracy").textContent = `${(data.accuracy * 100).toFixed(0)}%`;
    document.querySelector("#precision").textContent = `${(data.precision * 100).toFixed(0)}%`;
    document.querySelector("#recall").textContent = `${(data.recall * 100).toFixed(0)}%`;
    const matrix = data.confusion_matrix;
    document.querySelectorAll("#matrix .matrix-value").forEach((cell, index) => {
      cell.textContent = matrix[Math.floor(index / 2)][index % 2];
    });
    const featureList = document.querySelector("#importance");
    featureList.replaceChildren();
    for (const item of data.feature_importance) {
      const row = document.createElement("div");
      const topline = document.createElement("div");
      topline.className = "feature-topline";
      const name = document.createElement("span");
      name.textContent = item.feature.replaceAll("_", " ");
      const value = document.createElement("strong");
      value.textContent = `${(item.importance * 100).toFixed(1)}%`;
      topline.append(name, value);
      const track = document.createElement("div");
      track.className = "feature-track";
      const fill = document.createElement("div");
      fill.className = "feature-fill";
      fill.style.width = `${item.importance * 100}%`;
      track.append(fill);
      row.append(topline, track);
      featureList.append(row);
    }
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
