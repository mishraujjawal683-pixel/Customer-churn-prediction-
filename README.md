link: https://customer-churn-prediction-nu-steel.vercel.app/
# Customer Churn Prediction

A web app that estimates churn probability from customer tenure, monthly charges, and contract type. A Random Forest classifier is trained on the small sample dataset included in `app.py`.

## Run locally

```bash
python -m pip install -r requirements.txt
uvicorn app:app --reload
```

Open `http://127.0.0.1:8000` in a browser. Interactive API documentation is available at `/docs`.

## Deploy to Vercel

Import this repository into Vercel and deploy from the `main` branch. Vercel detects the FastAPI application exported as `app` in `app.py`.

The app includes individual and batch CSV churn predictions, downloadable prediction results, held-out accuracy/precision/recall, a confusion matrix, feature importance, and the sample dataset. Batch CSV files must include `tenure`, `monthly_charges`, and `contract` columns and may contain up to 5,000 customer rows. The included training dataset has only 20 synthetic records, so model results are for demonstration and should not be used for real customer decisions.
