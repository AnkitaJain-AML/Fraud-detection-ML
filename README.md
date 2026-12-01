# Fraud Detection with Machine Learning

**Live app:** [Open the Fraud Detection App](https://ankita-fraud-detection.streamlit.app/)

A machine learning model that flags fraudulent mobile-money transactions, with a simple web app where anyone can enter a transaction and get a fraud score.

I built this project to connect my KYC/AML operations experience at Citi with data science. Fraud detection is a daily problem in banking: catching bad transactions without burying analysts in false alerts.

![App screenshot](screenshots/app.png)

---

## The problem

Banks process millions of transactions a day, and only a tiny share are fraud. The goal is to catch as many frauds as possible while raising as few false alarms as possible.

## The data

- **Source:** [Fraud detection dataset on Kaggle](https://www.kaggle.com/datasets/amanalisiddiqui/fraud-detection-dataset) (a PaySim-style synthetic mobile-money dataset).
- **Size:** 6,362,620 transactions, 11 columns.
- **Fraud share:** 8,213 frauds, only **0.13%** of all transactions.
- The dataset is not stored in this repository because of its size. Download it from Kaggle and place the CSV in the project folder to run the code.

## What I found (exploratory analysis)

| Finding | What it means |
|---|---|
| Fraud happens **only** in TRANSFER (4,097) and CASH_OUT (4,116) transactions | Fraudsters move money out, then cash it out, a classic layering pattern |
| In **98.1%** of frauds, the sender's balance dropped to 0 | Fraudsters usually drain the whole account, a strong red flag |
| No fraud in PAYMENT, DEBIT or CASH_IN | These types can be removed, cutting the data to 2.77M rows |

## How I built the model

1. Kept only TRANSFER and CASH_OUT transactions (all 8,213 frauds are in these).
2. Created two new features: money that left the sender (`balanceDiffOrig`) and money that reached the receiver (`balanceDiffDest`).
3. Removed account IDs and the old system flag (`isFlaggedFraud`) so the model could not "peek" at the answer.
4. Split the data 70% training / 30% testing, keeping the same fraud share in both.
5. Trained a Logistic Regression model with balanced class weights.
6. Compared it with a Random Forest model.

## Results

On 831,123 test transactions the model had never seen:

| Model | Accuracy | Fraud recall (frauds caught) | Fraud precision (alerts that were real fraud) |
|---|---|---|---|
| Logistic Regression | 93.5% | 88.5% | 3.9% |
| Random Forest | Coming soon | Coming soon | Coming soon |

**Key lesson:** accuracy alone is misleading for fraud. Because fraud is only 0.13% of transactions, a model that never flags anything would still be 99.9% "accurate". The Logistic Regression model caught 88.5% of frauds but raised about 54,000 false alarms, so only about 4 in 100 alerts were real. In a bank, that would overwhelm the investigations team, which is why I also measured precision and recall and tested a Random Forest.

## The web app

Built with Streamlit. You enter the transaction type, amount and balances, and the app shows:
- the prediction (fraud / not fraud)
- a fraud score in %

## Tools

Python, pandas, scikit-learn, matplotlib, joblib, Streamlit

## How to run it yourself

```
pip install -r requirements.txt
python fraud_project.py      # trains the model and saves fraud_model.pkl
streamlit run app.py         # opens the app in your browser
```

## Files

| File | What it does |
|---|---|
| `fraud_project.py` | Loads the data, explores it, prepares features, trains and tests the models, saves the model |
| `app.py` | The Streamlit web app |
| `fraud_model.pkl` | The trained model used by the app |
| `requirements.txt` | Python packages needed |

## Credits

Based on the tutorial [Fraud Detection Using Machine Learning – Full Python Data Science Project](https://www.youtube.com/watch?v=4Od5_z28iIE) by Onur Baltaci. My additions: an AML-focused analysis of the fraud patterns, an evaluation by precision and recall instead of accuracy alone, a Random Forest comparison, and a fraud score in the app.

## About me

**Ankita Jain** · MSc Finance (NMIMS) · KYC/AML professional · ACAMS 2026 Scholarship recipient
[LinkedIn](https://www.linkedin.com/in/ankita-jain-7396021b8)
