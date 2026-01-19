# Customer Churn Prediction

A machine learning project to predict customer churn in the telecom industry.

## Project Overview

This project analyzes customer data from a telecommunications company to predict which customers are likely to cancel their service (churn). By identifying high-risk customers early, the company can take proactive steps to retain them.

**Key Result:** The model achieves 84% AUC-ROC and identifies that month-to-month contracts are the strongest predictor of churn.

## Dataset

**Source:** [Telco Customer Churn - Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

**Download Instructions:**
1. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle
2. Place it in the `data/` folder and rename to `telco_churn.csv`

**Dataset Info:**
- 7,043 customers
- 21 features (demographics, services, billing)
- Target: Churn (Yes/No)
- ~27% churn rate

## Setup

### Requirements
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn jupyter
```

Or use the requirements file:
```bash
pip install -r requirements.txt
```

### File Structure
```
customer-churn-analysis/
├── data/
│   └── telco_churn.csv          # Place downloaded data here
├── notebooks/
│   ├── 1_explore_data.ipynb     # Data exploration
│   ├── 2_build_model.ipynb      # Model training
│   └── 3_evaluate_results.ipynb # Results & insights
├── models/
│   ├── logistic_model.pkl       # Saved baseline model
│   └── xgboost_model.pkl        # Saved production model
├── results/
│   └── (generated plots)
├── README.md
└── requirements.txt
```

## How to Run

1. **Download the data** from Kaggle and place in `data/` folder
2. **Open Jupyter Notebook:**
   ```bash
   jupyter notebook
   ```
3. **Run notebooks in order:**
   - `1_explore_data.ipynb` - Understand the data
   - `2_build_model.ipynb` - Train models
   - `3_evaluate_results.ipynb` - Analyze results

## Results

### Model Performance

| Model | AUC-ROC | Precision | Recall | F1-Score |
|-------|---------|-----------|--------|----------|
| Logistic Regression | 0.846 | 0.509 | 0.783 | 0.617 |
| XGBoost | 0.838 | 0.539 | 0.725 | 0.618 |

### Key Findings

1. **Month-to-month contracts** are the #1 predictor of churn (60% feature importance)
2. **Fiber optic internet** customers churn more than DSL customers
3. **Low tenure** (< 6 months) strongly correlates with churn
4. **High monthly charges** without long-term commitment = high risk

### Business Impact

**Targeting Strategy:** If we contact the top 20% of highest-risk customers:
- We capture 50% of all churners
- Precision: 67% (2 out of 3 contacted will actually churn)
- Estimated value: $137,000 saved for $14,000 campaign cost

**Recommendation:** Focus retention efforts on converting month-to-month customers to annual contracts, especially those with < 6 months tenure.

## What I Learned

1. **Feature Engineering:** Created tenure segments, contract risk scores, and service bundle features that improved model performance
2. **Class Imbalance:** The 73/27 split required using `class_weight='balanced'` in logistic regression
3. **Model Comparison:** XGBoost and Logistic Regression performed similarly, but XGBoost was slightly better at avoiding false negatives
4. **Business Thinking:** Raw accuracy isn't enough - need to think about cost of contacting customers vs. value of retention

## Technologies Used

- **Python 3.10+**
- **pandas & numpy** - Data manipulation
- **scikit-learn** - Logistic Regression, metrics, preprocessing
- **XGBoost** - Gradient boosting model
- **matplotlib & seaborn** - Visualizations
- **Jupyter** - Interactive analysis

## Future Improvements

- Add customer lifetime value (CLV) segmentation
- Test neural networks for comparison
- Build a simple web app for real-time predictions
- Add A/B testing framework to measure retention campaign effectiveness

## Author

Simranjeet - Computer Science Student @ Simon Fraser University

*Built as a portfolio project to demonstrate ML skills for data science internships*
