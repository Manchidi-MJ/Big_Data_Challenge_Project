# E-commerce customer behaviour and churn prediction

Big Data Challenges project, Constructor University, Fall 2026.

## Data
Download "E-Commerce Customer Churn 2025 - 10K" from
https://www.kaggle.com/datasets/mohammadmaaz052/e-commerce-customer-churn-2025-10k
and save it next to the notebook as `ecommerce_customer_churn_10k.csv`.

## Run
1. `pip install -r requirements.txt`
2. `jupyter notebook Big_Data_Project_models_fixed.ipynb` (or open it in Google Colab)
3. Run all cells. The last cell prints the software versions.

## Outputs
- `model_results.csv`: model metrics
- `rfm_segments.csv`: customer segments
- `early_warning_list.csv`: prototype contact list (customers idle for 60 to 90 days)

The prototype is an untested rule, not a churn prediction model.
