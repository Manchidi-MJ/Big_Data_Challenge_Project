# E-commerce customer behaviour and churn prediction

Big Data Challenges project, Constructor University, Fall Term 2026.

Burgos Carrera, Maria de Los Angeles · Manchidi Magaseng John · Mkhawana Thamelia Hleketani

## Main findings
- 37.7% of customers are labelled as churned.
- The label is a rule: churned means more than 90 days without a purchase.
- With all features the models score almost perfectly, because they can read the rule (target leakage).
- Without any time information, all models perform at chance level (ROC-AUC about 0.50 to 0.52).
- The data appears to be synthetic, so the results illustrate the method only.

## Contents
| Path | Content |
|---|---|
| `notebooks/Big_Data_Project_models.ipynb` | Full analysis with saved results and the prototype |
| `data/README.md` | How to get the dataset |
| `requirements.txt` | Python libraries |

## Run it
Local (tested versions: Python 3.13, see the last cell of the notebook):

    pip install -r requirements.txt
    jupyter notebook notebooks/Big_Data_Project_models.ipynb

Then choose "Run all". In Google Colab, open the notebook, run all cells and upload the CSV when asked.

## Outputs
The notebook writes `model_results.csv`, `rfm_segments.csv` and `early_warning_list.csv`.

## Prototype
A contact list of customers who have been idle for 60 to 90 days, highest spenders first.
It is an untested rule, not a churn prediction model.

## AI use
Claude (Anthropic) helped review and rewrite the report, extend the notebook and organise this repository.
