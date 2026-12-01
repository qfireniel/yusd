# Used Laptop Price Estimator

A machine learning project that estimates the price of a used laptop from its specifications, built with **pandas**, **matplotlib** and **scikit-learn**.

**Final result:** a tuned Random Forest model explains **77%** of the variation in laptop prices (R² = 0.77). Its average error is about **$77**, and **78%** of test laptops are priced within $100 of their real price.

![Actual vs predicted](images/actual_vs_predicted.png)

## Project files

| File | What it is |
|---|---|
| `Used_Laptop_Price_Estimator.ipynb` | The full project notebook with all code, charts and results |
| `EbayPcLaptopsAndNetbooksClean.csv` | The dataset: 4,183 eBay laptop listings |
| `laptop_price_estimator.py` | The same code as one script |
| `images/` | Charts used in this README |

## Dataset

There are **4,183 real eBay listings** of PC laptops and netbooks from 2024. Each listing has the price in US $, brand, condition, processor, processor speed, RAM, SSD and hard drive capacity, screen size, resolution, GPU, operating system and features.

The data is messy. Many specs are missing, units are mixed (GB/TB, MHz/GHz), and processor names are long free text.

## Method

1. **Data cleaning**
   - Removed listings marked "for parts or not working".
   - Removed listings with fewer than 3 known specs.
   - Removed extreme prices, keeping only $30–$3,000.
   - Result: **2,373 usable listings**.
2. **Feature engineering**
   - Extracted processor family (i3/i5/i7, Ryzen, Celeron and so on) and processor generation from the processor text.
   - Converted every size to GB and GHz.
   - Grouped the condition labels.
   - Added touchscreen and backlit-keyboard flags.
3. **Exploratory data analysis** of how price relates to condition, processor, RAM and other specs.
4. **Preprocessing**
   - Filled missing numbers with the median and added "was missing" flags.
   - One-hot encoded the categories.
   - Split the data 80/20 into training and test sets.
5. **Model comparison:** trained and compared five regression models.
6. **Tuning:** tuned the best model (Random Forest) with `GridSearchCV`.
7. **Evaluation:** measured MAE, RMSE and R², and checked feature importance.

## Results

![Model comparison](images/model_comparison.png)

| Model | MAE ($) | R² |
|---|---|---|
| **Random Forest (tuned)** | **76.9** | **0.77** |
| Random Forest | 78.6 | 0.76 |
| Gradient Boosting | 94.2 | 0.71 |
| K-Nearest Neighbours | 103.7 | 0.60 |
| Decision Tree | 109.1 | 0.53 |
| Linear Regression | 131.0 | 0.49 |

![Feature importance](images/feature_importance.png)

![Price by processor](images/price_by_processor.png)

## How to run

1. Open the notebook in [Google Colab](https://colab.research.google.com). Go to **File → Open notebook**, choose the **GitHub** tab, and paste this repository's link.
2. Click **Runtime → Run all**.
3. When asked, upload `EbayPcLaptopsAndNetbooksClean.csv`.

## Run and deploy the React estimator

The Yusd site is a static React build. Its Random Forest is exported as a compressed model file and runs directly in the browser, so the site does not call or require the Python API.

1. In `web`, install the UI dependencies with `npm install`.
2. Run `npm run dev` for local development or `npm run build` to create the deployable site in `web/dist`.
3. Deploy `web/dist` to any static hosting provider. Netlify is configured to run the same `npm run build` command and publish `dist`; no API URL or server process is needed.

The checked-in `web/public/model.json` contains the trained model and laptop options. To retrain it after changing the dataset or model, install the Python dependencies with `python -m pip install -r requirements-web.txt` and run `python scripts/export_browser_model.py` from the repository root. This is a one-time model export; building and using the site do not require Python.

## Conclusion

Random Forest performed best and Linear Regression worst, which shows that laptop prices depend on specs in a non-linear way. The most important features were processor generation, brand, SSD size and RAM. Condition also matters: new, open-box and refurbished laptops sell for more than used ones.

**Limitations:** many listings are missing specs, sellers price differently, and listing prices are not always the final selling price.


## Group members

Adashio Doonen Daniel
Akanbi Ayomide Shakirat
Az-Abiazem Ozioma Andrew
Nokshuwan David Wilmhurst
Odebode Adedotun Oluwapelumi
Okala Fortune Chukwudumebi
Orisavbia Naomi Efuesoghena
Taiwo-Alausa Olatomiwa Ameer
Uba Nnaemeka Charles
Udoh Elliot Joseph

