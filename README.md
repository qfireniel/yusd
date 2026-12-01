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

## Run the React estimator

The Yusd web interface sends laptop specifications to a local Python API, which trains a Random Forest model from the included CSV when it starts.

1. Install the Python dependencies: `python -m pip install -r requirements-web.txt`.
2. In one terminal at the repository root, start the API: `python app.py`.
3. In another terminal, enter the `web` directory, install the UI dependencies with `npm install`, and start the frontend with `npm run dev`.
4. Open the local URL printed by Vite (usually `http://localhost:5173`).

The first startup takes a little while as the model is trained. Keep the API terminal running while you use the interface.

## Deploy the frontend to Netlify

The repository includes `netlify.toml`; Netlify builds the React site from `web` and publishes `web/dist`. The Python estimator API must be hosted separately because Netlify's server runtime is Node.js, while this model uses Python and scikit-learn.

1. Deploy the repository's Python API and dataset to a Python web host. Configure `HOST=0.0.0.0` and use the host-provided `PORT`.
2. Set `ALLOWED_ORIGINS` on the API to the exact Netlify site origin, for example `https://your-site.netlify.app`.
3. In Netlify, set `VITE_API_BASE_URL` to the public base URL of that API, with no trailing slash, then deploy the site.

The API trains its model from the CSV on startup, so the dataset must be included with the API deployment. Local development continues to use Vite's `/api` proxy and does not need these hosted environment variables.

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

