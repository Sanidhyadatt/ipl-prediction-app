# IPL Match Outcome Predictor

A high-fidelity, portfolio-grade Match Outcome Prediction Web Application built using Python, Flask, Machine Learning (LightGBM, XGBoost, Random Forest, Logistic Regression), HTML, CSS, JavaScript, Bootstrap 5, Plotly, and Chart.js.

This project showcases a complete end-to-end AIML application: data extraction/generation, cleaning, feature engineering, pipeline building, automated model selection, local model explanations (SHAP), and REST API integration wrapped in a premium, glassmorphic dark-themed web dashboard.

---

## 🌟 Features

- **Automated ML Pipeline**: Triggers data downloading and feature engineering, trains multiple algorithms (Logistic Regression, Random Forest, XGBoost, LightGBM), compares them automatically on validation metrics (Accuracy, Precision, Recall, F1, and ROC-AUC), and saves the best model using `pickle`.
- **Match Situational Feature Engineering**: Computes running features on the second innings chase:
  - Current Score, Target Score, Overs Completed, Wickets Lost
  - Runs Left, Balls Left, Current Run Rate (CRR), Required Run Rate (RRR)
- **Explainable AI (SHAP)**: Computes local feature contribution values for each prediction showing what parameters (e.g. wickets down, runs required, run rates) are driving the win probability up or down. Includes a logical fallback system if compiling binary wheels for SHAP is not supported.
- **Model Analytics Panel**: Displays performance comparison tables, side-by-side metric charts, and global feature importance scores for all trained models.
- **Premium User Interface**: Dark mode layout styled with glassmorphism panels, CSS background glows, responsive flex layouts, dynamic validation alerts, and micro-animations.
- **Interactive Visualizations**: Includes interactive doughnut chart probability breakdowns (Chart.js) and interactive contribution charts (Plotly).

---

## 🛠️ Project Structure

The project follows a clean, modular structure:

```
ipl-prediction-app/
├── data/                       # Contains raw match and ball-by-ball datasets
│   ├── matches.csv
│   └── deliveries.csv
├── model/                      # Model registry for pickles and metadata
│   ├── best_model.pkl          # Saved preprocessor & classifier Pipeline
│   └── model_metadata.json     # Validation metrics and feature weights
├── static/
│   ├── css/
│   │   └── style.css           # Premium dark-theme & glassmorphism styling
│   └── js/
│   │   └── main.js             # API fetches, validations, and interactive charts
├── templates/
│   ├── index.html              # Main prediction dashboard UI
│   └── performance.html        # Model validation analytics page
├── requirements.txt            # Project dependencies
├── train_model.py              # ML pipeline training & comparison script
├── prediction_pipeline.py      # Loaded model wrapper and SHAP explanations
├── app.py                      # Flask server, REST API endpoints, validation
└── README.md                   # Project documentation
```

---

## 🚀 Getting Started

### 1. Prerequisites

Make sure you have Python 3.8+ installed on your system.

### 2. Install Dependencies

Install the required packages using the requirements file:

```bash
pip install -r requirements.txt
```

### 3. Train Models

Run the model training script. It will automatically download the dataset from a public source, preprocess it, engineer features, evaluate multiple models, and export the best model.

```bash
# On Windows (if 'python' is not in PATH):
py train_model.py

# On macOS/Linux or configured Windows systems:
python train_model.py
```

*Note: If there are internet connectivity issues, the script will automatically generate a highly realistic synthetic dataset containing all required ball-by-ball and match attributes to ensure the pipeline executes without any crashes.*

### 4. Run the Web Application

Launch the Flask development server:

```bash
# On Windows (if 'python' is not in PATH):
py app.py

# On macOS/Linux or configured Windows systems:
python app.py
```

Open your browser and navigate to `http://localhost:5000` to interact with the dashboard.

---

## ⚙️ How It Works (AIML Details)

1. **Target Identification**: We calculate the final score of the first innings for each match (`inning == 1`). The target for the second innings is `first_innings_runs + 1`.
2. **Chase Modeling**: The model makes predictions on a ball-by-ball level in the second innings (`inning == 2`), tracking the chase state.
3. **Data Splitting & Stratification**: Training and test sets are stratified according to the match outcome to guarantee balanced training across win/loss results.
4. **Encoding**: Categorical features (`batting_team`, `bowling_team`, `city`) are transformed using scikit-learn's `OneHotEncoder` mapped directly inside a `ColumnTransformer` pipeline. This pipeline is serialized with the final classifier, preventing any feature leakage or shape mismatches during inference.
5. **Model Evaluation**: Metrics are computed on a held-out validation set. The model achieving the highest **ROC-AUC** is automatically registered.
6. **Local Interpretability**: We calculate SHAP values on the preprocessed feature vectors, which maps the exact mathematical shift in win probability caused by each metric in the current situation.
