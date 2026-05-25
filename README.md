# Liver Disease Detection ML Prototype

A college-project prototype for supervised machine learning based liver disease detection using the real ILPD dataset from the UCI Machine Learning Repository.

The app trains multiple ML models, compares their metrics, saves the best model, and provides a Streamlit interface for entering patient lab values and getting a screening-style prediction.

The project also includes a second lifestyle-risk module trained on `data/lifestyle_liver_disease.csv`. This model uses risk factors such as BMI, alcohol consumption, smoking, genetic risk, physical activity, diabetes, hypertension, and a liver function test score.

## Dataset

Dataset: ILPD (Indian Liver Patient Dataset)

Source: https://archive.ics.uci.edu/dataset/225/ilpd+indian+liver+patient+dataset

The dataset contains patient records from North East Andhra Pradesh, India with clinical features such as bilirubin, liver enzymes, albumin, and albumin/globulin ratio. The target label separates liver patient records from non-liver patient records.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Run The Full Prototype

Download the real dataset:

```bash
python src/download_data.py
```

Train models and save the best one:

```bash
python src/train_model.py
python src/train_lifestyle_model.py
```

Launch the web app:

```bash
streamlit run app.py
```

## What The Project Demonstrates

- Real public healthcare dataset
- Data cleaning and preprocessing
- Missing value imputation
- Categorical encoding
- Feature scaling
- Supervised ML training
- Model comparison
- Accuracy, precision, recall, F1-score, and ROC-AUC
- Confusion matrix and metrics export
- Saved model inference
- Interactive Streamlit demo
- Separate lab-test and lifestyle-risk prediction modes
- Patient-friendly result summary with risk band and next-step guidance
- Lab test interpretation table with typical adult reference ranges
- Doctor/technical section with model threshold, prediction probability, confusion matrix, and clinical ratios

## Result Sections

The app shows results in two layers:

- Easy Result: high/lower screening risk, probability, risk band, and simple next-step guidance.
- Medical Details: lab value status, AST/ALT ratio, direct/total bilirubin ratio, estimated globulin, R factor, model metrics, and confusion matrix.

The reference ranges are typical adult ranges and can vary by lab, sex, age, and clinical condition.

## Medical Disclaimer

This project is for education and demonstration only. It is not a medical device and must not be used as a replacement for professional medical diagnosis.
