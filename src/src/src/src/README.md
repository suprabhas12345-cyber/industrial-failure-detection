# Industrial Failure Detection

An introductory machine learning project that predicts potential
industrial machine failures using sensor data.

## Problem Statement

Industrial machines can show warning signs before unexpected failures.
This project explores whether machine sensor readings can help identify
potential failures.

## Dataset

AI4I 2020 Predictive Maintenance Dataset.

Source:
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib
- GitHub

## Machine Learning Approach

A Random Forest Classifier is used to predict machine failure.

Input features:
- Machine type
- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear

Target:
- Machine failure

## Project Structure

```text
industrial-failure-detection/
├── data/
│   └── ai4i2020.csv
├── models/
│   └── .gitkeep
├── src/
│   ├── __init__.py
│   ├── data_processing.py
│   ├── train_model.py
│   └── prediction.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
