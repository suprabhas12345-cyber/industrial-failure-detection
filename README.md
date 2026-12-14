# Industrial Failure Detection

An educational machine-learning prototype that uses machine sensor readings
to classify whether a machine failure is indicated in the AI4I 2020 dataset.

## Dataset

Download the AI4I 2020 Predictive Maintenance Dataset from:
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Place the CSV file at `data/ai4i2020.csv`.

The code uses these input columns:
- Type
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

Target: `Machine failure`

The failure-mode columns are deliberately not used as input features because
they describe failure outcomes and could leak the answer into the model.

## Project structure

```text
industrial-failure-detection/
├── data/
│   └── ai4i2020.csv        # Download separately from UCI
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
```

## Run locally or in a Python notebook environment

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model from the repository root:

```bash
python -m src.train_model
```

Launch the dashboard:

```bash
streamlit run app.py
```

## Evaluation

Review accuracy, precision, recall, F1 score, the classification report,
and confusion matrix. Because failures are relatively rare, do not judge
the model by accuracy alone.

## Disclaimer

This is an educational prototype trained on a provided dataset. Its outputs
are not guarantees of real-world failure and must not be used as the sole
basis for industrial maintenance or safety decisions.
