# Credit card fraud detection with MLflow

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aalezz/Term-project/blob/main/Term_Project_Alezz_Aldumaini.ipynb)

MLOps term project. It finds fraud among 284,807 real card payments, of which only 492 are fraud, and tracks every run and the final model in MLflow.

## Results

Measured once, on 85,118 payments the model had never seen:

| Random forest on the test set | |
|---|---|
| Frauds caught (recall) | **112 of 142 (79%)** |
| Alarms that were really fraud (precision) | **90%** |
| False alarms | 13 among 84,976 honest payments |
| Average precision | 0.802 (random order: 0.002) |

The random forest was chosen by 5-fold cross-validation on the training part: average precision 0.831, against 0.753 for logistic regression.

Accuracy is left out on purpose. Calling every payment honest would be 99.8% accurate and catch nothing.

## Run it

Open the notebook in Colab with the button above and choose **Runtime → Run all**. The data downloads by itself, and no GPU is needed. It takes about five minutes.

On your own computer:

```bash
git clone https://github.com/Aalezz/Term-project.git && cd Term-project
pip install notebook
jupyter notebook Term_Project_Alezz_Aldumaini.ipynb
mlflow ui --backend-store-uri sqlite:///mlflow.db   # compare the runs at localhost:5000
```

## How it works

1. **Data.** Downloads the original file, confirms its checksum and removes 1,081 duplicate rows, so no payment is in both training and test.
2. **Models.** Scores both models by cross-validation. Scaling happens inside each fold.
3. **Threshold.** Chosen on the training data for the best balance of precision and recall.
4. **Test and registry.** Tests once, then saves the model, its scores and its threshold in the MLflow model registry.
5. **Use.** Loads the model back from the registry and scores six payments.

## Limits

- The payments are from two days in 2013. A real system would need recent data and regular retraining.
- The test payments are a random part of the same two days, so results on later days would probably be lower.
- The notebook does not monitor the model on new data. My [churn project](https://github.com/Aalezz/mlops-Customer-Churn-Prediction) has a drift check.

## Data

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) by the Machine Learning Group of Université Libre de Bruxelles and Worldline.

## Author

Alezz Aldumaini · [Portfolio](https://aalezz.github.io)
