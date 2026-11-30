"""Logistic regression part (owner: Hiba Chokri).

Modules:
  logistic.py       the math: sigmoid, hypothesis, cost, gradient
  optimizers.py     batch GD (mandatory), stochastic GD and mini-batch GD (bonus)
  preprocessing.py  feature selection, missing values, standardization
  model_io.py       save / load the weights file
  logreg_train.py   entry point: train one-vs-all -> weights.json
  logreg_predict.py entry point: weights.json + test set -> houses.csv
  evaluate.py       accuracy of houses.csv against a file with the true houses
"""
