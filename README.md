# DSLR — Data Science × Logistic Regression

DSLR is a from-scratch data science and machine learning project inspired by
*Harry Potter and the Data Scientist*. Given Hogwarts student course scores,
the project predicts each student's house using a one-vs-all logistic
regression classifier.

The project covers the complete workflow: loading and inspecting data,
describing numerical features, visualizing distributions and relationships,
selecting useful features, training the classifier, and generating predictions.
The accuracy target is at least **98%** on `datasets/dataset_test.csv`.

## Layout

```
analysis/
  describe.py            Data analysis: describe all numerical features
visualization/
  histogram.py           Which course has a homogeneous score distribution across houses?
  scatter_plot.py        Which two features are similar?
  pair_plot.py           Rank features for the regression using house-based separation
regression/
  logreg_train.py        Train one-vs-all logistic regression (gradient descent) -> weights file
  logreg_predict.py      Predict houses for the test set -> houses.csv
  logistic.py            sigmoid, hypothesis, cost, gradient
  optimizers.py          batch GD (mandatory), stochastic + mini-batch GD (bonus)
  preprocessing.py       feature selection, NaN filling, standardization
  model_io.py            weights file save/load
  evaluate.py            accuracy of houses.csv against true labels
tests/                   sanity checks (gradient check, convergence)
common/                  Code shared by the parts above (dataset loading, hand-written stats)
datasets/
  dataset_train.csv      training data (with Hogwarts House)
  dataset_test.csv       test data (house column empty)
```

## Usage

Run everything from the repo root:

```
python analysis/describe.py datasets/dataset_train.csv
python visualization/histogram.py
python visualization/scatter_plot.py
python visualization/pair_plot.py
python regression/logreg_train.py datasets/dataset_train.csv
python regression/logreg_predict.py datasets/dataset_test.csv weights.json
```

The visualization scripts use Matplotlib, pandas, and Seaborn for rendering.
`pair_plot.py` ranks every numerical feature by a custom separation score and
prints the top four features recommended for the logistic regression.

The scatter plot uses pandas' `plot.scatter()` method and Pearson correlation
to find the most similar feature pair. The histogram and pair plot use the
corresponding pandas, Matplotlib, and Seaborn plotting APIs.

`houses.csv` must be formatted exactly as:

```
Index,Hogwarts House
0,Gryffindor
1,Hufflepuff
...
```

## Rules to keep in mind

- No helper that does the heavy lifting: no `describe()`, and no built-in `count`, `mean`, `std`, `min`, `max`, `percentile` and the like. Implement them by hand.
- The bonus part is only assessed if the mandatory part is perfect.

## Split of work

| Part | Owner |
|------|-------|
| Data analysis and visualization (`describe`, `histogram`, `scatter_plot`, `pair_plot`) | Abdellah Sadiqui |
| Logistic regression (`logreg_train`, `logreg_predict`) | Hiba Chokri |
| Bonus: more statistical fields in `describe.py` | Abdellah Sadiqui |
| Bonus: stochastic and/or mini-batch gradient descent | Hiba Chokri |
