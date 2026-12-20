# Breast Cancer Prediction
The goal of this notebook is to build several Machine Learning algorithms to predict whether a breast tumour is benign or malignant.

**Dataset Source:** [Breast Cancer Wisconsin Dataset](https://www.kaggle.com/datasets/rahmasleam/breast-cancer)

The tested algorithms are:
- Logistic regression
- K-Nearest Neighbour
- Support Vector Machine
- Decision trees
- Random Forest
- Extra trees
- XGBoost (prepared, but excluded from the results because of a compatibility issue between XGBoost and scikit-learn)

After an initial Exploratory Data Analysis, the models are trained and saved as pickle files in the `models/` folder; when the notebook runs again, it loads them instead of training them again. Once performance has been assessed, the predicted data from the best model is analyzed.

## Results

Results on the test set (171 tumours, 30% of the data, stratified split). Class 1 is *malignant*: the most important errors are the false negatives, malignant tumours classified as benign, so recall and F1 on class 1 matter most.

| Model | Accuracy | Precision (malignant) | Recall (malignant) | F1 (malignant) | False negatives | False positives |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 97.7% | 98.4% | 95.3% | 0.968 | 3 | 1 |
| KNN | 97.7% | 100.0% | 93.8% | 0.968 | 4 | 0 |
| **SVM** | **98.2%** | **100.0%** | **95.3%** | **0.976** | **3** | **0** |
| Decision Tree | 92.4% | 94.7% | 84.4% | 0.893 | 10 | 3 |
| Random Forest | 95.9% | 100.0% | 89.1% | 0.942 | 7 | 0 |
| Extra Trees | 96.5% | 100.0% | 90.6% | 0.951 | 6 | 0 |

The accuracy in this table is computed from the confusion matrices. In the notebook and in the report, the value labelled "test set accuracy" is the F1 score of class 1, because `GridSearchCV.score()` uses the scoring metric of the search (`scoring="f1"`).

The best model is the **SVM** with a linear kernel (ROC AUC 0.998): no benign tumour classified as malignant and 3 malignant tumours out of 64 classified as benign. The tree-based models miss more malignant tumours. According to the permutation feature importance, the most relevant features for the SVM are `symmetry_worst`, `texture_worst`, `smoothness_worst` and `concavity_worst`.

## License

The code is released under the [MIT License](LICENSE). The dataset is not covered by this license: see its source on Kaggle for its terms.

---

*This notebook is part of the Coursera IBM Machine Learning Professional Certificate program.*
