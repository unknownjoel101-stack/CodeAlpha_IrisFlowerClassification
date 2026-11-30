# 🌸 Iris Flower Classification

**CodeAlpha Data Science Internship — Task 1**

A machine learning project that classifies Iris flowers into three species
(*setosa*, *versicolor*, *virginica*) from their sepal and petal measurements.

## 📌 Objectives
- Use Iris flower measurements as input data
- Train ML models to classify the species
- Use Scikit-learn for dataset access and model building
- Evaluate accuracy and performance on test data
- Understand basic classification concepts

## 📂 Project Structure
```
CodeAlpha_IrisFlowerClassification/
├── data/
│   └── iris.csv                 # Dataset (150 samples, 4 features)
├── images/                      # EDA and evaluation plots
├── models/
│   └── iris_model.joblib        # Trained model
├── src/
│   ├── iris_classification.py   # Full pipeline: EDA -> training -> evaluation
│   └── predict.py               # Predict species from new measurements
├── model_comparison.csv         # Cross-validation results
├── requirements.txt
└── README.md
```

## 📊 Dataset
The classic Iris dataset (Fisher, 1936), loaded through `sklearn.datasets.load_iris`
and also saved as `data/iris.csv`.

| Feature | Description |
|---|---|
| `sepal_length` | Sepal length (cm) |
| `sepal_width` | Sepal width (cm) |
| `petal_length` | Petal length (cm) |
| `petal_width` | Petal width (cm) |
| `species` | Target: setosa / versicolor / virginica (50 samples each) |

The data has no missing values and is perfectly balanced across the 3 classes.

## 🔬 Methodology
1. **EDA** — summary statistics, class balance, pair plot, correlation heatmap, box plots.
2. **Split** — 80% train / 20% test, stratified so each species is equally represented.
3. **Model comparison** — 5-fold stratified cross-validation on the training set for:
   Logistic Regression, K-Nearest Neighbors, SVM (RBF), Decision Tree, Random Forest.
   Scale-sensitive models use a `StandardScaler` inside a `Pipeline` (prevents data leakage).
4. **Final evaluation** — the best model by CV score is fitted on the training set and
   evaluated **once** on the unseen test set (accuracy, precision, recall, F1, confusion matrix).

## 📈 Results

**Cross-validation (training data):**

| Model | CV Accuracy |
|---|---|
| SVM (RBF) | 0.9667 |
| Logistic Regression | 0.9583 |
| K-Nearest Neighbors | 0.9583 |
| Decision Tree | 0.9500 |
| Random Forest | 0.9500 |

**Test set performance (SVM, 30 unseen samples): accuracy = 96.67%**

| Species | Precision | Recall | F1 |
|---|---|---|---|
| setosa | 1.00 | 1.00 | 1.00 |
| versicolor | 1.00 | 0.90 | 0.95 |
| virginica | 0.91 | 1.00 | 0.95 |

Only 1 of 30 test flowers was misclassified (a versicolor predicted as virginica).

![Confusion Matrix](images/confusion_matrix.png)
![Pair Plot](images/pairplot.png)

### 💡 Key Insights
- **Setosa** is linearly separable from the other two species and is classified perfectly.
- **Versicolor and virginica** overlap slightly, which is the source of all errors.
- **Petal length and petal width** are the most discriminative features
  (strongly correlated with each other and with species).
- With only 30 test samples, one error changes accuracy by ~3.3%, so differences between
  the top models are small and not statistically significant.

## 🚀 How to Run
```bash
git clone https://github.com/<your-username>/CodeAlpha_IrisFlowerClassification.git
cd CodeAlpha_IrisFlowerClassification

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python src/iris_classification.py          # train + evaluate + save plots/model
python src/predict.py 5.1 3.5 1.4 0.2      # predict a new flower
```
Example output: `Predicted species: setosa`

## 🛠 Tech Stack
Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Joblib

## 👤 Author
**<Your Name>** — CodeAlpha Data Science Intern
[LinkedIn](https://linkedin.com/in/<your-profile>) · [GitHub](https://github.com/<your-username>)

#CodeAlpha #DataScience #MachineLearning
