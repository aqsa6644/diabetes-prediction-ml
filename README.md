# Diabetes Prediction using Machine Learning 🧬

A beginner machine learning project that uses a Support Vector Machine (SVM) to predict whether a person has diabetes, based on health measurements like glucose level, BMI, and age.

## 📊 Dataset
[Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database) (via Kaggle).
- 768 patients, 8 health features (pregnancies, glucose, blood pressure, skin thickness, insulin, BMI, diabetes pedigree function, age)
- All patients are women of Pima Indian heritage, aged 21 or older
- About 65% of patients are non-diabetic and 35% are diabetic

## 🛠️ Tools Used
- Python
- Pandas, NumPy
- Scikit-learn

## What I Did
1. Loaded the dataset and looked at its structure.
2. Standardized the features using StandardScaler.
3. Split the data into training (80%) and test (20%) sets.
4. Trained a linear SVM classifier.
5. Checked accuracy on both training and test data.
6. Built a small demo that takes a new patient's values and predicts diabetic or not diabetic.

## 📈 Results
| Metric | Score |
|---|---|
| Training accuracy | 78.3% |
| Test accuracy | 77.9% |

- Training and test accuracy are very close, so the model is not just memorizing the training data.
- Since about 65% of patients are non-diabetic, a model that always guessed "not diabetic" would already get about 65%. My model does better than that.
- Precision and recall were not calculated in this first version, which is a limitation I plan to fix next.

## 🧪 Demo
As a demo, the model takes the values of a new patient and prints whether the person is predicted to be diabetic or not. This is only a test of the code, not a proof that the model works on real patients.

## ⚠️ Limitations
- Small dataset (768 patients) from one specific population
- Some columns contain 0 where the value is actually missing. I did not handle these missing values in this version.
- Not clinically validated. This is a learning project and must not be used for real medical decisions.

## 🔜 Next Steps
- Handle the missing values (zeros) properly
- Compare with other models (logistic regression, random forest)
- Add precision, recall, and a confusion matrix
- Use cross-validation for a more reliable score

## ▶️ How to Run
`pip install -r requirements.txt`
Then open the script and run it.

## 🧠 What I Learned
- How to clean and prepare real medical data
- How to train and evaluate an SVM model
- Why accuracy alone can be misleading in medical problems
