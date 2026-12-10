# Diabetes Prediction using Machine Learning (SVM)

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score

# Load dataset
diabetes_dataset = pd.read_csv('diabetes.csv')
print(diabetes_dataset.head())
print(diabetes_dataset.shape)

# Separate features and target
X = diabetes_dataset.drop(columns='Outcome', axis=1)
y = diabetes_dataset['Outcome']

# Standardize features
scaler = StandardScaler()
scaler.fit(X)
standardized_data = scaler.transform(X)
X = standardized_data

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=1)

# Train SVM model
classifier = svm.SVC(kernel='linear')
classifier.fit(X_train, y_train)

# Evaluate model
X_train_prediction = classifier.predict(X_train)
training_data_accuracy = accuracy_score(y_train, X_train_prediction)
print("Accuracy of training data:", training_data_accuracy)

X_test_prediction = classifier.predict(X_test)
test_data_accuracy = accuracy_score(y_test, X_test_prediction)
print("Accuracy of test data:", test_data_accuracy)

# Predictive system test
input_data = (4, 110, 92, 0, 0, 37.6, 0.191, 30)
input_data_as_numpy_array = np.asarray(input_data)
input_data_reshaped = input_data_as_numpy_array.reshape(1, -1)

st_data = scaler.transform(input_data_reshaped)
prediction = classifier.predict(st_data)

if(prediction[0] == 0):
  print("Person is not diabetic")
else:
  print("Person is diabetic")

this one?
