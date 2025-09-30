from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np 
import pandas as pd

df=pd.read_csv('Covid_Data_Cleaned.csv')

X=df.drop('DEATH', axis=1)
y=df['DEATH']

categorical_cols = ['SEX', 'PREGNANT', 'INTUBED', 'ICU', 'PNEUMONIA',
                    'DIABETES', 'COPD', 'ASTHMA', 'INMSUPR',
                    'HIPERTENSION', 'OTHER_DISEASE', 'CARDIOVASCULAR',
                    'OBESITY', 'RENAL_CHRONIC', 'TOBACCO']

X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_test, y_test, test_size=0.5, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_val_pred = model.predict(X_val)
print("Validation Accuracy:", accuracy_score(y_val, y_val_pred))
print("Validation Precision:", precision_score(y_val, y_val_pred))
print("Validation Recall:", recall_score(y_val, y_val_pred))
print("Validation F1 Score:", f1_score(y_val, y_val_pred))
y_test_pred = model.predict(X_test)
print("Test Accuracy:", accuracy_score(y_test, y_test_pred))
print("Test Precision:", precision_score(y_test, y_test_pred))
print("Test Recall:", recall_score(y_test, y_test_pred))
print("Test F1 Score:", f1_score(y_test, y_test_pred))  
