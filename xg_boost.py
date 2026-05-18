from sklearn.model_selection import  train_test_split
import numpy as np
import pandas as pd 
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score,f1_score, ConfusionMatrixDisplay
import xgboost as xgb

#  Carregar dataset
df = pd.read_csv('pd_speech_features.csv', header=1)

#  tirando id e classe
X = df.drop(columns=['id', 'class']).values 
y = df['class'].values 
n_features = df.drop(columns=['id', 'class']).shape[1]
#  Divisão entre  treino e  teste
n_pacientes=len(df)//3
#X = X.reshape((n_pacientes, 3, n_features))

X_per_patient=X.reshape((n_pacientes,3,n_features))
y_per_patient=y[::3]
X_train_3d, X_test_3d, y_train_1d, y_test_1d = train_test_split(
    X_per_patient, y_per_patient, test_size=0.2, random_state=42
)
X_train = X_train_3d.reshape(-1, n_features)
X_test = X_test_3d.reshape(-1, n_features)

y_train = np.repeat(y_train_1d, 3)
y_test = np.repeat(y_test_1d, 3)


clf = xgb.XGBClassifier(
    n_estimators=300,            
    learning_rate=0.03,         
    max_depth=6,                
    subsample=0.8,               
    colsample_bytree=0.7,       
    tree_method="hist",
    early_stopping_rounds=15,                     
)
clf.fit(X_train, y_train, eval_set=[(X_test, y_test)])


y_pred = clf.predict(X_test)
f1= f1_score(y_test,y_pred) 
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

print("\n" + "="*40)
print("         MATRIZ DE CONFUSÃO")
print("="*40)
print(f"Verdadeiros Positivos (TP): {tp}")
print(f"Verdadeiros Negativos (TN): {tn}")
print(f"Falsos Positivos (FP):      {fp}") 
print(f"Falsos Negativos (FN):      {fn}") 
print("-" * 40)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("f1:", f1)