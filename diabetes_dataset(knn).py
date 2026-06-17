import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

#Load data
df = pd.read_csv('diabetes/diabetes.csv')

#Changing zero to a value
cols = [
    'Glucose' ,                      
    'BloodPressure',                
    'SkinThickness',               
    'Insulin',                     
    'BMI'                          
]
for column in cols:
    df[column] = df[column].replace(0,np.nan)
    df[column] = df[column].fillna(df[column].median())

#Declaring x and y
x = df.drop(['Outcome'],axis = 1)
features_col = x.columns
y = df['Outcome'].values
x = x.astype(float).values

#Train and test
x_train,x_test,y_train,y_test = train_test_split(
    x,
    y,
    test_size = 0.2,
    random_state = 42
)

#Normalization
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

#finding best hypertunning
for k in range(1,21):
    model = KNeighborsClassifier(n_neighbors = k)
    model.fit(x_train,y_train)
    pred = model.predict(x_test)
    print(k,accuracy_score(y_test,pred))

#Model prediction
knn = KNeighborsClassifier(
    n_neighbors = 12,
    weights = 'uniform',
    algorithm = 'auto',
    p = 2
)
knn.fit(x_train,y_train)

#Evaluation
prediction = knn.predict(x_test)
accuracy = accuracy_score(
    y_test,prediction
)
confusion = confusion_matrix(
    y_test,prediction
)
classification = classification_report(
    y_test,prediction
)
print('accuracy_score:',accuracy)
print('confusion_matrix:',confusion)
print('classification_report:',classification)

new_patient = pd.DataFrame({
    'Pregnancies' : [1],
    'Glucose' : [120],
    'BloodPressure' : [70],
    'SkinThickness' : [25],
    'Insulin' : [80],
    'BMI' : [28.5],
    'DiabetesPedigreeFunction' : [0.5],
    'Age' : [30]
})
new_patient = new_patient.reindex(columns = features_col,fill_value = 0)
new_patient = scaler.transform(new_patient.values)
result = knn.predict(new_patient)
probability = knn.predict_proba(new_patient)

if result[0] == 1:
    print('Have Diabetes')
else:
    print('No Diabetes')
print('Probability:',probability)

sns.heatmap(confusion,
            annot=True,
            fmt='d',
            cmap = 'Blues')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()