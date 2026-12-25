import pandas as pd
import numpy as np
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import pickle, os

fpath = 'data/raw/adults.csv'
df_raw = pd.read_csv(fpath)
df = df_raw.drop(['fnlwgt', 'education_num'], axis=1)
col_names = df.columns

for c in col_names:
    df = df.replace("?", np.nan)
df = df.apply(lambda x: x.fillna(x.value_counts().index[0]))

df.replace(['Divorced', 'Married-AF-spouse',
            'Married-civ-spouse', 'Married-spouse-absent',
            'Never-married', 'Separated', 'Widowed'],
           ['divorced', 'married', 'married', 'married',
            'not married', 'not married', 'not married'], inplace=True)

category_col = ['workclass', 'race', 'education', 'marital_status', 'occupation',
                'relationship', 'sex', 'native_country', 'class']
labelEncoder = preprocessing.LabelEncoder()

mapping_dict = {}
for col in category_col:
    df[col] = labelEncoder.fit_transform(df[col])
    le_name_mapping = dict(zip(labelEncoder.classes_, labelEncoder.transform(labelEncoder.classes_)))
    mapping_dict[col] = le_name_mapping

X = df.values[:, 0:12]
Y = df.values[:, 12]
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size = 0.3, random_state = 100)

dt_clf_gini = DecisionTreeClassifier(criterion = "entropy", random_state = 100, max_depth = 10, min_samples_leaf = 5)
dt_clf_gini.fit(X_train, y_train)
y_pred_gini = dt_clf_gini.predict(X_test)
acc = accuracy_score(y_test, y_pred_gini)*100

print ("Decision Tree using Entropy\nAccuracy is ", acc )
print ("F1 is ", f1_score(y_test, y_pred_gini)*100 )
print ("ROC-AUC is ", round(roc_auc_score(y_test, dt_clf_gini.predict_proba(X_test)[:, 1]), 4))

with open("model.pkl", "wb") as f:
    model = pickle.dump(dt_clf_gini, f)
