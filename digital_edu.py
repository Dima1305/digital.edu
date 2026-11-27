
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import SGDClassifier


df = pd.read_csv('digitaledu-2025/train.csv')
df_test = pd.read_csv('digitaledu-2025/test.csv')
ID = df_test['id']

def clear_language(value):     
    value_count = value.count(';')
    value_count += 1
    return value_count

def is_english(value):
    if 'English' in value:
        return  1
    else:
        return 0
    
def clean_education_status(value):
    if value == "Undergraduate applicant":
        return 0
    if value == "Student (Bachelor's)":
        return 1
    if value == "Student (Specialist)":
        return 2
    if value == "Student (Master's)":
        return 3
    if value == "Alumnus (Bachelor's)":
        return 4
    if value == "Alumnus (Master's)":
        return 5
    if value == "Alumnus (Specialist)":
        return 6
    if value == "PhD":
        return 7
    if value == "Candidate of Sciences":
        return 8
    return -1
 
def clean_occupation_type(value):
    if value == 'university':
        return 1
    if value == 'work':
        return 2
    return 0



df['lang_english'] = df['langs'].apply(is_english)
df_test['lang_english'] = df_test['langs'].apply(is_english)

df = df.drop(['has_photo', 'has_mobile', 'people_main', 'life_main', 'followers_count', 'graduation', 'city', 'last_seen',
'career_start', 'career_end', 'id', 'bdate', 'relation', 'education_form', 'occupation_name', 'langs' ], axis = 1)
df['occupation_type'] = df['occupation_type'].apply(clean_occupation_type)
df['education_status'] = df['education_status'].apply(clean_education_status)

df_test = df_test.drop(['has_photo', 'has_mobile', 'people_main', 'life_main', 'followers_count', 'graduation', 'city', 'last_seen',
'career_start', 'career_end', 'id', 'bdate', 'relation', 'education_form', 'occupation_name', 'langs' ], axis = 1)
df_test['occupation_type'] = df_test['occupation_type'].apply(clean_occupation_type)
df_test['education_status'] = df_test['education_status'].apply(clean_education_status)



df_test.info()

y = df['result']
x = df.drop('result', axis = 1)
'''x_train, x_test, y_train, y_test = #train_test_split(x, y, test_size = 0.4, random_state=42, stratify=y,)
geuss = GaussianNB(priors=[0.3, 0.7])
geuss.fit(x_train, y_train)
y_pred_gaus = geuss.predict(x_test)
print('Правильно предсказанные исходы GaussianNB:', round(100*accuracy_score(y_test, y_pred_gaus), 4), '%')
print('Confusion Matrix для GaussianNB:', confusion_matrix(y_test, y_pred_gaus))

dummy = DummyClassifier(strategy='most_frequent')  # "most_frequent"/"uniform"/"stratified"
dummy.fit(x_train, y_train)
y_pred_dummy = dummy.predict(x_test)
print('Правильно предсказанные исходы DummyClassifier:', round(100*accuracy_score(y_test, y_pred_dummy), 4), '%')
print('Confusion Matrix для DummyClassifier:', confusion_matrix(y_test, y_pred_dummy))'''

derevo = DecisionTreeClassifier(random_state=42, max_depth=3, min_samples_leaf=5, class_weight='balanced')
derevo.fit(x, y)
y_pred_derevo = derevo.predict(df_test)
result = pd.DataFrame({'id': ID, 'result': y_pred_derevo})

result.to_csv('result.csv', index = False)

'''sc = StandardScaler()
x_train = sc.fit_transform(x_train)
x_test = sc.transform(x_test)

cs_1 = KNeighborsClassifier(n_neighbors = 5)
cs_1.fit(x_train, y_train)
y_pred = cs_1.predict(x_test)
print('Правильно предсказанные исходы KNN:', round(100*accuracy_score(y_test, y_pred), 4), '%')
print('Confusion Matrix для KNN:', confusion_matrix(y_test, y_pred))

spusk = SGDClassifier(random_state=42)
spusk.fit(x_train, y_train)
y_pred_spusk = spusk.predict(x_test)
print('Правильно предсказанные исходы SGDClassifier:', round(100*accuracy_score(y_test, y_pred_spusk), 4), '%')
print('Confusion Matrix для SGDClassifier:', confusion_matrix(y_test, y_pred_spusk))'''


#percent = accuracy_score(y_test, y_pred)*100


