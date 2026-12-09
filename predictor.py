import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import math

FEATURES = ['age','studytime','failures','absences','schoolsup','internet','health','G1','G2']
LABELS = dict(zip(FEATURES, ['Age','Weekly study time','Past failures','Absences','Educational support','Internet access','Health','Assessment 1','Assessment 2']))
STUDY = {1:'Less than 2 hours',2:'2–5 hours',3:'5–10 hours',4:'More than 10 hours'}
HEALTH = {1:'Very Poor',2:'Poor',3:'Average',4:'Good',5:'Very Good'}
DEFAULT = dict(age=20,studytime=1,failures=0,absences=0,schoolsup=0,internet=1,health=5,G1=14.0,G2=15.0)

def predict(model, inputs):
    return max(0., min(100., float(model.predict(pd.DataFrame([{k:inputs[k] for k in FEATURES}],columns=FEATURES))[0])*5))

def classify(score):
    level = next(label for threshold,label in [(80,'Excellent'),(70,'Very Good'),(60,'Good'),(50,'Average'),(33,'Below Average'),(0,'Poor')] if score>=threshold)
    return level, 'Pass' if score>=33 else 'Fail', 'High' if score<33 else 'Moderate' if score<50 else 'Low'

def recommendations(x, score):
    tips=[]
    if x['studytime']<=2: tips.append('Consider increasing weekly study time.')
    if x['absences']>5: tips.append('Improve class attendance where possible.')
    if min(x['G1'],x['G2'])<12: tips.append('Review weak topics and practice regularly.')
    if x['G2']<x['G1']: tips.append('Review recent assessment mistakes.')
    if x['failures']>0: tips.append('Seek guidance on previously difficult subjects.')
    if x['health']<=2: tips.append('Prioritize health and a balanced study routine.')
    if not x['schoolsup'] and score<50: tips.append('Consider seeking educational support.')
    return tips or ['Maintain your current study habits and consistent academic performance.']

def evaluate(dataset, saved_model):
    df=pd.read_csv(dataset,sep=';')
    X=df[FEATURES].copy()
    for k in ['schoolsup','internet']: X[k]=X[k].map({'yes':1,'no':0})
    X_train,X_test,y_train,y_test=train_test_split(X,df['G3'],test_size=.2,random_state=42)
    models={'Decision Tree':DecisionTreeRegressor(max_depth=5,random_state=42).fit(X_train,y_train), 'Saved Random Forest':saved_model,'KNN':make_pipeline(StandardScaler(),KNeighborsRegressor(n_neighbors=5)).fit(X_train,y_train)}
    rows=[]
    for name,model in models.items():
        p=model.predict(X_test)
        rows.append({'Model':name,'MAE (pp)':mean_absolute_error(y_test,p)*5,'RMSE (pp)':math.sqrt(mean_squared_error(y_test,p))*5,'R²':r2_score(y_test,p)})
    return df,pd.DataFrame(rows),len(X_train),len(X_test)
