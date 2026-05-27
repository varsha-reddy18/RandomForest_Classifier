import pandas as pd
import joblib 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

df=pd.read_csv("../data/heart.csv")

x=df.drop("target",axis=1)
y=df['target']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

scaler=StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

model=RandomForestClassifier(
    max_depth=10,
    criterion='entropy',
    min_samples_split=2,
    random_state=42
)

model.fit(x_train,y_train)

joblib.dump(scaler,"../models/scaler.pkl")

joblib.dump(model,"../models/random.pkl")
print("Model saved succesfully")