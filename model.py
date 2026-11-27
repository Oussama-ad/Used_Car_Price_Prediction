from sklearn.linear_model import LinearRegression 
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix 
from sklearn.preprocessing import StandardScaler 
import pandas as pd 
import numpy as np 

# scaler = StandardScaler() ; 
# model= LinearRegression(); 
df= pd.read_csv('used_cars.csv') 


# print(df.head())  
# print(df.isna().sum())
# print(df.shape[0],df.shape[1])


#print(df["accident"].isna().sum()) # 113 nan values in the accident column 

#fixing the price feature ( our y )
df["price"]=df["price"].str.replace(r"[^\d]","",regex=True).astype(int) # we change the price type to integer and chages his format 

# fixing the accident feature  

# print(df.groupby(df["accident"].fillna("MISSING"))["price"].agg(["count","median"]))
df["accident"] = df["accident"].fillna("MISSING")
df["has_accident"]= ((df["accident"]=="None reported") | (df["accident"]=="MISSING") ).astype(int) 
df.drop(columns=["accident"],inplace=True) 

# fixing the milage feature 

df["milage"]=df["milage"].str.replace(r"[^\d]","",regex=True).astype(int)

#fixing the clean_title 
# print(df.groupby(df["clean_title"].fillna("MISSING"))["price"].agg(["count","median"])) # missing values median > Yes median 

df["clean_title_2"] = (df["clean_title"].fillna("MISSING")!="Yes").astype(int)
df.drop(columns=["clean_title"],inplace=True)

print(df.head())