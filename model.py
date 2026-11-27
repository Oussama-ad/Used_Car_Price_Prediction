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

#fixing the fuel type feature 
df["fuel_type"]=df["fuel_type"].replace({"not supported":"Other" , "–":"Other"})
df["fuel_type"]=df["fuel_type"].fillna("Unknown")
print(df.groupby(df["fuel_type"])["price"].agg(["count","median"]))

# print(df[df["fuel_type"]=="Unknown"]["engine"].head(10)) # electrical cars !!! 
#we count how many fuels are hybrid or gasoline or disel or electric  to confirm whether to transform the unknown section to electrical or other fuel types 

uk= df[df["fuel_type"]=="Unknown"]["engine"]  
for word  in ["Gasoline", "Diesel", "Hybrid", "Electric"]: 
    print(uk.str.contains(word,na=False).sum())
#here we confirmed that 165 out of 170 cars in the unknown are  electrical     
# print(df.head())