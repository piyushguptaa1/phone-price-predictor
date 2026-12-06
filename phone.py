import pandas as pd
from sklearn.model_selection import  train_test_split
from sklearn.preprocessing import OneHotEncoder,StandardScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

phones = pd.read_csv("phones.csv")


x = phones.drop(columns="price_rs")
y = phones["price_rs"]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

num = ["age_months","ram_gb","storage_gb","buy_price"]
cat =["brand","condition","display","performance"]
binary = ["has_box","has_bill"]
enc=OneHotEncoder(drop="first",sparse_output=False)
cat_train=enc.fit_transform(x_train[cat])
cat_test=enc.transform(x_test[cat])
scaler=StandardScaler()
num_train=scaler.fit_transform(x_train[num])
num_test=scaler.transform(x_test[num])

def glue(num_part,cat_part,x_part):
  return pd.concat([
      pd.DataFrame(num_part,columns=num),
      pd.DataFrame(cat_part, columns=enc.get_feature_names_out()),
      x_part[binary].reset_index(drop=True)],axis=1
  )

train_ready=glue(num_train,cat_train,x_train)


test_ready=glue(num_test,cat_test,x_test)

model=LinearRegression()
model.fit(train_ready,y_train)
prediction=model.predict(test_ready)

print("MAE : ", round(mean_absolute_error(y_test,prediction),2))
print("R2 : ", round(r2_score(y_test,prediction),3))

