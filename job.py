import pandas as pd
# from ydata_profiling import ProfileReport
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,OrdinalEncoder,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV,RandomizedSearchCV
from lazypredict.Supervised import LazyRegressor

data = pd.read_csv("StudentScore.xls")

target = "writing score"
x = data.drop(target,axis=1)
y = data[target]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)


#xử lý dữ liệu bị thiếu dạng số (reading and math)(
num_transformer = Pipeline(steps=[
    ("imputer",SimpleImputer(missing_values=-1,strategy="median")),
    ("scaler",StandardScaler())
])

#xử lý dữ liêu bị thiếu dạng chữ (ordinal) ("parental level of education","gender","lunch","test preparation course")
education_values = ["some high school","high school","some college","associate's degree","bachelor's degree",
                    "master's degree"]
gender_values = ["male","female"]
lunch_values = x_train["lunch"].unique()
test_values = x_train["test preparation course"].unique()
ord_transformer = Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("encoder",OrdinalEncoder(categories=[education_values,gender_values,lunch_values,test_values]))
])

#(norminal)("race/ethnicity")
nom_transformer = Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("encoder",OneHotEncoder(sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ("num_feature",num_transformer,["reading score","math score"]),
    ("ord_feature",ord_transformer,["parental level of education","gender","lunch","test preparation course"]),
    ("nom_feature",nom_transformer,["race/ethnicity"]),
])

reg = Pipeline(steps=[
    ("preprocessor",preprocessor),
    ("model",RandomForestRegressor()),
])


#linear regression
# mean absolute error:3.2039447691582152
# mean square error:14.980822041816769
# R2:0.9378432907399291

#random forest
# mean absolute error:3.6273416666666667
# mean square error:20.344840672777778
# R2:0.915587

params = {
    "preprocessor__num_feature__imputer__strategy":["median","mean"],
    "model__n_estimators":[100,200,300],
    "model__criterion":["poisson", "absolute_error", "squared_error"],
    "model__max_depth":[None,2,5]
}
grid_search = GridSearchCV(estimator=reg,param_grid=params,cv=5,scoring="r2",verbose=2,n_jobs=6)
grid_search.fit(x_train,y_train)
print(grid_search.best_score_)
print(grid_search.best_params_)
y_predict = grid_search.predict(x_test)
print("mean absolute error:{}".format(mean_absolute_error(y_test,y_predict)))
print("mean square error:{}".format(mean_squared_error(y_test,y_predict)))
print("R2:{}".format(r2_score(y_test,y_predict)))

# reg = LazyClassifier(verbose=0,ignore_warnings=True, custom_metric=None)
# models,predictions = reg.fit(x_train, x_test, y_train, y_test)
# print(models) 

