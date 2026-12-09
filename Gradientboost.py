from sklearn.ensemble import GradientBoostingRegressor

X=[[1],[2],[3],[4],[4]]
y=[10,20,30,40,50]

model=GradientBoostingRegressor(n_estimators=3,learning_rate=0.1,
                             max_depth=1,
                             random_state=42)

model.fit(X,y)

pred=model.predict([[6]])
print(pred)

for i, tree in enumerate(model.estimators_.ravel()):
    print("Tree", i + 1)
    print("Prediction:", tree.predict([[6]]))
