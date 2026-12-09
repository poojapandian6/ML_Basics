import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier

# Simple dataset
X = pd.DataFrame({
    "Study_Hours": [1, 2, 3, 4, 5, 6, 7, 8],
    "Attendance":  [50, 55, 60, 65, 70, 75, 80, 85]
})

y = ["No", "No", "No", "Yes", "Yes", "Yes", "Yes", "Yes"]

# AdaBoost with decision stumps
model = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),
    n_estimators=5,
    random_state=42
)

model.fit(X, y)

print("Final prediction:", model.predict([[3.5, 62]]))
