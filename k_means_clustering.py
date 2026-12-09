import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

X = np.array([
    [1, 2],
    [2, 1],
    [2, 3],
    [8, 8],
    [9, 7],
    [8, 9]
])

model = KMeans(n_clusters=2, random_state=42)
model.fit(X)

print(model.labels_)          
print(model.cluster_centers_) 
print(model.inertia_)         
