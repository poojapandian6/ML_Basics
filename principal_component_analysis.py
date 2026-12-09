import numpy as np

X = np.array([
    [10, 6, 20, 100],
    [11, 4, 22, 110],
    [8,  5, 18, 90],
    [3,  3,  8,  40],
    [2,  2.8, 7, 35],
    [1,  1,  5, 25]
])
from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
X_scaled=scaler.fit_transform(X)
from sklearn.decomposition import PCA
pca=PCA(n_components=2)
X_pca=pca.fit_transform(X_scaled)
print(X_pca)
print(pca.explained_variance_ratio_)

import matplotlib.pyplot as plt

plt.scatter(X_pca[:, 0], X_pca[:, 1])

plt.xlabel("PC1")
plt.ylabel("PC2")

plt.show()
