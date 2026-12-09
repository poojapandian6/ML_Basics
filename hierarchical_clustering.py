import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram,linkage
from sklearn.cluster import AgglomerativeClustering
X=np.array([[2],[3],[10],[11]])
Z=linkage(X,method='single')
dendrogram(Z)
plt.show()
