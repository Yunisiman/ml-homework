import numpy as np

class my_PCA:
    def __init__(self, n_components=None):
        self.n_components = n_components
        self.components_ = self.explained_variance_ = self.mean_ = None
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] < 2: raise ValueError('Нужно не менее двух объектов')
        self.mean_ = X.mean(axis=0)
        U, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)
        k = len(S) if self.n_components is None else self.n_components
        if not 1 <= k <= len(S): raise ValueError('Некорректное число компонент')
        self.components_ = Vt[:k]
        self.explained_variance_ = S[:k]**2 / (len(X)-1)
        return self
    def transform(self, X):
        return (np.asarray(X) - self.mean_) @ self.components_.T
    def fit_transform(self, X):
        return self.fit(X).transform(X)

class my_kNN:
    def __init__(self, n_neighbors=5):
        self.n_neighbors = n_neighbors
        self.X_train = self.y_train = None
    def fit(self, X, y):
        self.X_train = np.asarray(X, dtype=np.float64)
        self.y_train = np.asarray(y).ravel()
        if len(self.X_train) != len(self.y_train) or not 1 <= self.n_neighbors <= len(self.y_train):
            raise ValueError('Некорректные данные или число соседей')
        self.classes_, self._encoded = np.unique(self.y_train, return_inverse=True)
        self._norms = np.einsum('ij,ij->i', self.X_train, self.X_train)
        return self
    def kneighbors(self, X, n_neighbors=None):
        k = self.n_neighbors if n_neighbors is None else n_neighbors
        if not 1 <= k <= len(self.y_train): raise ValueError('Некорректное число соседей')
        X = np.asarray(X, dtype=np.float64)
        result = []
        batch = max(1, min(256, 2000000 // len(self.X_train)))
        for start in range(0, len(X), batch):
            q = X[start:start+batch]
            d = np.einsum('ij,ij->i', q, q)[:,None] + self._norms - 2*q @ self.X_train.T
            np.maximum(d, 0, out=d)
            result.append(np.argsort(d, axis=1, kind='stable')[:, :k])
        return np.vstack(result) if result else np.empty((0,k),dtype=int)
    def vote(self, neighbors, k=None):
        k = self.n_neighbors if k is None else k
        votes = self._encoded[neighbors[:,:k]]
        return self.classes_[np.array([np.bincount(v,minlength=len(self.classes_)).argmax() for v in votes],dtype=int)]
    def predict(self, X):
        return self.vote(self.kneighbors(X))
