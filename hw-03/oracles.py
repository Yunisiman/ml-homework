import numpy as np
import scipy
from scipy.special import expit


class BaseSmoothOracle(object):
    """
    Base class for implementation of oracles.
    """
    def func(self, x):
        """
        Computes the value of function at point x.
        """
        raise NotImplementedError('Func oracle is not implemented.')

    def grad(self, x):
        """
        Computes the gradient at point x.
        """
        raise NotImplementedError('Grad oracle is not implemented.')
    
    def hess(self, x):
        """
        Computes the Hessian matrix at point x.
        """
        raise NotImplementedError('Hessian oracle is not implemented.')
    
    def func_directional(self, x, d, alpha):
        """
        Computes phi(alpha) = f(x + alpha*d).
        """
        return np.squeeze(self.func(x + alpha * d))

    def grad_directional(self, x, d, alpha):
        """
        Computes phi'(alpha) = (f(x + alpha*d))'_{alpha}
        """
        return np.squeeze(self.grad(x + alpha * d).dot(d))


class QuadraticOracle(BaseSmoothOracle):
    """
    Oracle for quadratic function:
       func(x) = 1/2 x^TAx - b^Tx.
    """

    def __init__(self, A, b):
        if not scipy.sparse.isspmatrix_dia(A) and not np.allclose(A, A.T):
            raise ValueError('A should be a symmetric matrix.')
        self.A = A
        self.b = b

    def func(self, x):
        return 0.5 * np.dot(self.A.dot(x), x) - self.b.dot(x)

    def grad(self, x):
        return self.A.dot(x) - self.b

    def hess(self, x):
        return self.A 


class LogRegL2Oracle(BaseSmoothOracle):
    """
    Oracle for logistic regression with l2 regularization:
         func(x) = 1/m sum_i log(1 + exp(-b_i * a_i^T x)) + regcoef / 2 ||x||_2^2.

    Parameters
    ----------
        A : np.array or scipy.sparse.csr_matrix of shape (m, n)
            Feature matrix (training sample).
        b : np.array of shape (m,)
            Labels vector with values in {-1, 1}.
        regcoef : float
            Regularization coefficient.
    """
    hess_returns_new = True

    def __init__(self, A, b, regcoef):
        self.A = A
        self.b = b
        self.regcoef = regcoef
        self._m = A.shape[0]

    def func(self, x):
        z = self.b * np.asarray(self.A @ x).ravel()
        return np.logaddexp(0., -z).mean() + self.regcoef * np.dot(x, x) / 2

    def grad(self, x):
        z = self.b * np.asarray(self.A @ x).ravel()
        return -np.asarray(self.A.T @ (self.b * expit(-z))).ravel() / self._m + self.regcoef * x

    def hess(self, x):
        z = self.b * np.asarray(self.A @ x).ravel()
        weights = expit(z) * expit(-z)
        if scipy.sparse.issparse(self.A) and self.A.nnz / (self.A.shape[0]*self.A.shape[1]) <= 0.15:
            # Exact blocked Gram matrix; bound temporary memory without approximation.
            if x.size > 5000:
                h = np.empty((x.size,x.size), dtype=float, order='F')
                for start in range(0,x.size,256):
                    stop = min(start+256,x.size)
                    block = self.A[:,start:stop].multiply(weights[:,None])
                    h[:,start:stop] = (self.A.T @ block).toarray()
            else:
                h = (self.A.T @ self.A.multiply(weights[:,None])).toarray()
        else:
            a = self.A.toarray() if scipy.sparse.issparse(self.A) else self.A
            h = a.T @ (a * weights[:,None])
        h /= self._m
        h.flat[::x.size+1] += self.regcoef
        return h


def grad_finite_diff(func, x, eps=1e-8):
    """
    Returns approximation of the gradient using finite differences:
        result_i := (f(x + eps * e_i) - f(x)) / eps,
        where e_i are coordinate vectors:
        e_i = (0, 0, ..., 0, 1, 0, ..., 0)
                          >> i <<
    """
    x = np.asarray(x, dtype=float)
    f0 = func(x)
    result = np.empty(x.size)
    for i in range(x.size):
        p = x.copy(); p[i] += eps
        result[i] = (func(p) - f0) / eps
    return result


def hess_finite_diff(func, x, eps=1e-5):
    """
    Returns approximation of the Hessian using finite differences:
        result_{ij} := (f(x + eps * e_i + eps * e_j)
                               - f(x + eps * e_i) 
                               - f(x + eps * e_j)
                               + f(x)) / eps^2,
        where e_i are coordinate vectors:
        e_i = (0, 0, ..., 0, 1, 0, ..., 0)
                          >> i <<
    """
    x = np.asarray(x, dtype=float)
    f0 = func(x)
    shifts = np.eye(x.size) * eps
    values = [func(x + d) for d in shifts]
    result = np.empty((x.size, x.size))
    for i in range(x.size):
        for j in range(i, x.size):
            result[i, j] = result[j, i] = (func(x + shifts[i] + shifts[j]) - values[i] - values[j] + f0) / eps**2
    return result
