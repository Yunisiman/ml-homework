import numpy as np
from numpy.linalg import LinAlgError
import scipy
from datetime import datetime
from collections import defaultdict
from time import perf_counter
from scipy.optimize import line_search
from scipy.linalg import cho_factor, cho_solve, solve_triangular


class LineSearchTool(object):
    """
    Line search tool for adaptively tuning the step size of the algorithm.

    method : String containing 'Wolfe', 'Armijo' or 'Constant'
        Method of tuning step-size.
        Must be be one of the following strings:
            - 'Wolfe' -- enforce strong Wolfe conditions;
            - 'Armijo" -- adaptive Armijo rule;
            - 'Constant' -- constant step size.
    kwargs :
        Additional parameters of line_search method:

        If method == 'Wolfe':
            c1, c2 : Constants for strong Wolfe conditions
            alpha_0 : Starting point for the backtracking procedure
                to be used in Armijo method in case of failure of Wolfe method.
        If method == 'Armijo':
            c1 : Constant for Armijo rule
            alpha_0 : Starting point for the backtracking procedure.
        If method == 'Constant':
            c : The step size which is returned on every step.
    """
    def __init__(self, method='Wolfe', **kwargs):
        self._method = method
        if self._method == 'Wolfe':
            self.c1 = kwargs.get('c1', 1e-4)
            self.c2 = kwargs.get('c2', 0.9)
            self.alpha_0 = kwargs.get('alpha_0', 1.0)
        elif self._method == 'Armijo':
            self.c1 = kwargs.get('c1', 1e-4)
            self.alpha_0 = kwargs.get('alpha_0', 1.0)
        elif self._method == 'Constant':
            self.c = kwargs.get('c', 1.0)
        else:
            raise ValueError('Unknown method {}'.format(method))

    def line_search(self, oracle, x_k, d_k, previous_alpha=None):
        """
        Finds the step size alpha for a given starting point x_k
        and for a given search direction d_k that satisfies necessary
        conditions for phi(alpha) = oracle.func(x_k + alpha * d_k).

        Parameters
        ----------
        oracle : BaseSmoothOracle-descendant object
            Oracle with .func_directional() and .grad_directional() methods implemented for computing
            function values and its directional derivatives.
        x_k : np.array
            Starting point
        d_k : np.array
            Search direction
        previous_alpha : float or None
            Starting point to use instead of self.alpha_0 to keep the progress from
             previous steps. If None, self.alpha_0, is used as a starting point.

        Returns
        -------
        alpha : float or None if failure
            Chosen step size
        """
        if self._method == 'Constant':
            return self.c
        if self._method == 'Wolfe':
            result = line_search(oracle.func, oracle.grad, x_k, d_k, c1=self.c1, c2=self.c2)
            alpha = result.alpha if hasattr(result, 'alpha') else result[0]
            if alpha is not None and np.isfinite(alpha) and alpha > 0:
                return float(alpha)
        alpha = self.alpha_0 if previous_alpha is None else previous_alpha
        f0 = oracle.func_directional(x_k, d_k, 0.)
        g0 = oracle.grad_directional(x_k, d_k, 0.)
        if f0 is None or g0 is None or not np.isfinite(f0) or not np.isfinite(g0) or not np.isfinite(alpha) or alpha <= 0 or g0 >= 0:
            return None
        for _ in range(1075):
            f = oracle.func_directional(x_k, d_k, alpha)
            if f is not None and np.isfinite(f) and f <= f0 + self.c1 * alpha * g0:
                return float(alpha)
            alpha *= 0.5
            if alpha == 0:
                break
        return None


def gradient_descent(oracle, x_0, tolerance=1e-5, max_iter=10000,
                     line_search_options=None, trace=False, display=False):
    """
    Gradien descent optimization method.

    Parameters
    ----------
    oracle : BaseSmoothOracle-descendant object
        Oracle with .func(), .grad() and .hess() methods implemented for computing
        function value, its gradient and Hessian respectively.
    x_0 : np.array
        Starting point for optimization algorithm
    tolerance : float
        Epsilon value for stopping criterion.
    max_iter : int
        Maximum number of iterations.
    line_search_options : dict or None
        Dictionary with line search options, e.g. {'method': 'Armijo', 'c1': 1e-4}.
        See LineSearchTool class for details.
    trace : bool
        If True, the progress information is appended into history dictionary during training.
        Otherwise None is returned instead of history.
    display : bool
        If True, debug information is displayed during optimization.
        Printing format and is up to a student and is not checked in any way.

    Returns
    -------
    x_star : np.array
        The point found by the optimization procedure
    message : string
        "success" or the description of error:
            - 'iterations_exceeded': if after max_iter iterations of the method x_k still doesn't satisfy
                the stopping criterion.
            - 'computational_error': in case of getting Infinity or None value during the computations.
    history : dictionary of lists or None
        Dictionary containing the progress information or None if trace=False.
        Dictionary has to be organized as follows:
            - history['time'] : list of floats, containing time in seconds passed from the start of the method
            - history['func'] : list of function values f(x_k) on every step of the algorithm
            - history['grad_norm'] : list of values Euclidian norms ||g(x_k)|| of the gradient on every step of the algorithm
            - history['x'] : list of np.arrays, containing the trajectory of the algorithm. ONLY STORE IF x.size <= 2

    Example:
    --------
    >> oracle = QuadraticOracle(np.eye(5), np.arange(5))
    >> x_opt, message, history = gradient_descent(oracle, np.zeros(5), line_search_options={'method': 'Armijo', 'c1': 1e-4})
    >> print('Found optimal point: {}'.format(x_opt))
       Found optimal point: [ 0.  1.  2.  3.  4.]
    """
    return _minimize(oracle, x_0, tolerance, max_iter, line_search_options, trace, display, False)


def newton(oracle, x_0, tolerance=1e-5, max_iter=100,
           line_search_options=None, trace=False, display=False):
    """
    Newton's optimization method.

    Parameters
    ----------
    oracle : BaseSmoothOracle-descendant object
        Oracle with .func(), .grad() and .hess() methods implemented for computing
        function value, its gradient and Hessian respectively. If the Hessian
        returned by the oracle is not positive-definite method stops with message="newton_direction_error"
    x_0 : np.array
        Starting point for optimization algorithm
    tolerance : float
        Epsilon value for stopping criterion.
    max_iter : int
        Maximum number of iterations.
    line_search_options : dict or None
        Dictionary with line search options, e.g. {'method': 'Armijo', 'c1': 1e-4}.
        See LineSearchTool class for details.
    trace : bool
        If True, the progress information is appended into history dictionary during training.
        Otherwise None is returned instead of history.
    display : bool
        If True, debug information is displayed during optimization.

    Returns
    -------
    x_star : np.array
        The point found by the optimization procedure
    message : string
        'success' or the description of error:
            - 'iterations_exceeded': if after max_iter iterations of the method x_k still doesn't satisfy
                the stopping criterion.
            - 'newton_direction_error': in case of failure of solving linear system with Hessian matrix (e.g. non-invertible matrix).
            - 'computational_error': in case of getting Infinity or None value during the computations.
    history : dictionary of lists or None
        Dictionary containing the progress information or None if trace=False.
        Dictionary has to be organized as follows:
            - history['time'] : list of floats, containing time passed from the start of the method
            - history['func'] : list of function values f(x_k) on every step of the algorithm
            - history['grad_norm'] : list of values Euclidian norms ||g(x_k)|| of the gradient on every step of the algorithm
            - history['x'] : list of np.arrays, containing the trajectory of the algorithm. ONLY STORE IF x.size <= 2

    Example:
    --------
    >> oracle = QuadraticOracle(np.eye(5), np.arange(5))
    >> x_opt, message, history = newton(oracle, np.zeros(5), line_search_options={'method': 'Constant', 'c': 1.0})
    >> print('Found optimal point: {}'.format(x_opt))
       Found optimal point: [ 0.  1.  2.  3.  4.]
    """
    return _minimize(oracle, x_0, tolerance, max_iter, line_search_options, trace, display, True)


def _valid(value):
    return value is not None and bool(np.all(np.isfinite(value)))


def _minimize(oracle, x_0, tolerance, max_iter, line_search_options, trace, display, use_newton):
    history = defaultdict(list) if trace else None
    ls = LineSearchTool(**(line_search_options or {}))
    x = np.array(x_0, dtype=float, copy=True)
    t0 = perf_counter()
    initial = None
    previous_alpha = None
    for k in range(max_iter + 1):
        if not _valid(x):
            return x, 'computational_error', history
        f, g = oracle.func(x), oracle.grad(x)
        if not _valid(f) or not _valid(g):
            return x, 'computational_error', history
        g = np.asarray(g, dtype=float).reshape(x.shape)
        norm = np.linalg.norm(g)
        if not np.isfinite(norm) or not np.isfinite(norm * norm):
            return x, 'computational_error', history
        if initial is None:
            initial = norm * norm
        if trace:
            history['time'].append(perf_counter() - t0)
            history['func'].append(f)
            history['grad_norm'].append(norm)
            if x.size <= 2:
                history['x'].append(x.copy())
        if display:
            print('iteration:', k, 'func:', f, 'grad_norm:', norm)
        if norm * norm <= tolerance * initial:
            return x, 'success', history
        if k == max_iter:
            return x, 'iterations_exceeded', history
        if use_newton:
            h = oracle.hess(x)
            if scipy.sparse.issparse(h):
                h = h.toarray()
            if not _valid(h):
                return x, 'computational_error', history
            try:
                h = np.asarray(h, dtype=float).reshape(x.size, x.size)
                if x.size > 8000:
                    disposable = bool(getattr(oracle,'hess_returns_new',False))
                    work = h if disposable else h.copy(order='F')
                    d = _blocked_cholesky_solve(work,-g)
                else:
                    d = cho_solve(cho_factor(h, lower=True), -g)
            except (LinAlgError, ValueError):
                return x, 'newton_direction_error', history
        else:
            d = -g
        if not _valid(d):
            return x, 'computational_error', history
        alpha = ls.line_search(oracle, x, d, previous_alpha=1.0 if use_newton else previous_alpha)
        if not _valid(alpha):
            return x, 'computational_error', history
        x = x + alpha * d
        previous_alpha = 2 * alpha
    return x, 'iterations_exceeded', history


def _blocked_cholesky_solve(h, rhs, block_size=512):
    """Exact dense LL^T factorization in blocks, in place.

    This is ordinary Cholesky, not incomplete Cholesky or a Hessian approximation.
    Diagonal blocks and complete trailing matrices are updated without truncation.
    The caller must pass a disposable Hessian or a private copy.
    """
    n = h.shape[0]
    for start in range(0,n,block_size):
        stop = min(start+block_size,n)
        diagonal = np.tril(cho_factor(h[start:stop,start:stop],lower=True,check_finite=False)[0])
        h[start:stop,start:stop] = diagonal
        if stop < n:
            panel = solve_triangular(diagonal,h[stop:,start:stop].T,lower=True,check_finite=False).T
            h[stop:,start:stop] = panel
            # Exact symmetric rank-b update; no truncation of rows or columns.
            h[stop:,stop:] -= panel @ panel.T
    y = np.empty(n,dtype=float)
    for start in range(0,n,block_size):
        stop = min(start+block_size,n)
        residual = rhs[start:stop] - h[start:stop,:start] @ y[:start]
        y[start:stop] = solve_triangular(h[start:stop,start:stop],residual,lower=True,check_finite=False)
    x = np.empty(n,dtype=float)
    for start in reversed(range(0,n,block_size)):
        stop = min(start+block_size,n)
        residual = y[start:stop] - h[stop:,start:stop].T @ x[stop:]
        x[start:stop] = solve_triangular(h[start:stop,start:stop].T,residual,lower=False,check_finite=False)
    return x
