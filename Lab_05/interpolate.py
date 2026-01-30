import numpy as np

def cubic_spline(x_vals, y_vals):
    x_vals = np.array(x_vals, dtype=np.float64)
    y_vals = np.array(y_vals, dtype=np.float64)

    n = len(x_vals)

    a = np.copy(y_vals)
    b = np.zeros(n - 1)
    c = np.zeros(n)
    d = np.zeros(n - 1)
    
    h = np.diff(x_vals)
    alpha = np.zeros(n - 1)
    
    for i in range(1, n - 1):
        alpha[i] = (3/h[i]) * (a[i+1] - a[i]) - (3/h[i-1]) * (a[i] - a[i-1])
    
    l = np.ones(n)
    mu = np.zeros(n - 1)
    z = np.zeros(n)
    
    l[0] = 1
    z[0] = 0
    for i in range(1, n - 1):
        l[i] = 2 * (x_vals[i+1] - x_vals[i-1]) - h[i-1] * mu[i-1]
        mu[i-1] = h[i] / l[i]
        z[i] = (alpha[i] - h[i-1] * z[i-1]) / l[i]
    
    l[n-1] = 1
    z[n-1] = 0
    
    for j in range(n-2, -1, -1):
        c[j] = z[j] - mu[j] * c[j+1]
    
    for i in range(n-1):
        b[i] = (a[i+1] - a[i]) / h[i] - h[i] * (c[i+1] + 2 * c[i]) / 3
        d[i] = (c[i+1] - c[i]) / (3 * h[i])
    
    return a, b, c, d, x_vals, h

def evaluate_spline(x, a, b, c, d, x_vals, h):
    if x < x_vals[0]:
        i = 0
        dx = x - x_vals[0]
        return a[i] + b[i] * dx + c[i] * dx**2 + d[i] * dx**3
    elif x > x_vals[-1]:
        i = len(x_vals) - 2
        dx = x - x_vals[i+1]
        return a[i+1] + b[i+1] * dx + c[i+1] * dx**2 + d[i+1] * dx**3
    else:
        i = np.searchsorted(x_vals, x) - 1
        dx = x - x_vals[i]
        return a[i] + b[i] * dx + c[i] * dx**2 + d[i] * dx**3

def cubic_spline_interpolate(x, x_vals, y_vals,):
    a, b, c, d, x_vals, h = cubic_spline(x_vals, y_vals)
    return evaluate_spline(x, a, b, c, d, x_vals, h)

