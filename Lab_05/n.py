def cubic_spline_interpоlate(x, x_vals, y_vals):
    from scipy.interpolate import CubicSpline
    cs = CubicSpline(x_vals, y_vals, extrapolate=True)
    return cs(x)