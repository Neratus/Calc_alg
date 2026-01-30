import numpy as np

def read_data(filename):
    with open(filename, 'r') as file:
        lines = file.readlines()
    
    x_vals = np.array([0, 1, 2, 3, 4])
    y_vals = np.array([0, 1, 2, 3, 4])
    z_vals = np.array([0, 1, 2, 3, 4])
    
    f_values = np.zeros((5, 5, 5))
    
    z_index = -1
    row = 0
    for line in lines:
        line = line.strip()
        if line.startswith("z="):
            z_index += 1
            row = 0
        elif line and not line.startswith("y\\x"):
            values = list(map(int, line.split()))
            f_values[z_index, row, :] = values[1:]
            row += 1
    
    return x_vals, y_vals, z_vals, f_values

def find_nearest_points(x, y, z, x_interp, y_interp, z_interp, n_x, n_y, n_z):
    def get_nearest_points(values, interp_value, n_points):
        index = min(range(len(values)), key=lambda i: abs(values[i] - interp_value))
        left = max(0, index - n_points // 2)
        right = min(len(values), left + n_points + 1)
        return values[left:right]

    nearest_x = get_nearest_points(x, x_interp, n_x)
    nearest_y = get_nearest_points(y, y_interp, n_y)
    nearest_z = get_nearest_points(z, z_interp, n_z)

    return nearest_x, nearest_y, nearest_z

# Функция для интерполяции полиномом Ньютона
def newton_interpolation(x, y, x_interp, degree):
    n = min(degree, len(x))
    div_diff = [[0] * n for _ in range(n)]
    
    # Заполняем таблицу разделённых разностей
    for i in range(n):
        div_diff[i][0] = y[i]
        
    for j in range(1, n):
        for i in range(n - j):
            div_diff[i][j] = (div_diff[i+1][j-1] - div_diff[i][j-1]) / (x[i+j] - x[i])
    
    # Вычисление интерполяции
    result = div_diff[0][0]
    product_term = 1
    for j in range(1, n):
        product_term *= (x_interp - x[j-1])
        result += div_diff[0][j] * product_term
    
    return result

# Кубическая интерполяция (сплайн)
def cubic_spline_interpolation(x, y, x_interp):
    n = len(x)
    
    # Шаг 1: Вычисление разностей
    h = np.diff(x)
    alpha = np.zeros(n-1)
    for i in range(1, n-1):
        alpha[i] = (3 / h[i]) * (y[i+1] - y[i]) - (3 / h[i-1]) * (y[i] - y[i-1])
    
    # Шаг 2: Решение системы для коэффициентов сплайна
    l = np.ones(n)
    mu = np.zeros(n)
    z = np.zeros(n)
    
    l[0] = 1
    z[0] = 0
    for i in range(1, n-1):
        l[i] = 2 * (x[i+1] - x[i-1]) - h[i-1] * mu[i-1]
        mu[i] = h[i] / l[i]
        z[i] = (alpha[i] - h[i-1] * z[i-1]) / l[i]
    
    l[n-1] = 1
    z[n-1] = 0
    
    # Шаг 3: Вычисление коэффициентов для сплайнов
    c = np.zeros(n)
    b = np.zeros(n-1)
    d = np.zeros(n-1)
    
    for j in range(n-2, -1, -1):
        c[j] = z[j] - mu[j] * c[j+1]
        b[j] = (y[j+1] - y[j]) / h[j] - h[j] * (c[j+1] + 2 * c[j]) / 3
        d[j] = (c[j+1] - c[j]) / (3 * h[j])
    
    # Шаг 4: Вычисление интерполяции для x_interp
    for i in range(n-1):
        if x_interp >= x[i] and x_interp <= x[i+1]:
            dx = x_interp - x[i]
            return y[i] + b[i]*dx + c[i]*dx**2 + d[i]*dx**3
    return None

# Многомерная интерполяция с возможностью смешанного метода
def interpolate_3d(x_vals, y_vals, z_vals, f_values, x_interp, y_interp, z_interp, method_x='newton', method_y='cubic', method_z='newton', n_x=3, n_y=3, n_z=3):
    # Интерполяция по Z
    f_xy = []
    for i in range(len(z_vals)):
        # Выбираем метод для интерполяции по X
        if method_x == "newton":
            f_xy.append([newton_interpolation(x_vals, f_values[i, j, :], x_interp, n_x) for j in range(len(y_vals))])  # Используем n_x
        else:
            f_xy.append([cubic_spline_interpolation(x_vals, f_values[i, j, :], x_interp) for j in range(len(y_vals))])

    # Интерполяция по Y
    f_x = []
    for i in range(len(y_vals)):
        # Выбираем метод для интерполяции по Z
        if method_z == "newton":
            f_x.append(newton_interpolation(z_vals, [f_xy[j][i] for j in range(len(z_vals))], z_interp, n_z))  # Используем n_z
        else:
            f_x.append(cubic_spline_interpolation(z_vals, [f_xy[j][i] for j in range(len(z_vals))], z_interp))

    # Интерполяция по X
    if method_y == "newton":
        result = newton_interpolation(y_vals, f_x, y_interp, n_y)  # Используем n_y
    else:
        result = cubic_spline_interpolation(y_vals, f_x, y_interp)
    
    return result

filename = "/tests/data.txt"
x_vals, y_vals, z_vals, f_values = read_data(filename)

x_interp, y_interp, z_interp = list(map(float, input("Введите значения точки (x y z) через пробел: ").split()))
n_x, n_y, n_z = list(map(int, input("Введите степени полиномов (n_x n_y n_z) через пробел: ").split()))

nearest_x, nearest_y, nearest_z = find_nearest_points(x_vals, y_vals, z_vals, x_interp, y_interp, z_interp, n_x, n_y, n_z)
result_newton = interpolate_3d(nearest_x, nearest_y, nearest_z, f_values, x_interp, y_interp, z_interp, method_x='newton', method_y='newton', method_z='newton', n_x=n_x, n_y=n_y, n_z=n_z)
result_spline = interpolate_3d(x_vals, y_vals, z_vals, f_values, x_interp, y_interp, z_interp, method_x='cubic', method_y='cubic', method_z='cubic')
result_mixed = interpolate_3d(x_vals, y_vals, z_vals, f_values, x_interp, y_interp, z_interp, method_x='cubic', method_y='newton', method_z='cubic', n_x=n_x, n_y=n_y, n_z=n_z)

print(f"Результат интерполяции по методу Ньютона в точке ({x_interp}, {y_interp}, {z_interp}): \n {result_newton:.6f}")
print(f"Результат интерполяции по кубическому сплайну в точке ({x_interp}, {y_interp}, {z_interp}):{result_spline:.6f}")
print(f"Результат смешанной интерполяции в точке ({x_interp}, {y_interp}, {z_interp}): \n {result_mixed:.6f}")
