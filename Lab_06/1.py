from tabulate import tabulate
# == Разностные производные == #

# Односторонняя (вперёд) разностная производная
def one_sided_diff(X, Y):
    if len(X) != len(Y):
        raise ValueError("X и Y должны иметь одинаковую длину")
    diffs = [(Y[i + 1] - Y[i]) / (X[i + 1] - X[i]) for i in range(len(X) - 1)]
    diffs.append((Y[-1] - Y[-2]) / (X[-1] - X[-2]))  # правая разность для последней точки
    return diffs

# Центральная разностная производная (с краевыми аппроксимациями 2-го порядка)
def central_diff(X, Y):
    if len(X) != len(Y):
        raise ValueError("X и Y должны иметь одинаковую длину")
    diffs = [(-3 * Y[0] + 4 * Y[1] - Y[2]) / (X[2] - X[0])]  # левая граница
    diffs += [(Y[i + 1] - Y[i - 1]) / (X[i + 1] - X[i - 1]) for i in range(1, len(X) - 1)]  # центр
    diffs.append((Y[-3] - 4 * Y[-2] + 3 * Y[-1]) / (X[-1] - X[-3]))  # правая граница
    return diffs


def runge_diff(X, Y, p=1): 
    if len(X) != len(Y):
        raise ValueError("X и Y должны иметь одинаковую длину")
    n = len(X)
    if n < 3:
        raise ValueError("Нужно хотя бы 3 точки")

    diffs = []

    for i in range(n):
        if i + 2 < n:
            D_h = (Y[i+1] - Y[i]) / (X[i+1] - X[i])

            D_2h = (Y[i+2] - Y[i]) / (X[i+2] - X[i])

            D_runge = D_h + (D_h - D_2h) / (2**p - 1)
            diffs.append(D_runge)
        elif i - 2 >= 0:
            D_h = (Y[i] - Y[i-1]) / ( X[i] - X[i-1])

            D_2h = (Y[i] - Y[i-2]) / (X[i] - X[i-2])

            D_runge = D_h + (D_h - D_2h) / (2**p - 1)
            diffs.append(D_runge)

    return diffs


def levelling_diff(X, Y):
    if len(X) != len(Y):
        raise ValueError("X и Y должны иметь одинаковую длину")
    
    u = [1 / x for x in X]  # u = 1/x
    v = [1 / y for y in Y]  # v = 1/y
    
    diffs = []

    for i in range(len(Y) - 1):
        delta_v = v[i + 1] - v[i]
        delta_u = u[i + 1] - u[i]
        coeff = (Y[i] ** 2) / (X[i] ** 2)
        diff_i = coeff * (delta_v / delta_u)
        diffs.append(diff_i)

    i = len(Y) - 1
    delta_v = v[i] - v[i - 1]
    delta_u = u[i] - u[i - 1]
    coeff = (Y[i] ** 2) / (X[i] ** 2)
    diff_i = coeff * (delta_v / delta_u)
    diffs.append(diff_i)
    
    return diffs



# Вторая производная (вторая разностная формула)
def second_derivative(X, Y):
    if len(X) != len(Y):
        raise ValueError("X и Y должны иметь одинаковую длину")
    diffs = [(Y[2] - 2 * Y[1] + Y[0]) / ((X[2] - X[1]) * (X[1] - X[0]))]  # левая граница
    diffs += [(Y[i + 1] - 2 * Y[i] + Y[i - 1]) / ((X[i + 1] - X[i]) * (X[i] - X[i - 1]))
              for i in range(1, len(X) - 1)]
    diffs.append((Y[-3] - 2 * Y[-2] + Y[-1]) / ((X[-3] - X[-2]) * (X[-2] - X[-1])))  # правая граница
    return diffs

# == Данные == #
X = [1, 2, 3, 4, 5, 6]
Y = [0.571, 0.889, 1.091, 1.231, 1.333, 1.412]

# == Вычисление производных == #
Y_one_side = [f"{v:.4f}" for v in one_sided_diff(X, Y)]
Y_central = [f"{v:.4f}" for v in central_diff(X, Y)]
Y_runge = [f"{v:.4f}" for v in runge_diff(X, Y)]
Y_levelled = [f"{v:.4f}" for v in levelling_diff(X, Y)]
Y_second = [f"{v:.4f}" for v in second_derivative(X, Y)]

# == Таблица результатов == #
headers = [
    "X", "Y",
    "Односторонняя\nразностная",
    "Центральная\nразностная",
    "2-я формула\nРунге",
    "Выравнивающие\nпеременные",
    "2-я разностная\nпроизводная"
]

rows = list(zip(X, Y, Y_one_side, Y_central, Y_runge, Y_levelled, Y_second))

print(tabulate(rows, headers=headers, tablefmt="fancy_grid"))
