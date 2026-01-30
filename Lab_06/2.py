import math
import numpy as np
import matplotlib.pyplot as plt

# --- Параметры задачи -----------------------------------------------------
def read_parameters():
    try:
        print("Введите параметры краевых условий:")
        alpha = float(input("α (u'(0) = α): "))
        beta  = float(input("β (u'(1) = β·u(1) + γ): "))
        gamma = float(input("γ (u'(1) = β·u(1) + γ): "))
        N     = int(input("Число узлов сетки (N ≥ 2): "))
        if N < 2:
            raise ValueError("N должно быть ≥ 2")
        return alpha, beta, gamma, N
    except ValueError as e:
        print(f"Ошибка ввода: {e}")
        exit()

# --- Коэффициенты ОДУ -----------------------------------------------------
def p(x):      return -2.0 * x**2
def q(x):      return 4.0
def f_rhs(x):  return 2.0 * x + math.exp(-x)

# --- Метод прогонки -------------------------------------------------------
def thomas_algorithm(A, B, C, F):
    n = len(F)
    P = np.zeros(n)
    Q = np.zeros(n)

    P[0] = -C[0] / B[0]
    Q[0] = F[0] / B[0]

    for i in range(1, n):
        denom = B[i] + A[i] * P[i - 1]
        P[i] = -C[i] / denom
        Q[i] = (F[i] - A[i] * Q[i - 1]) / denom

    delta = np.zeros(n)
    delta[-1] = Q[-1]
    for i in range(n - 2, -1, -1):
        delta[i] = P[i] * delta[i + 1] + Q[i]

    return delta

# --- Основной численный метод ---------------------------------------------
def solve_bvp(alpha, beta, gamma, N, eps=1e-6, max_iter=100):
    L = 1.0
    h = L / N
    x = np.linspace(0, L, N + 1)
    M = N + 1

    u = np.full(M, 1)  # начальное приближение

    for iteration in range(max_iter):
        A = np.zeros(M)
        B = np.zeros(M)
        C = np.zeros(M)
        F = np.zeros(M)

        # Левая граница: u'(0) = alpha
        B[0] = -1.0 / h
        C[0] =  1.0 / h
        F[0] = alpha - (-u[0]/h + u[1]/h)

        # Внутренние узлы
        for i in range(1, N):
            xi = x[i]
            A[i] = 1/h**2 - p(xi)/(2*h)
            B[i] = -2/h**2 + q(xi)
            C[i] = 1/h**2 + p(xi)/(2*h)
            F[i] = f_rhs(xi) - (
                (u[i-1] - 2*u[i] + u[i+1])/h**2 + 
                p(xi)*(u[i+1] - u[i-1])/(2*h) + 
                q(xi)*u[i]
            )

        # Правая граница: u'(1) = βu(1) + γ
        A[N] = -1.0 / h
        B[N] =  1.0 / h - beta
        F[N] = gamma + beta * u[N] - (-u[N - 1]/h + u[N]/h)

        # Решение системы методом прогонки
        delta = thomas_algorithm(A, B, C, F)
        u_new = u + delta

        rel_diff = np.max(np.abs(delta)) / (np.max(np.abs(u_new)) + 1e-12)
        if rel_diff < eps:
            print(f"Сошлось за {iteration + 1} итераций")
            return x, u_new

        u = u_new.copy()

    print("Достигнуто максимальное число итераций")
    return x, u

# --- Постобработка и визуализация -----------------------------------------
def print_results(x, u, alpha, beta, gamma, h):
    print(f"u(0) = {u[0]:.6f}, u(1) = {u[-1]:.6f}")
    du0 = (-3*u[0] + 4*u[1] - u[2]) / (2*h)
    du1 = (3*u[-1] - 4*u[-2] + u[-3]) / (2*h)
    print(f"u'(0) = {du0:.6f} ")
    print(f"u'(1) = {du1:.6f}")

    plt.figure(figsize=(10, 6))
    plt.plot(x, u, 'b-', linewidth=2)
    plt.xlabel('x')
    plt.ylabel('u(x)')
    plt.title('Решение краевой задачи с линеаризацией')
    plt.grid(True)
    plt.show()

# --- Запуск программы ------------------------------------------------------
if __name__ == "__main__":
    alpha, beta, gamma, N = read_parameters()
    x, u = solve_bvp(alpha, beta, gamma, N)
    h = 1.0 / N
    print_results(x, u, alpha, beta, gamma, h)
