import tkinter as tk
from tkinter import messagebox
import random

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # Для 3D-графика

# --- NEW: добавляем sympy для аналитического решения МНК-задачи ---
import sympy


def gauss_jordan_inverse(matrix):
    """
    Находит обратную матрицу (если существует)
    для квадратной матрицы `matrix` (список списков)
    методом Гаусса–Жордана.
    Возвращает список списков (такой же размерности),
    представляющий обратную матрицу.
    Если матрица вырождена, возбуждает ValueError.
    """
    n = len(matrix)
    # Создаём расширенную матрицу [M | I], где I - единичная матрица
    aug = []
    for i in range(n):
        row = matrix[i][:]
        identity_row = [0]*n
        identity_row[i] = 1
        aug.append(row + identity_row)

    # Прямой ход
    for col in range(n):
        # Поиск ведущего элемента (pivot) в столбце col
        pivot_row = col
        pivot_val = abs(aug[pivot_row][col])
        for r in range(col+1, n):
            if abs(aug[r][col]) > pivot_val:
                pivot_val = abs(aug[r][col])
                pivot_row = r

        if pivot_val == 0:
            raise ValueError("Matrix is singular and cannot be inverted.")

        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        for c in range(2*n):
            aug[col][c] /= pivot

        for r in range(n):
            if r != col:
                factor = aug[r][col]
                for c in range(2*n):
                    aug[r][c] -= factor * aug[col][c]

    inv_matrix = []
    for i in range(n):
        inv_matrix.append(aug[i][n:])
    return inv_matrix

def matrix_vector_mul(M, v):
    """
    Умножение матрицы M (список списков) на вектор v (список).
    Возвращает новый вектор (список).
    """
    n = len(M)
    result = [0]*n
    for i in range(n):
        s = 0
        for j in range(n):
            s += M[i][j] * v[j]
        result[i] = s
    return result


class LSQApp:
    def __init__(self, master):
        self.master = master
        master.title("Наилучшее среднеквадратичное приближение")

        # ========== ПАНЕЛЬ УПРАВЛЕНИЯ ДЛЯ 1D ==========

        tk.Label(master, text="N (число точек):").grid(row=0, column=0, sticky=tk.E)
        self.n_entry = tk.Entry(master, width=5)
        self.n_entry.insert(0, "5")
        self.n_entry.grid(row=0, column=1, padx=5, pady=5)

        tk.Label(master, text="n (степень полинома):").grid(row=1, column=0, sticky=tk.E)
        self.poly_entry = tk.Entry(master, width=5)
        self.poly_entry.insert(0, "1")
        self.poly_entry.grid(row=1, column=1, padx=5, pady=5)

        gen_btn = tk.Button(master, text="Сгенерировать точки (1D)", command=self.generate_data_1d)
        gen_btn.grid(row=0, column=2, padx=5, pady=5)

        calc_btn = tk.Button(master, text="Аппроксимировать (1D)", command=self.approx_1d)
        calc_btn.grid(row=1, column=2, padx=5, pady=5)

        tk.Label(master, text="Таблица (x, y, rho):").grid(row=2, column=0, sticky=tk.W)
        self.text_1d = tk.Text(master, width=40, height=10)
        self.text_1d.grid(row=3, column=0, columnspan=3, padx=5, pady=5)

        # ========== ПАНЕЛЬ УПРАВЛЕНИЯ ДЛЯ 2D ==========
        gen2d_btn = tk.Button(master, text="Сгенерировать точки (2D)", command=self.generate_data_2d)
        gen2d_btn.grid(row=4, column=0, padx=5, pady=5, sticky=tk.W)

        calc2d_btn = tk.Button(master, text="Аппроксимировать (2D,\nполином 1-й степени)", command=self.approx_2d)
        calc2d_btn.grid(row=4, column=1, padx=5, pady=5, sticky=tk.W)

        tk.Label(master, text="Таблица (x, y, z, rho):").grid(row=5, column=0, sticky=tk.W)
        self.text_2d = tk.Text(master, width=40, height=10)
        self.text_2d.grid(row=6, column=0, columnspan=3, padx=5, pady=5)

        # --- NEW: кнопка для решения диффура y''+x y'+y=2x ---
        self.diff_btn = tk.Button(master, text="Решить диффур\n(MНК: y''+xy'+y=2x)",
                                  command=self.approx_diff_eq)
        self.diff_btn.grid(row=7, column=0, padx=5, pady=5)

        quit_btn = tk.Button(master, text="Выход", command=master.quit)
        quit_btn.grid(row=7, column=2, padx=5, pady=5, sticky=tk.E)

    # --------------------------------------------------
    # 1D: Генерация случайных точек (x, y, rho)
    # --------------------------------------------------
    def generate_data_1d(self):
        try:
            N = int(self.n_entry.get())
        except ValueError:
            messagebox.showerror("Ошибка", "Число точек (N) должно быть целым.")
            return

        x_vals = sorted([random.uniform(-5, 5) for _ in range(N)])
        data_str = ""
        for x in x_vals:
            y = 2 + 0.5*x + random.uniform(-1,1)
            rho = 1
            data_str += f"{x:.3f}\t{y:.3f}\t{rho}\n"
        self.text_1d.delete("1.0", tk.END)
        self.text_1d.insert(tk.END, data_str)

    # --------------------------------------------------
    # 1D: Аппроксимация полиномом
    # --------------------------------------------------
    def approx_1d(self):
        lines = self.text_1d.get("1.0", tk.END).strip().split("\n")
        data = []
        for line in lines:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                x = float(parts[0])
                y = float(parts[1])
                w = float(parts[2])
                data.append((x,y,w))
            except ValueError:
                pass

        if len(data) < 2:
            messagebox.showerror("Ошибка", "Слишком мало точек для аппроксимации.")
            return

        try:
            n = int(self.poly_entry.get())  # Степень полинома
        except ValueError:
            messagebox.showerror("Ошибка", "Степень полинома n должна быть целым.")
            return

        # Формируем систему нормальных уравнений
        N = len(data)
        M = [[0]*(n+1) for _ in range(n+1)]
        b = [0]*(n+1)

        for (x_i, y_i, rho_i) in data:
            for k in range(n+1):
                b[k] += rho_i * (x_i**k) * y_i
                for m in range(n+1):
                    M[k][m] += rho_i * (x_i**(k+m))

        try:
            M_inv = gauss_jordan_inverse(M)
        except ValueError:
            messagebox.showerror("Ошибка", "Матрица вырождена или плохо обусловлена.\nНельзя решить систему.")
            return

        a_coeff = matrix_vector_mul(M_inv, b)

        msg = "Найденные коэффициенты a_k:\n"
        for i, ai in enumerate(a_coeff):
            msg += f"a[{i}] = {ai:.6f}\n"
        messagebox.showinfo("Результат (1D)", msg)

        x_data = [p[0] for p in data]
        y_data = [p[1] for p in data]

        x_min, x_max = min(x_data), max(x_data)
        x_plot = np.linspace(x_min, x_max, 200)
        y_plot = []
        for xx in x_plot:
            val = 0
            for k, ak in enumerate(a_coeff):
                val += ak * (xx**k)
            y_plot.append(val)

        plt.figure()
        plt.scatter(x_data, y_data, label="Точки (x_i, y_i)")
        plt.plot(x_plot, y_plot, label=f"Полином степени n={n}")
        plt.legend()
        plt.title("Наименьшие квадраты (1D)")
        plt.xlabel("x")
        plt.ylabel("y")
        plt.show()

    # --------------------------------------------------
    # 2D: Генерация точек (x, y, z, rho)
    # --------------------------------------------------
    def generate_data_2d(self):
        try:
            N = int(self.n_entry.get())
        except ValueError:
            messagebox.showerror("Ошибка", "Число точек (N) должно быть целым.")
            return
        data_str = ""
        for _ in range(N):
            x = random.uniform(-5,5)
            y = random.uniform(-5,5)
            z_true = 1 + 2*x - 0.5*y
            z = z_true + random.uniform(-2,2)
            rho = 1
            data_str += f"{x:.3f}\t{y:.3f}\t{z:.3f}\t{rho}\n"

        self.text_2d.delete("1.0", tk.END)
        self.text_2d.insert(tk.END, data_str)

    # --------------------------------------------------
    # 2D: Аппроксимация z = a0 + a1*x + a2*y
    # --------------------------------------------------
    def approx_2d(self):
        lines = self.text_2d.get("1.0", tk.END).strip().split("\n")
        data = []
        for line in lines:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 4:
                continue
            try:
                x = float(parts[0])
                y = float(parts[1])
                z = float(parts[2])
                w = float(parts[3])
                data.append((x,y,z,w))
            except ValueError:
                pass

        if len(data) < 3:
            messagebox.showerror("Ошибка", "Слишком мало точек для 2D-аппроксимации.")
            return

        M = [[0]*3 for _ in range(3)]
        b = [0]*3

        for (x,y,z,w) in data:
            M[0][0] += w
            M[0][1] += w*x
            M[0][2] += w*y

            M[1][0] += w*x
            M[1][1] += w*x*x
            M[1][2] += w*x*y

            M[2][0] += w*y
            M[2][1] += w*x*y
            M[2][2] += w*y*y

            b[0] += w*z
            b[1] += w*x*z
            b[2] += w*y*z

        try:
            M_inv = gauss_jordan_inverse(M)
        except ValueError:
            messagebox.showerror("Ошибка", "Матрица вырождена или плохо обусловлена.\nНельзя решить систему.")
            return

        a_coeff = matrix_vector_mul(M_inv, b)

        msg = (f"Найденные коэффициенты:\n"
               f"a0 = {a_coeff[0]:.6f}, a1 = {a_coeff[1]:.6f}, a2 = {a_coeff[2]:.6f}")
        messagebox.showinfo("Результат (2D)", msg)

        x_vals = [p[0] for p in data]
        y_vals = [p[1] for p in data]
        z_vals = [p[2] for p in data]

        x_min, x_max = min(x_vals), max(x_vals)
        y_min, y_max = min(y_vals), max(y_vals)
        xx = np.linspace(x_min, x_max, 20)
        yy = np.linspace(y_min, y_max, 20)
        XX, YY = np.meshgrid(xx, yy)
        ZZ = a_coeff[0] + a_coeff[1]*XX + a_coeff[2]*YY

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(x_vals, y_vals, z_vals, label="Точки (x_i, y_i, z_i)")
        ax.plot_surface(XX, YY, ZZ, alpha=0.5)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        plt.title("Наименьшие квадраты (2D, полином 1-й степени)")
        plt.show()

    # --------------------------------------------------
    # NEW: Решение диффура y'' + x*y' + y = 2x (с краевыми y(0)=1, y(1)=0)
    #      методом наименьших квадратов, строим графики для m=2 и m=3
    # --------------------------------------------------
    def approx_diff_eq(self):
        """
        Строит графики приближенных решений краевой задачи
        y'' + x y' + y = 2x,  y(0)=1, y(1)=0,
        для многочлена степени 2 и 3 методом наименьших квадратов.
        """

        x = sympy.Symbol('x', real=True, nonnegative=True)

        # ---------- СЛУЧАЙ m=2 ----------
        # y(x)=1 + a*x + b*x^2,  b= -1 - a, => y(x)=1 + a*x - x^2 - a*x^2
        # Свободная переменная: a
        a = sympy.Symbol('a', real=True)
        b = a + 1
        y2 = 1 + a*x - b * x**2  # уже подставили b = -1 - a
        # Считаем L[y]=y'' + x*y' + y
        y2prime = y2.diff(x)
        y2prime2 = y2prime.diff(x)
        L2 = y2prime2 + x*y2prime + y2
        R2 = L2 - 2*x  # Хотим L[y]-2x≈0 в смысле \int_0^1 (R2)^2 dx->min
        I2 = sympy.integrate(R2**2, (x, 0, 1))
        # Найдём dI/da=0 => a
        dIda_2 = I2.diff(a)
        sol2 = sympy.solve(sympy.Eq(dIda_2, 0), a)
        if len(sol2)==0:
            messagebox.showerror("Ошибка", "Не удалось найти решение для m=2.")
            return
        a_opt_2 = sol2[0]
        # Вычислим b
        b_opt_2 = -1 - a_opt_2
        # Числовые значения:
        a_val2 = a_opt_2.evalf()
        b_val2 = b_opt_2.evalf()

        # ---------- СЛУЧАЙ m=3 ----------
        # y(x)=1 + c1*x + c2*x^2 + c3*x^3,  c3= -1 - c1 - c2
        # c1, c2 - свободные, c3 выражается
        c1, c2 = sympy.symbols('c1 c2', real=True)
        c3 = -1 - c1 - c2
        y3 = 1 + c1*x + c2*x**2 + c3*x**3
        y3prime = y3.diff(x)
        y3prime2 = y3prime.diff(x)
        L3 = y3prime2 + x*y3prime + y3
        R3 = L3 - 2*x
        I3 = sympy.integrate(R3**2, (x, 0, 1))
        # Минимизируем по c1, c2: dI/dc1=0, dI/dc2=0
        eq1 = sympy.Eq(I3.diff(c1), 0)
        eq2 = sympy.Eq(I3.diff(c2), 0)
        sol3 = sympy.solve([eq1, eq2], [c1, c2], dict=True)
        if len(sol3)==0:
            messagebox.showerror("Ошибка", "Не удалось найти решение для m=3.")
            return
        sol3_dict = sol3[0]
        c1_opt = sol3_dict[c1].evalf()
        c2_opt = sol3_dict[c2].evalf()
        c3_opt = (-1 - c1_opt - c2_opt).evalf()

        # ---------- Выводим итог ----------
        msg = (
            "Решение методом наименьших квадратов:\n"
            "m=2:  y(x)= 1 + a*x + b*x^2,\n"
            f"       a= {a_val2}, b= {b_val2}\n\n"
            "m=3:  y(x)= 1 + c1*x + c2*x^2 + c3*x^3,\n"
            f"       c1= {c1_opt}, c2= {c2_opt}, c3= {c3_opt}\n"
        )
        messagebox.showinfo("Результат МНК для диффура", msg)

        # ---------- Рисуем оба решения на одном графике ----------
        xx = np.linspace(0, 1, 200)
        # Полином m=2
        yy2 = 1 + a_val2*xx - xx**2 - a_val2*(xx**2)
        # Полином m=3
        yy3 = 1 + c1_opt*xx + c2_opt*(xx**2) + c3_opt*(xx**3)

        plt.figure()
        plt.plot(xx, yy2, label="m=2")
        plt.plot(xx, yy3, label="m=3")
        plt.title("Приближённое решение: y'' + x*y' + y = 2x, y(0)=1, y(1)=0")
        plt.xlabel("x")
        plt.ylabel("y(x)")
        plt.grid(True)
        plt.legend()
        plt.show()


def main():
    root = tk.Tk()
    app = LSQApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
