from interpolate import *
from n import *

import math
import re
from pathlib import Path
from typing import Callable, Tuple, List

import numpy as np

# ----------------------------------------------------------------------
# 1. Однократный интеграл ------------------------------------------------

def f_abs_power(x: float, k: int) -> float:
    return abs(x) ** k

def integral_exact(k: int) -> float:
    return 2.0 / (k + 1)

def nodes_trap(a, b):
    x = np.array([a, (a+b)/2, b])
    h = (b-a)/2
    w = np.array([h/2, h, h/2])
    return x, w

def nodes_simpson(a, b):
    x = np.array([a, (a+b)/2, b])
    h = (b-a)/6
    w = np.array([h, 4*h, h])
    return x, w

def nodes_gauss3(a, b):
    t = np.array([-math.sqrt(3/5), 0.0, math.sqrt(3/5)])
    A = np.array([5/9, 8/9, 5/9])
    x = 0.5*(b-a)*t + 0.5*(a+b)
    w = 0.5*(b-a)*A
    return x, w

def one_dim_quad(f: Callable[[float], float],
                 nodes_fun: Callable[[float, float], Tuple[np.ndarray, np.ndarray]],
                 a: float = -1.0, b: float = 1.0) -> float:
    """
    Интегрирует f на [a,b] по заданной 3-точечной квадратуре.
    f может быть определена только для скаляров — мы вызываем её
    для каждого узла отдельно.
    """
    x, w = nodes_fun(a, b)
    fx = np.array([f(xi) for xi in x])     # ← поэлементно!
    return np.sum(w * fx)

# ----------------------------------------------------------------------
# 2. Табличная функция --------------------------------------------------

class TableFunction:


    _encodings = ("utf-8", "utf-8-sig",
                  "utf-16", "utf-16le", "utf-16be",
                  "cp1251")

    def __init__(self, path: Path):
        rows = self._read_lines(path)
        rows = [re.split(r'[,\s]+', ln) for ln in rows]

        if rows[0][0].lower().startswith('y'):
            self._load_yx(rows)
        else:
            self._load_csv(rows)

    # ----- чтение файла с перебором кодировок -------------------------
    @classmethod
    def _read_lines(cls, path: Path) -> List[str]:
        for enc in cls._encodings:
            try:
                with path.open(encoding=enc) as fh:
                    return [ln.strip() for ln in fh if ln.strip()]
            except UnicodeDecodeError:
                continue
        raise UnicodeDecodeError("TableFunction", b"", 0, 1,
                                 "Не удалось распознать кодировку файла")
    def _load_yx(self, rows):
        self.x_vals = np.array([float(t) for t in rows[0][1:]])
        y_vals, z_rows = [], []
        for r in rows[1:]:
            y_vals.append(float(r[0]))
            z_rows.append([float(t) for t in r[1:len(self.x_vals)+1]])

        self.y_vals = np.array(y_vals)
        self.z = np.array(z_rows)                       # (ny, nx)

        # ── NEW: сортируем оси -------------------------------
        ix = np.argsort(self.x_vals)
        iy = np.argsort(self.y_vals)
        self.x_vals = self.x_vals[ix]
        self.y_vals = self.y_vals[iy]
        self.z = self.z[iy][:, ix]

        # ------------------------------------------------------

    def _load_csv(self, rows):
        self.y_vals = np.array([float(t) for t in rows[0][1:]])
        x_vals, z_rows = [], []
        for r in rows[1:]:
            x_vals.append(float(r[0]))
            z_rows.append([float(t) for t in r[1:len(self.y_vals)+1]])

        self.x_vals = np.array(x_vals)
        self.z = np.array(z_rows).T                     # (ny, nx)

        # ── NEW: сортировка ------------------------------
        ix = np.argsort(self.x_vals)
        iy = np.argsort(self.y_vals)
        self.x_vals = self.x_vals[ix]
        self.y_vals = self.y_vals[iy]
        self.z = self.z[iy][:, ix]

        # --------------------------------------------------

    def __call__(self, x: float, y: float) -> float:

        interpolated_along_x = []
        for row in self.z:
            val = cubic_spline_interpоlate(x, self.x_vals, row)
            interpolated_along_x.append(val)
        result = cubic_spline_interpоlate(y, self.y_vals, interpolated_along_x)  # или "newton", degree=...

        return result


# ----------------------------------------------------------------------
# 3. Адаптивное интегрирование -----------------------------------------
def adaptive_1d(f, a, b, quad='simpson', eps=1e-6, max_iter=12):
    rule = {'simpson': nodes_simpson, 'gauss': nodes_gauss3}[quad]
    n, I_prev = 2, one_dim_quad(f, rule, a, b)
    for _ in range(max_iter):
        n -= 1
        n *= 2
        h = (b - a) / n
        n += 1
        I = 0.0
        for k in range(n - 1):
            I += one_dim_quad(f, rule, a + k * h, a + (k + 1) * h)
        if abs(abs(I - I_prev) / abs(I)) < eps:
            return I, n
        I_prev = I
    return I_prev, n

def double_integral(f2d, a, b, alpha, beta, quad='simpson', eps=1e-6):
    def inner(x):
        val, _ = adaptive_1d(lambda y: f2d(x, y),
                           alpha*x**2, beta*x**2,
                           quad, eps)
        return val
    I, out =  adaptive_1d(inner, a, b, quad, eps)
    total = out 
    return I , total

# ----------------------------------------------------------------------
# 4. CLI ----------------------------------------------------------------

def task1():
    print("\n*** Задание 1: ∫_{-1}^{1}|x|^k dx ***")
    k = int(input("k (1 или 2): ").strip())
    exact = integral_exact(k)
    print(f"Точное: {exact:.10f}")
    for name, rule in [("Трапеции", nodes_trap),
                       ("Симпсон",  nodes_simpson),
                       ("Гаусс-3",  nodes_gauss3)]:
        I = one_dim_quad(lambda x: f_abs_power(x, k), rule)
        print(f"{name:10s}: {I:.10f}, |Δ| = {abs(I-exact):.3e}")

def task2():
    print("\n*** Задание 2: двукратный интеграл ***")
    fname = input("Файл таблицы [data.txt]: ").strip() or "data.txt"
    tbl = TableFunction(Path(fname))

    alpha = float(input("α [1]: ") or "1")
    beta  = float(input("β [4]: ") or "4")
    a     = float(input("a [0]: ") or "0.01")
    b     = float(input("b [2]: ") or "2")
    quad  = input("Метод (simpson/gauss) [simpson]: ") or "simpson"
    eps   = float(input("ε [1e-4]: ") or "1e-5")

    I, n = double_integral(tbl, a, b, alpha, beta, quad, eps)
    print(f"\nI = {I:.10f}  (метод: {quad}, ε={eps}) N={n}")

def main():
    while True:
        print("\nВыберите пункт:")
        print(" 1 — однократный интеграл")
        print(" 2 — двукратный интеграл")
        print(" 0 — выход")
        cmd = input("Ваш выбор: ").strip()
        if cmd == '1':
            task1()
        elif cmd == '2':
            task2()
        elif cmd == '0':
            break

if __name__ == "__main__":
    main()
