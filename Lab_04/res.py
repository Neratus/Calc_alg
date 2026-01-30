from numpy import linspace, exp, sqrt
from math import pi
import plotly.express as px

def SympsonIntegral(x : list, f):
    
    def symfunc(a, b):
        return ((b - a) / 6) * (f(a) + 4 * f ((a + b) / 2) + f(b))

    return sum([symfunc(x[i], x[i + 1])  for i in range(len(x) - 1)])


def HalfDivision(f, y, a, b, maxIter=10, epsilon=1e-2):
    n = 1
    while True:
        c = (a + b) / 2
        if abs(f(c) - y) < epsilon or n == maxIter:
            return c, n
        if (f(a) - y) * (f(c) - y) < 0:
            b = c
        else:
            a = c
        n += 1



def Laplas(x, integralCount=10, integralMethod=SympsonIntegral):
    def underIntegral(x):
        return exp(-x ** 2 / 2)
    intx = linspace(0, x, integralCount)
    return 2 / sqrt(2 * pi) * integralMethod(intx, underIntegral)


x = linspace(-5, 5, 100)
y = [Laplas(i) for i in x]

y_pred = linspace(-0.999999, 0.999999, 50)
x_pred = [HalfDivision(Laplas, y, min(x), max(x), maxIter=30, epsilon=1e-8)[0] for y in y_pred]

with open("laplace_inverse_output.txt", "w", encoding="utf-8") as f:
    f.write("   Φ(x)          x (обратное значение)\n")
    f.write("==========================================\n")
    for yp, xp in zip(y_pred, x_pred):
        f.write(f"{yp:>10.6f}     {xp:>14.8f}\n")

    try:
        user_y = float(input("Введите значение Φ(x) ∈ (-1; 1): "))
        if -1 < user_y < 1:
            user_x, iter_used = HalfDivision(Laplas, user_y, min(x), max(x), epsilon=1e-8)
            print(f"При Φ(x) = {user_y:.6f} найдено: x ≈ {user_x:.8f} (за {iter_used} итераций)")
            f.write("\n---\n")
            f.write(f"Введённое значение Φ(x): {user_y:.6f}\n")
            f.write(f"Найденное x: {user_x:.8f} (итераций: {iter_used})\n")
        else:
            print("Значение должно быть в пределах (-1; 1).")
    except ValueError:
        print("Ошибка: введено не число.")

print("Результаты сохранены в файл: laplace_inverse_output.txt")
fig = px.line(x=x, y=y)


fig.add_scatter(x=x_pred, y=y_pred, mode='markers', name='HalfDivision')

fig.show()

