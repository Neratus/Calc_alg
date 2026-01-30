import IO, interpolation, reverse_interpolation
import matplotlib.pyplot as plt

print("Расчет таблицы для data.txt")

matrix = IO.input_func("./tests/data.txt")

n = int(input("Введите значение n:"))
x_val = float(input("Введите значение x:"))


result = interpolation.newton(matrix, n, x_val)
print(f'Ньютон: Интерполированное значение для x={x_val}: {result}')

result = interpolation.ermit(matrix, n, x_val)
print(f'Эрмит: Интерполированное значение для x={x_val}: {result}')

print(f"Решение полиномом Ньютона при n={n}: {reverse_interpolation.reverse_newton(matrix, n, 0)}")

print(f"Решение полиномом Эрмит при n={n}: {reverse_interpolation.reverse_ermit(matrix, n, 0)}")

matrix_1 = IO.input_func("./tests/data_1.txt")
matrix_2 = IO.input_func("./tests/data_2.txt")

print(f"Решение системы уравнений при n={n}: {reverse_interpolation.get_system_root_newton(matrix_1, matrix_2, n)}")

x = []
y = []
for raw in matrix:
    x.append(raw[0])
    y.append(raw[1])

plt.xlabel('X') 
plt.ylabel('Y') 
plt.scatter(x, y)
plt.scatter(x_val, result,color="red")
plt.show()