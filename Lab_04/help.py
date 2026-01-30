import matplotlib.pyplot as plt

# Чтение данных из файла
x = []
y = []

with open("output.txt", "r") as file:
    for line in file:
        data = line.split()
        x.append(float(data[0]))
        y.append(float(data[1]))

# Построение графика
plt.plot(x, y, label="y(x)")
plt.title("Решение краевой задачи")
plt.xlabel("x")
plt.ylabel("y(x)")
plt.legend()
plt.grid(True)
plt.show()
