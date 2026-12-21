# Вариант: y = cos(x1) * x2^3

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 1. Генерация данных и создание CSV-файла

x1_values = np.linspace(-2 * np.pi, 2 * np.pi, 500)
x2_values = np.linspace(-3, 3, 500)

X1, X2 = np.meshgrid(x1_values, x2_values)

Y = np.cos(X1) * X2**3

df = pd.DataFrame({
    'x1': X1.ravel(),
    'x2': X2.ravel(),
    'y': Y.ravel()
})

df.to_csv('data.csv', index=False)

print("Исходный файл data.csv создан.")
print("Количество строк:", len(df))


# 2. Открытие CSV-файла и построение графиков

df = pd.read_csv('data.csv')

# График y(x1), когда x2 = константа
x2_const = 1.0

x1_plot = np.linspace(-2 * np.pi, 2 * np.pi, 500)
y_plot1 = np.cos(x1_plot) * x2_const**3

plt.figure()
plt.plot(x1_plot, y_plot1, 'o-', markersize=3)
plt.title('График y(x1) при x2 = 1')
plt.xlabel('x1')
plt.ylabel('y')
plt.grid(True)

# График y(x2), когда x1 = константа
x1_const = 0.0

x2_plot = np.linspace(-3, 3, 500)
y_plot2 = np.cos(x1_const) * x2_plot**3

plt.figure()
plt.plot(x2_plot, y_plot2, 'o-', markersize=3)
plt.title('График y(x2) при x1 = 0')
plt.xlabel('x2')
plt.ylabel('y')
plt.grid(True)


# 3. Среднее, минимальное и максимальное значения

print("\nСтатистические характеристики:")

for column in ['x1', 'x2', 'y']:
    print(f"\nСтолбец {column}:")
    print("Среднее:", df[column].mean())
    print("Минимум:", df[column].min())
    print("Максимум:", df[column].max())

# 4. Фильтрация строк и сохранение нового CSV-файла

mean_x1 = df['x1'].mean()
mean_x2 = df['x2'].mean()

filtered_df = df[
    (df['x1'] < mean_x1) |
    (df['x2'] < mean_x2)
]

filtered_df.to_csv('filtered_data.csv', index=False)

print("\nФайл filtered_data.csv создан.")
print("Количество строк после фильтрации:", len(filtered_df))

# 5. Построение трёхмерного графика

fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(X1, X2, Y, cmap='viridis')

ax.set_title('График функции y = cos(x1) * x2^3')
ax.set_xlabel('x1')
ax.set_ylabel('x2')
ax.set_zlabel('y')

plt.show()
