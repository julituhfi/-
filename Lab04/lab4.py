
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.io import arff

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.exceptions import ConvergenceWarning
import warnings


# 1. Загрузка данных

file_path = Path(__file__).parent / "EEG Eye State.arff"

data, metadata = arff.loadarff(file_path)
df = pd.DataFrame(data)

# Преобразуем текстовые значения в обычный формат
for column in df.columns:
    if df[column].dtype == object:
        df[column] = df[column].apply(
            lambda x: x.decode("utf-8") if isinstance(x, bytes) else x
        )

print("Первые пять строк датасета:")
print(df.head())

print("\nРазмер датасета:")
print(df.shape)


# 2. Подготовка данных

# Целевая переменная
target_column = "eyeDetection"

if target_column not in df.columns:
    target_column = df.columns[-1]

X = df.drop(columns=[target_column]).apply(
    pd.to_numeric, errors="coerce"
)

y = pd.to_numeric(df[target_column], errors="coerce")

# Удаляем строки с пропущенными значениями
valid_rows = X.notna().all(axis=1) & y.notna()
X = X.loc[valid_rows]
y = y.loc[valid_rows].astype(int)

print("\nКоличество признаков:", X.shape[1])
print("Количество записей:", X.shape[0])
print("\nРаспределение классов:")
print(y.value_counts())


# 3. Разделение данных

# 60% — обучающая выборка
# 20% — проверочная выборка
# 20% — тестовая выборка

n = len(X)

train_end = int(n * 0.6)
validation_end = int(n * 0.8)

X_train = X.iloc[:train_end]
y_train = y.iloc[:train_end]

X_val = X.iloc[train_end:validation_end]
y_val = y.iloc[train_end:validation_end]

X_test = X.iloc[validation_end:]
y_test = y.iloc[validation_end:]

print("\nРазмеры выборок:")
print("Обучающая:", X_train.shape)
print("Проверочная:", X_val.shape)
print("Тестовая:", X_test.shape)


# 4. Масштабирование признаков

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)


# 5. Обучение модели Perceptron

perceptron = Perceptron(
    max_iter=1000,
    eta0=0.01,
    alpha=0.0001,
    random_state=42
)

perceptron.fit(X_train_scaled, y_train)

pred_perceptron = perceptron.predict(X_test_scaled)

accuracy_perceptron = accuracy_score(
    y_test, pred_perceptron
)

print("\n========== PERCEPTRON ==========")
print("Точность:", accuracy_perceptron)

print(classification_report(
    y_test, pred_perceptron, zero_division=0
))


# 6. Обучение модели MLPClassifier

mlp = MLPClassifier(
    hidden_layer_sizes=(50,),
    activation="relu",
    solver="adam",
    alpha=0.0001,
    learning_rate_init=0.001,
    max_iter=100,
    random_state=42
)

mlp.fit(X_train_scaled, y_train)

pred_mlp = mlp.predict(X_test_scaled)

accuracy_mlp = accuracy_score(y_test, pred_mlp)

print("\n========== MLP CLASSIFIER ==========")
print("Точность:", accuracy_mlp)

print(classification_report(
    y_test, pred_mlp, zero_division=0
))


# 7. Эксперимент №1 — коэффициент обучения

learning_rates = [0.001, 0.01, 0.1, 0.5]
learning_results = []

warnings.filterwarnings("ignore", category=ConvergenceWarning)

for rate in learning_rates:
    model = MLPClassifier(
        hidden_layer_sizes=(50,),
        solver="adam",
        learning_rate_init=rate,
        alpha=0.0001,
        max_iter=100,
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    prediction = model.predict(X_val_scaled)
    accuracy = accuracy_score(y_val, prediction)

    learning_results.append(accuracy)

    print(f"Learning rate = {rate}: accuracy = {accuracy:.4f}")


# 8. Эксперимент №2 — параметр регуляризации

alphas = [0.0001, 0.001, 0.01, 0.1]
alpha_results = []

for alpha in alphas:
    model = MLPClassifier(
        hidden_layer_sizes=(50,),
        solver="adam",
        learning_rate_init=0.001,
        alpha=alpha,
        max_iter=100,
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    prediction = model.predict(X_val_scaled)
    accuracy = accuracy_score(y_val, prediction)

    alpha_results.append(accuracy)

    print(f"Alpha = {alpha}: accuracy = {accuracy:.4f}")


# 9. Эксперимент №3 — функция оптимизации

solvers = ["adam", "sgd", "lbfgs"]
solver_results = []

for solver in solvers:
    model = MLPClassifier(
        hidden_layer_sizes=(50,),
        solver=solver,
        learning_rate_init=0.001,
        alpha=0.0001,
        max_iter=100,
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    prediction = model.predict(X_val_scaled)
    accuracy = accuracy_score(y_val, prediction)

    solver_results.append(accuracy)

    print(f"Solver = {solver}: accuracy = {accuracy:.4f}")


# 10. Построение графиков экспериментов

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

axes[0].plot(
    [str(x) for x in learning_rates],
    learning_results,
    marker="o"
)
axes[0].set_title("Влияние коэффициента обучения")
axes[0].set_xlabel("Learning rate")
axes[0].set_ylabel("Accuracy")
axes[0].grid()

axes[1].plot(
    [str(x) for x in alphas],
    alpha_results,
    marker="o"
)
axes[1].set_title("Влияние регуляризации")
axes[1].set_xlabel("Alpha")
axes[1].set_ylabel("Accuracy")
axes[1].grid()

axes[2].bar(solvers, solver_results)
axes[2].set_title("Сравнение оптимизаторов")
axes[2].set_xlabel("Solver")
axes[2].set_ylabel("Accuracy")
axes[2].grid(axis="y")

plt.tight_layout()
plt.savefig("experiments.png", dpi=300)
plt.show()


# 11. Выбор лучших параметров

best_rate = learning_rates[np.argmax(learning_results)]
best_alpha = alphas[np.argmax(alpha_results)]
best_solver = solvers[np.argmax(solver_results)]

print("\n========== ЛУЧШИЕ ПАРАМЕТРЫ ==========")
print("Лучший learning rate:", best_rate)
print("Лучший alpha:", best_alpha)
print("Лучший solver:", best_solver)


# 12. Обучение итоговой модели с выбранными параметрами

# Объединяем обучающую и проверочную выборки
X_train_full = np.vstack((X_train_scaled, X_val_scaled))
y_train_full = pd.concat([y_train, y_val])

best_model = MLPClassifier(
    hidden_layer_sizes=(50,),
    solver=best_solver,
    learning_rate_init=best_rate,
    alpha=best_alpha,
    max_iter=100,
    random_state=42
)

best_model.fit(X_train_full, y_train_full)

final_prediction = best_model.predict(X_test_scaled)

final_accuracy = accuracy_score(
    y_test, final_prediction
)

print("\n========== ИТОГОВАЯ МОДЕЛЬ ==========")
print("Точность на тестовой выборке:", final_accuracy)

print(classification_report(
    y_test, final_prediction, zero_division=0
))


# 13. Матрицы ошибок

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

models_predictions = [
    ("Perceptron", pred_perceptron),
    ("MLPClassifier", pred_mlp),
    ("Лучшая MLP", final_prediction)
]

for ax, (name, prediction) in zip(axes, models_predictions):
    matrix = confusion_matrix(y_test, prediction)

    ax.imshow(matrix)
    ax.set_title(name)
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Настоящий класс")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, matrix[i, j],
                    ha="center", va="center")

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=300)
plt.show()


# 14. Сравнение точности моделей

names = [
    "Perceptron",
    "MLPClassifier",
    "Лучшая MLP"
]

accuracies = [
    accuracy_perceptron,
    accuracy_mlp,
    final_accuracy
]

plt.figure(figsize=(8, 5))
plt.bar(names, accuracies)

plt.title("Сравнение точности нейронных сетей")
plt.ylabel("Accuracy")
plt.ylim(0, 1)
plt.grid(axis="y")

for i, value in enumerate(accuracies):
    plt.text(i, value + 0.01, f"{value:.4f}", ha="center")

plt.tight_layout()
plt.savefig("model_comparison.png", dpi=300)
plt.show()

print("\nРабота программы завершена!")
