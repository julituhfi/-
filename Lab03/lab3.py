
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error


df = pd.read_csv("cup98LRN.txt.gz", low_memory=False)
df.columns = df.columns.str.strip()

features = ["AGE", "NUMPRM12", "RAMNTALL", "LASTGIFT"]
target = "TARGET_D"

data = df[features + [target]].copy()

for col in features + [target]:
    data[col] = pd.to_numeric(data[col], errors="coerce")

data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna(subset=[target])
data[features] = data[features].fillna(data[features].median())
data = data.dropna(subset=features)

X = data[features].to_numpy()
y = data[target].to_numpy()

print("Количество записей:", len(data))

# Делим данные на обучающую и тестовую части
np.random.seed(42)
indices = np.random.permutation(len(X))
split = int(len(X) * 0.8)

train_idx = indices[:split]
test_idx = indices[split:]

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print("Обучающих записей:", len(X_train))
print("Тестовых записей:", len(X_test))

# Масштабирование признаков
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Линейная регрессия
model = LinearRegression()
model.fit(X_train_scaled, y_train)

train_pred = model.predict(X_train_scaled)
test_pred = model.predict(X_test_scaled)

print("\nЛинейная регрессия")
print("R2 на обучении:", round(r2_score(y_train, train_pred), 4))
print("R2 на тесте:", round(r2_score(y_test, test_pred), 4))
print("MSE на тесте:", round(mean_squared_error(y_test, test_pred), 4))
print("RMSE на тесте:", round(np.sqrt(mean_squared_error(y_test, test_pred)), 4))

# Полиномиальная регрессия
degrees = [1, 2, 3, 4]
poly_train = []
poly_test = []

for degree in degrees:
    poly = PolynomialFeatures(degree=degree, include_bias=False)

    X_train_poly = poly.fit_transform(X_train_scaled)
    X_test_poly = poly.transform(X_test_scaled)

    poly_scaler = StandardScaler()
    X_train_poly = poly_scaler.fit_transform(X_train_poly)
    X_test_poly = poly_scaler.transform(X_test_poly)

    poly_model = LinearRegression()
    poly_model.fit(X_train_poly, y_train)

    train_score = r2_score(y_train, poly_model.predict(X_train_poly))
    test_score = r2_score(y_test, poly_model.predict(X_test_poly))

    poly_train.append(train_score)
    poly_test.append(test_score)

    print(
        f"Степень {degree}: "
        f"обучение = {train_score:.4f}, тест = {test_score:.4f}"
    )

plt.figure(figsize=(8, 5))
plt.plot(degrees, poly_train, "o-", label="Обучение")
plt.plot(degrees, poly_test, "s-", label="Тест")
plt.xlabel("Степень полинома")
plt.ylabel("R2")
plt.title("Полиномиальная регрессия")
plt.xticks(degrees)
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("polynomial_regression.png")
plt.show()

# Регуляризация Ridge
alphas = np.logspace(-3, 4, 12)
ridge_train = []
ridge_test = []

for alpha in alphas:
    ridge = Ridge(alpha=alpha)
    ridge.fit(X_train_scaled, y_train)

    train_score = r2_score(y_train, ridge.predict(X_train_scaled))
    test_score = r2_score(y_test, ridge.predict(X_test_scaled))

    ridge_train.append(train_score)
    ridge_test.append(test_score)

    print(
        f"Alpha = {alpha:.4f}: "
        f"обучение = {train_score:.4f}, тест = {test_score:.4f}"
    )

best_index = int(np.argmax(ridge_test))
best_alpha = alphas[best_index]

print("\nЛучший коэффициент регуляризации:", best_alpha)
print("Лучший R2 на тесте:", round(ridge_test[best_index], 4))

plt.figure(figsize=(8, 5))
plt.semilogx(alphas, ridge_train, "o-", label="Обучение")
plt.semilogx(alphas, ridge_test, "s-", label="Тест")
plt.xlabel("Коэффициент регуляризации")
plt.ylabel("R2")
plt.title("Регуляризация Ridge")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("ridge_regularization.png")
plt.show()
