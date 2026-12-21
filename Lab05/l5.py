
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)
from sklearn.decomposition import PCA


# 1. Загрузка датасета

file_path = Path(__file__).parent / "synthetic_control.data"

if not file_path.exists():
    raise FileNotFoundError(
        f"Файл не найден: {file_path}\n"
        "Положите synthetic_control.data рядом с программой."
    )

data = pd.read_csv(file_path, sep=r"\s+", header=None)

X = data.to_numpy(dtype=float)

print("Размер исходного датасета:", X.shape)

if X.shape != (600, 60):
    raise ValueError(
        "Ожидалось 600 строк и 60 столбцов. "
        f"Получено: {X.shape}. Проверьте файл."
    )


# 2. Настоящие классы для последующей оценки качества
# Они НЕ передаются алгоритмам кластеризации.

class_names = [
    "Normal",
    "Cyclic",
    "Increasing trend",
    "Decreasing trend",
    "Upward shift",
    "Downward shift"
]

y_true = np.repeat(np.arange(6), 100)

print("\nКоличество объектов:", len(X))
print("Количество признаков:", X.shape[1])
print("Количество исходных классов:", len(np.unique(y_true)))


# 3. Масштабирование признаков

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nМасштабирование признаков выполнено.")


# 4. Подготовка PCA для визуализации

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print(
    "Доля объяснённой дисперсии PCA:",
    round(sum(pca.explained_variance_ratio_) * 100, 2),
    "%"
)


# 5. Функция оценки результатов кластеризации

results = []
best_models = {}


def evaluate_model(name, params, labels):

    labels = np.asarray(labels)

    # Количество кластеров без учёта шума DBSCAN
    valid_labels = labels[labels != -1]
    clusters = len(np.unique(valid_labels))

    # Метрики с использованием настоящих классов
    ari = adjusted_rand_score(y_true, labels)
    nmi = normalized_mutual_info_score(y_true, labels)

    # Silhouette Score рассчитываем без шумовых точек
    mask = labels != -1
    silhouette = np.nan

    if (
        clusters >= 2
        and np.sum(mask) > clusters
    ):
        silhouette = silhouette_score(
            X_scaled[mask],
            labels[mask]
        )

    results.append({
        "Algorithm": name,
        "Parameters": str(params),
        "Clusters": clusters,
        "Silhouette": silhouette,
        "ARI": ari,
        "NMI": nmi
    })

    # Сохраняем лучший результат каждого алгоритма по ARI
    if (
        name not in best_models
        or ari > best_models[name]["ARI"]
    ):
        best_models[name] = {
            "ARI": ari,
            "labels": labels.copy(),
            "params": params,
            "Silhouette": silhouette,
            "NMI": nmi
        }


# 6. Алгоритм K-Means

print("\nПроверка K-Means...")

for n_clusters in [5, 6, 7]:
    for n_init in [10, 30]:

        model = KMeans(
            n_clusters=n_clusters,
            init="k-means++",
            n_init=n_init,
            random_state=42
        )

        labels = model.fit_predict(X_scaled)

        evaluate_model(
            "K-Means",
            {
                "n_clusters": n_clusters,
                "n_init": n_init
            },
            labels
        )


# 7. Agglomerative Clustering

print("Проверка Agglomerative Clustering...")

for n_clusters in [5, 6, 7]:
    for linkage in ["ward", "complete", "average"]:

        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage=linkage
        )

        labels = model.fit_predict(X_scaled)

        evaluate_model(
            "Agglomerative",
            {
                "n_clusters": n_clusters,
                "linkage": linkage
            },
            labels
        )


# 8. DBSCAN

print("Проверка DBSCAN...")

for eps in [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]:
    for min_samples in [5, 10]:

        model = DBSCAN(
            eps=eps,
            min_samples=min_samples
        )

        labels = model.fit_predict(X_scaled)

        evaluate_model(
            "DBSCAN",
            {
                "eps": eps,
                "min_samples": min_samples
            },
            labels
        )


# 9. Gaussian Mixture Model

print("Проверка Gaussian Mixture...")

for n_components in [5, 6, 7]:
    for covariance_type in ["full", "diag", "tied"]:

        model = GaussianMixture(
            n_components=n_components,
            covariance_type=covariance_type,
            random_state=42,
            n_init=3
        )

        labels = model.fit_predict(X_scaled)

        evaluate_model(
            "Gaussian Mixture",
            {
                "n_components": n_components,
                "covariance_type": covariance_type
            },
            labels
        )


# 10. Сводная таблица экспериментов

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ARI",
    ascending=False
)

print("РЕЗУЛЬТАТЫ ЭКСПЕРИМЕНТОВ")

print(
    results_df.to_string(
        index=False,
        formatters={
            "Silhouette": lambda x: (
                f"{x:.4f}" if pd.notna(x) else "N/A"
            ),
            "ARI": lambda x: f"{x:.4f}",
            "NMI": lambda x: f"{x:.4f}"
        }
    )
)

results_df.to_csv(
    "clustering_results.csv",
    index=False,
    encoding="utf-8-sig"
)


# 11. Лучший результат каждого алгоритма

print("ЛУЧШИЕ НАСТРОЙКИ АЛГОРИТМОВ")

for name, result in best_models.items():

    print(f"\nАлгоритм: {name}")
    print("Параметры:", result["params"])
    print("Количество кластеров:", len(
        set(result["labels"]) - {-1}
    ))
    print(f"Silhouette Score: {result['Silhouette']:.4f}"
          if pd.notna(result["Silhouette"])
          else "Silhouette Score: не определён")
    print(f"ARI: {result['ARI']:.4f}")
    print(f"NMI: {result['NMI']:.4f}")


# 12. Определение лучшего алгоритма

best_name = max(
    best_models,
    key=lambda name: best_models[name]["ARI"]
)

best_result = best_models[best_name]

print("ЛУЧШИЙ АЛГОРИТМ КЛАСТЕРИЗАЦИИ")


print("Алгоритм:", best_name)
print("Параметры:", best_result["params"])
print(f"ARI: {best_result['ARI']:.4f}")
print(f"NMI: {best_result['NMI']:.4f}")


# 13. График исходных временных рядов

plt.figure(figsize=(12, 6))

for i in range(6):
    plt.plot(
        X[i * 100],
        label=class_names[i]
    )

plt.title("Примеры шести типов временных рядов")
plt.xlabel("Время")
plt.ylabel("Значение")
plt.legend()
plt.grid()
plt.tight_layout()
plt.savefig("time_series_examples.png", dpi=300)
plt.show()


# 14. График сравнения ARI

best_scores = {
    name: result["ARI"]
    for name, result in best_models.items()
}

plt.figure(figsize=(10, 6))

plt.bar(
    list(best_scores.keys()),
    list(best_scores.values())
)

plt.title("Сравнение алгоритмов кластеризации (ARI)")
plt.xlabel("Алгоритм")
plt.ylabel("Adjusted Rand Index")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("algorithm_comparison.png", dpi=300)
plt.show()


# 15. Визуализация результатов кластеризации через PCA

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# Первый график — настоящие классы
axes[0, 0].scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=y_true,
    cmap="tab10",
    s=20
)

axes[0, 0].set_title("Настоящие классы")

# Остальные графики — результаты алгоритмов
algorithm_names = list(best_models.keys())

for ax, name in zip(axes.flat[1:], algorithm_names):

    labels = best_models[name]["labels"]

    ax.scatter(
        X_pca[:, 0],
        X_pca[:, 1],
        c=labels,
        cmap="tab10",
        s=20
    )

    ax.set_title(
        f"{name}\nARI = {best_models[name]['ARI']:.3f}"
    )

for ax in axes.flat:
    ax.set_xlabel("PCA 1")
    ax.set_ylabel("PCA 2")
    ax.grid(alpha=0.3)

plt.suptitle(
    "Визуализация результатов кластеризации",
    fontsize=14
)

plt.tight_layout()
plt.savefig("clustering_visualization.png", dpi=300)
plt.show()


print("\nВсе эксперименты завершены.")
print("Результаты сохранены в clustering_results.csv")
print("Графики сохранены в папке проекта.")
