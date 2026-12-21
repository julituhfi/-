
import gzip
import struct
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D,
    MaxPooling2D,
    Flatten,
    Dense,
    Dropout
)
from tensorflow.keras.callbacks import EarlyStopping


# Путь к папке с датасетом
DATA_DIR = Path(__file__).parent / "dataset"


# Названия классов Fashion-MNIST
class_names = [
    "Футболка",
    "Брюки",
    "Пуловер",
    "Платье",
    "Пальто",
    "Сандалии",
    "Рубашка",
    "Кроссовки",
    "Сумка",
    "Ботинки"
]


# Функция загрузки изображений из IDX-файла
def load_images(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, count, rows, cols = struct.unpack(
            ">IIII", f.read(16)
        )
        images = np.frombuffer(
            f.read(), dtype=np.uint8
        )

    return images.reshape(count, rows, cols)


# Функция загрузки меток классов
def load_labels(filename):
    with gzip.open(DATA_DIR / filename, "rb") as f:
        magic, count = struct.unpack(
            ">II", f.read(8)
        )
        labels = np.frombuffer(
            f.read(), dtype=np.uint8
        )

    return labels


# 1. Загрузка обучающей и тестовой выборок
print("Загрузка датасета Fashion-MNIST...")

x_train = load_images("train-images-idx3-ubyte.gz")
y_train = load_labels("train-labels-idx1-ubyte.gz")

x_test = load_images("t10k-images-idx3-ubyte.gz")
y_test = load_labels("t10k-labels-idx1-ubyte.gz")

print("Обучающая выборка:", x_train.shape)
print("Тестовая выборка:", x_test.shape)


# 2. Нормализация изображений
# Приводим значения пикселей к диапазону от 0 до 1

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Добавляем размерность канала
x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)


# 3. Разделение обучающей выборки
# 80% - обучение, 20% - валидация

x_train, x_val, y_train, y_val = train_test_split(
    x_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)


# 4. Создание сверточной нейронной сети

model = Sequential([
    Conv2D(
        32,
        kernel_size=(3, 3),
        activation="relu",
        input_shape=(28, 28, 1)
    ),

    MaxPooling2D(pool_size=(2, 2)),

    Conv2D(
        64,
        kernel_size=(3, 3),
        activation="relu"
    ),

    MaxPooling2D(pool_size=(2, 2)),

    Flatten(),

    Dense(128, activation="relu"),

    Dropout(0.3),

    Dense(10, activation="softmax")
])


# 5. Компиляция модели

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nАрхитектура нейронной сети:")
model.summary()


# 6. Обучение модели

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

print("\nНачало обучения нейронной сети...")

history = model.fit(
    x_train,
    y_train,
    epochs=15,
    batch_size=64,
    validation_data=(x_val, y_val),
    callbacks=[early_stopping],
    verbose=1
)


# 7. Проверка качества на тестовой выборке

test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=0
)

print("\nРЕЗУЛЬТАТЫ ОБУЧЕНИЯ")
print(f"Точность на тестовой выборке: {test_accuracy * 100:.2f}%")
print(f"Ошибка на тестовой выборке: {test_loss:.4f}")


# 8. Сохранение обученной модели

model.save("cnn_model.keras")

print("\nМодель сохранена в файл cnn_model.keras")


# 9. Построение графиков обучения

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Обучение")
plt.plot(history.history["val_accuracy"], label="Валидация")
plt.title("Точность модели")
plt.xlabel("Эпоха")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Обучение")
plt.plot(history.history["val_loss"], label="Валидация")
plt.title("Функция потерь")
plt.xlabel("Эпоха")
plt.ylabel("Loss")
plt.legend()
plt.grid()

plt.tight_layout()
plt.show()


# 10. Пример классификации изображения из тестовой выборки

index = 0

prediction = model.predict(
    x_test[index:index + 1],
    verbose=0
)

predicted_class = np.argmax(prediction)
actual_class = y_test[index]

plt.imshow(x_test[index].squeeze(), cmap="gray")
plt.title(
    f"Предсказание: {class_names[predicted_class]}\n"
    f"Правильный ответ: {class_names[actual_class]}"
)
plt.axis("off")
plt.show()

print("\nПример классификации:")
print("Предсказанный класс:", class_names[predicted_class])
print("Правильный класс:", class_names[actual_class])
print(f"Вероятность: {prediction[0][predicted_class] * 100:.2f}%")
