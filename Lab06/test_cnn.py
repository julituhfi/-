
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from tkinter import Tk, filedialog
from PIL import Image, ImageOps

from tensorflow.keras.models import load_model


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

# Путь к сохранённой модели
MODEL_PATH = Path(__file__).parent / "cnn_model.keras"


# Проверка наличия модели
if not MODEL_PATH.exists():
    print("Ошибка: файл cnn_model.keras не найден!")
    print("Сначала запустите train_cnn.py")
    raise SystemExit


# Загрузка обученной модели
print("Загрузка обученной нейронной сети...")
model = load_model(MODEL_PATH)

print("Модель успешно загружена!")


# Выбор изображения с компьютера
root = Tk()
root.withdraw()

file_path = filedialog.askopenfilename(
    title="Выберите изображение одежды или обуви",
    filetypes=[
        ("Изображения", "*.png *.jpg *.jpeg *.bmp"),
        ("Все файлы", "*.*")
    ]
)

root.destroy()

if not file_path:
    print("Изображение не выбрано.")
    raise SystemExit


# Загрузка и обработка изображения
image = Image.open(file_path).convert("L")

# Приведение к квадратному формату
image = ImageOps.pad(
    image,
    (28, 28),
    color=255
)

# Преобразование в массив
image_array = np.array(image)

# Fashion-MNIST содержит светлые объекты на тёмном фоне.
# При необходимости инвертируем изображение.
if image_array.mean() > 127:
    image_array = 255 - image_array

# Нормализация значений пикселей
image_array = image_array.astype("float32") / 255.0

# Добавление размерностей для CNN
image_array = image_array.reshape(1, 28, 28, 1)


# Классификация изображения
prediction = model.predict(image_array, verbose=0)

predicted_class = np.argmax(prediction[0])
confidence = prediction[0][predicted_class] * 100


# Вывод результатов
print("\nРЕЗУЛЬТАТ КЛАССИФИКАЦИИ")
print("Выбранный файл:", Path(file_path).name)
print("Предсказанный класс:", class_names[predicted_class])
print(f"Вероятность: {confidence:.2f}%")


# Отображение изображения и результата
plt.figure(figsize=(7, 5))

plt.imshow(image_array[0].squeeze(), cmap="gray")
plt.title(
    f"Результат: {class_names[predicted_class]}\n"
    f"Вероятность: {confidence:.2f}%"
)

plt.axis("off")
plt.tight_layout()
plt.show()


# Вывод вероятностей для всех классов
print("\nВероятности принадлежности к классам:")

for i, probability in enumerate(prediction[0]):
    print(
        f"{class_names[i]}: "
        f"{probability * 100:.2f}%"
    )
