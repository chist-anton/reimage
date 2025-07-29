import json
import os
import requests
from PIL import Image, ImageOps, ImageFilter # ImageFilter уже импортирован
import numpy as np
from skimage.color import rgb2lab, deltaE_cie76
from io import BytesIO
import gradio as gr
import datetime
import math
import traceback

# --- Конфигурация и вспомогательные функции ---
# (load_config, preprocess_palette, find_closest_color, resize_image_new, apply_blur - остаются без изменений)
# --- Вспомогательные функции (без изменений) ---

def load_config(config_path="config.json"):
    """Загружает конфигурацию (палитру и output_dir) из JSON файла."""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        if 'palette_rgb' not in config:
            raise ValueError("Ключ 'palette_rgb' отсутствует в конфигурации.")
        config['palette_rgb'] = {name: tuple(rgb) for name, rgb in config['palette_rgb'].items()}
        config.setdefault('output_dir', 'out')
        return config
    except FileNotFoundError:
        print(f"Ошибка: Файл конфигурации '{config_path}' не найден.")
        return None
    except json.JSONDecodeError:
        print(f"Ошибка: Неверный формат JSON в файле '{config_path}'.")
        return None
    except ValueError as e:
        print(f"Ошибка конфигурации: {e}")
        return None
    except Exception as e:
        print(f"Ошибка при загрузке конфигурации: {e}")
        return None

def preprocess_palette(palette_rgb):
    """Преобразует палитру RGB в LAB и хранит оба представления."""
    palette_processed = []
    for name, rgb in palette_rgb.items():
        rgb_normalized = np.array(rgb) / 255.0
        lab = rgb2lab(rgb_normalized.reshape(1, 1, 3))[0][0]
        palette_processed.append({"name": name, "rgb": rgb, "lab": lab})
    return palette_processed

def find_closest_color(pixel_value, palette_processed, metric='CIELAB'):
    """Находит ближайший цвет из палитры, используя указанную метрику (CIELAB или RGB)."""
    min_distance = float('inf')
    closest_color = None
    fallback_color = {"name": "Fallback Black", "rgb": (0, 0, 0), "lab": rgb2lab(np.array([[[0,0,0]]]))[0][0]}

    if not palette_processed: # Если палитра пуста
        return fallback_color

    for color_info in palette_processed:
        distance = float('inf')
        try:
            if metric == 'CIELAB':
                distance = deltaE_cie76(pixel_value, color_info["lab"])
            elif metric == 'RGB':
                palette_rgb = np.array(color_info["rgb"])
                pixel_rgb = np.array(pixel_value)
                distance = np.sqrt(np.sum((pixel_rgb - palette_rgb) ** 2))
            else:
                distance = deltaE_cie76(pixel_value, color_info["lab"])
        except Exception as e:
            print(f"Warning: Ошибка при вычислении расстояния для цвета {color_info['name']}: {e}")
            distance = float('inf')

        if distance < min_distance:
            min_distance = distance
            closest_color = color_info

    return closest_color if closest_color is not None else palette_processed[0] # Вернуть первый из палитры, если все вычисления провалились

def resize_image_new(img, max_dimension):
    """Изменяет размер изображения, если max_dimension > 0."""
    if max_dimension <= 0:
        return img
    width, height = img.size
    if max(width, height) <= max_dimension:
        return img
    print(f"Изменение размера с {width}x{height} до макс. стороны {max_dimension}px")
    resized_img = ImageOps.contain(img, (max_dimension, max_dimension), Image.Resampling.LANCZOS)
    print(f"Новый размер: {resized_img.size[0]}x{resized_img.size[1]}")
    return resized_img

def apply_blur(img, blur_radius):
    """Применяет Гауссово размытие, если blur_radius > 0."""
    if blur_radius <= 0:
        return img
    print(f"Применение Гауссова размытия с радиусом: {blur_radius}")
    return img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

# --- Основная функция обработки ---

# !!! Добавляем median_filter_size в аргументы !!!
def palettize_image(image_url, config_path_obj, max_dimension, blur_radius, distance_metric, median_filter_size):
    """
    Скачивает, обрабатывает и паллетизирует изображение с настраиваемыми параметрами,
    включая постобработку медианным фильтром.
    """
    processing_log = []

    # --- Загрузка конфига и изображения (без изменений) ---
    if not config_path_obj:
         processing_log.append("Ошибка: Файл конфигурации не предоставлен.")
         return None, "\n".join(processing_log)

    config_path = config_path_obj.name
    processing_log.append(f"Используется конфигурация: {config_path}")
    config = load_config(config_path)
    if config is None:
        processing_log.append("Ошибка: Не удалось загрузить конфигурацию.")
        return None, "\n".join(processing_log)

    # !!! Логируем новый параметр !!!
    processing_log.append(f"Параметры: Макс. размер = {max_dimension if max_dimension > 0 else 'Без изменений'}, Радиус размытия = {blur_radius}, Метрика = {distance_metric}, Медианный фильтр = {median_filter_size if median_filter_size >= 3 else 'Выкл'}")

    processing_log.append(f"Загрузка изображения по URL: {image_url}")
    try:
        response = requests.get(image_url, timeout=20)
        response.raise_for_status()
        img_data = BytesIO(response.content)
        img = Image.open(img_data)
    except requests.exceptions.RequestException as e:
        processing_log.append(f"Ошибка сети или URL: {e}")
        return None, "\n".join(processing_log)
    except IOError:
        processing_log.append("Ошибка: Не удалось открыть изображение. Возможно, URL ведет не на картинку.")
        return None, "\n".join(processing_log)
    except Exception as e:
        processing_log.append(f"Непредвиденная ошибка при загрузке: {e}")
        return None, "\n".join(processing_log)

    # --- Подготовка палитры (без изменений) ---
    processing_log.append("Предварительная обработка палитры...")
    try:
        palette_processed = preprocess_palette(config['palette_rgb'])
        if not palette_processed:
             raise ValueError("Палитра пуста или некорректна.")
        processing_log.append(f"Палитра содержит {len(palette_processed)} цветов.")
    except Exception as e:
        processing_log.append(f"Ошибка обработки палитры: {e}")
        return None, "\n".join(processing_log)

    # --- Подготовка изображения и основной цикл паллетизации (без изменений в логике цикла) ---
    processing_log.append("Обработка изображения...")
    try:
        img = img.convert('RGB')
        original_size = img.size
        img = resize_image_new(img, max_dimension)
        if img.size != original_size:
            processing_log.append(f"Размер изменен с {original_size[0]}x{original_size[1]} до {img.size[0]}x{img.size[1]}")
        img = apply_blur(img, blur_radius)
        if blur_radius > 0:
            processing_log.append(f"Применено Гауссово размытие с радиусом {blur_radius}")

        img_array = np.array(img)
        height, width, _ = img_array.shape
        processing_log.append(f"Размер изображения для паллетизации: {width}x{height}")
        output_array = np.zeros_like(img_array, dtype=np.uint8)
        used_colors = set()

        pixel_data_source = None
        if distance_metric == 'CIELAB':
            processing_log.append("Преобразование изображения в CIELAB...")
            img_array_normalized = img_array / 255.0
            pixel_data_source = rgb2lab(img_array_normalized)
        else:
             processing_log.append("Использование метрики RGB.")
             pixel_data_source = img_array

        processing_log.append("Поиск ближайших цветов палитры...")
        for y in range(height):
            for x in range(width):
                pixel_value = pixel_data_source[y, x]
                closest_color_info = find_closest_color(pixel_value, palette_processed, distance_metric)
                output_array[y, x] = closest_color_info["rgb"]
                used_colors.add(closest_color_info["name"])

            if y % max(1, height // 20) == 0 or y == height - 1 :
                 print(f"Обработано строк: {y+1}/{height}")

        # --- Создание изображения из массива ---
        output_image = Image.fromarray(output_array, 'RGB')

        # !!! ПРИМЕНЕНИЕ МЕДИАННОГО ФИЛЬТРА (ПОСТОБРАБОТКА) !!!
        # Медианный фильтр требует нечетный размер >= 3
        if isinstance(median_filter_size, (int, float)) and median_filter_size >= 3:
            # Убедимся, что размер нечетный
            size = int(median_filter_size)
            if size % 2 == 0:
                size += 1 # Делаем нечетным, если было четным >= 3
            processing_log.append(f"Применение медианного фильтра с размером ядра: {size}x{size}")
            print(f"Применение медианного фильтра с размером ядра: {size}x{size}")
            try:
                output_image = output_image.filter(ImageFilter.MedianFilter(size=size))
            except Exception as e:
                 processing_log.append(f"Предупреждение: Не удалось применить медианный фильтр: {e}")

    except Exception as e:
        processing_log.append(f"Ошибка во время обработки изображения: {e}")
        processing_log.append(traceback.format_exc())
        # Попытаемся вернуть то, что есть, если ошибка не критична
        if 'output_image' in locals():
             processing_log.append("Возвращается частично обработанное изображение из-за ошибки.")
             # Пробуем сохранить то, что получилось до ошибки фильтрации или др.
             # (Логика сохранения продублирована ниже, можно вынести в функцию)
        else:
            return None, "\n".join(processing_log)


    # --- Сохранение результата (без изменений в логике сохранения) ---
    try:
        output_dir = config.get('output_dir', 'out')
        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            base_name = os.path.basename(requests.utils.urlparse(image_url).path)
            file_name_part, _ = os.path.splitext(base_name)
            if not file_name_part or file_name_part == '/':
                 file_name_part = "image"
            file_name_part = "".join(c if c.isalnum() or c in ('_', '-') else '_' for c in file_name_part)
            file_name_part = file_name_part[:50]
        except Exception:
            file_name_part = "image"

        # !!! Добавим параметры в имя файла для удобства !!!
        params_str = f"_sz{max_dimension}_blur{blur_radius}_m{distance_metric}_med{median_filter_size}"
        output_filename = f"{file_name_part}_palettized{params_str}_{timestamp}.jpg"
        output_path = os.path.join(output_dir, output_filename)

        processing_log.append(f"Сохранение результата в: {output_path}")
        output_image.save(output_path, 'JPEG', quality=95)

        # Информация об использованных цветах добавляется в конце лога
        used_colors_list = sorted(list(used_colors))
        processing_log.append(f"Использованные цвета ({len(used_colors_list)}): {', '.join(used_colors_list)}")

        return output_path, "\n".join(processing_log)

    except Exception as e:
        processing_log.append(f"Ошибка при сохранении файла: {e}")
        processing_log.append(traceback.format_exc())
        # Если не удалось сохранить, вернем None для пути, но покажем лог
        return None, "\n".join(processing_log)


# --- Создание интерфейса Gradio ---

print("Запуск интерфейса Gradio...")

with gr.Blocks() as iface:
    gr.Markdown("# Image Palettizer")
    gr.Markdown("Преобразует изображение из интернета в упрощенную версию, используя цвета из вашей палитры. Настройте параметры ниже.")

    with gr.Row():
        with gr.Column(scale=2):
            image_url = gr.Textbox(label="Image URL", placeholder="Вставьте URL изображения сюда...")
            config_file = gr.File(label="Config JSON File", value="config.json", file_types=['.json'])
            run_button = gr.Button("Generate Palettized Image", variant="primary")
        with gr.Column(scale=1):
            gr.Markdown("### Настройки обработки")
            max_dimension_slider = gr.Slider(minimum=0, maximum=4000, step=100, value=800,
                                             label="Макс. размер стороны (0 = без изменений)")
            blur_radius_slider = gr.Slider(minimum=0.0, maximum=10.0, step=0.1, value=0.0,
                                           label="Предварительное размытие (Gaussian Blur Radius, 0 = выкл)")
            distance_metric_dropdown = gr.Dropdown(choices=["CIELAB", "RGB"], value="CIELAB",
                                                   label="Метрика расстояния цветов")
            # !!! Новый слайдер для медианного фильтра !!!
            # Значения 0 (выкл), 3, 5, 7. Шаг 2 позволяет выбрать только нечетные.
            median_filter_slider = gr.Slider(minimum=0, maximum=9, step=2, value=0, # 0 выключено, потом 3, 5, 7, 9
                                              label="Постобработка: Медианный фильтр (0=выкл, 3=слабый, 5=средний)")

    with gr.Row():
        output_image = gr.Image(label="Palettized Image", type="filepath")
        processing_info = gr.Textbox(label="Processing Info & Used Colors", lines=15, interactive=False) # Увеличил кол-во строк

    # !!! Обновляем inputs для кнопки и примеров !!!
    inputs_list = [
        image_url,
        config_file,
        max_dimension_slider,
        blur_radius_slider,
        distance_metric_dropdown,
        median_filter_slider # Добавляем новый слайдер
    ]

    run_button.click(
        fn=palettize_image,
        inputs=inputs_list,
        outputs=[
            output_image,
            processing_info
        ]
    )

    gr.Examples(
        examples=[
            # Пример без фильтра
            ["https://i.postimg.cc/PJ2qhdnM/3314f1a0d3d77bc74ada982ab1a948c4.jpg", "config.json", 800, 0.5, "CIELAB", 0],
            # Пример с небольшим размытием и слабым медианным фильтром
            ["https://upload.wikimedia.org/wikipedia/commons/3/3b/Raspberries_(Rubus_idaeus).jpg", "config.json", 800, 0.5, "CIELAB", 3],
             # Пример со средним медианным фильтром
            ["https://upload.wikimedia.org/wikipedia/commons/3/3b/Raspberries_(Rubus_idaeus).jpg", "config.json", 800, 0.5, "CIELAB", 5],
            # Пример для логотипа (без размытия, но с фильтром)
            ["https://www.python.org/static/community_logos/python-logo-master-v3-TM.png", "config.json", 600, 0.0, "RGB", 3],
        ],
        inputs=inputs_list, # Убедитесь, что inputs соответствует функции
        outputs=[output_image, processing_info], # И outputs тоже
        fn=palettize_image, # Нужно указать функцию и для примеров
        cache_examples=False
    )


if __name__ == "__main__":
    iface.launch()