# main_ui.py
import json
import os
import requests
from PIL import Image, ImageOps, ImageFilter
import numpy as np
import cv2 # Используется для Bilateral Filter
try:
    from skimage.color import rgb2lab, deltaE_cie76
    # Теперь slic импортируется только если skimage доступна
    from skimage.segmentation import slic
    skimage_available = True
except ImportError:
    print("ПРЕДУПРЕЖДЕНИЕ: scikit-image не найдена. CIELAB метрика, LAB диттеринг и СЕГМЕНТАЦИЯ недоступны.")
    skimage_available = False
    # Заглушки для функций, если библиотека недоступна
    def rgb2lab(img): raise ImportError("scikit-image not installed for CIELAB")
    def deltaE_cie76(lab1, lab2): raise ImportError("scikit-image not installed for CIELAB")
    # Условное определение slic или заглушки
    try:
        from skimage.segmentation import slic
    except ImportError:
        def slic(img, n_segments, compactness, sigma):
            print("Skimage segmentation (SLIC) is not available.")
            # Возвращаем фиктивные сегменты (все пиксели в одном сегменте)



from io import BytesIO
import gradio as gr
import datetime
import math
import traceback
import sys


# Проверяем, был ли skeleton_stroke_visualizer успешно импортирован
skeleton_stroke_available = 'skeleton_stroke_visualizer' in sys.modules
if not skeleton_stroke_available:
     try:
         from skeleton_stroke_visualizer import generate_skeleton_stroke_visualization
         skeleton_stroke_available = True
         print("Модуль skeleton_stroke_visualizer успешно импортирован.")
     except ImportError:
         print("ОШИБКА: Импорт skeleton_stroke_visualizer не удался. Функция генерации мазков будет недоступна.")
         generate_skeleton_stroke_visualization = None
         skeleton_stroke_available = False

# Проверка OpenCV для Bilateral Filter
try:
    import cv2
    opencv_available = True
except ImportError:
    print("\n***\nПРЕДУПРЕЖДЕНИЕ: Модуль OpenCV (cv2) не найден.\nБиллатеральный фильтр недоступен.\nУстановите: pip install opencv-python\n***")
    opencv_available = False
    # Заглушка для Bilateral Filter, если OpenCV недоступен
    def dummy_bilateral_filter(img_np_rgb_uint8, d, sigma_color, sigma_space):
        if d is not None and d > 0: print("Биллатеральный фильтр недоступен: OpenCV не установлен.")
        return img_np_rgb_uint8
    # Переопределяем apply_bilateral_filter на заглушку
    apply_bilateral_filter = dummy_bilateral_filter

def apply_bilateral_filter(img_array_rgb, d, sigma_color, sigma_space):
    """Применяет билатеральный фильтр к RGB изображению (NumPy array)."""
    if not (isinstance(d, int) and d > 0 and
            isinstance(sigma_color, (int, float)) and sigma_color > 0 and
            isinstance(sigma_space, (int, float)) and sigma_space > 0):
        # print("Info: Билатеральный фильтр не применяется из-за невалидных параметров.")
        return img_array_rgb # Возвращаем оригинал, если параметры некорректны

    print(f"Применение билатерального фильтра: d={d}, sigmaColor={sigma_color}, sigmaSpace={sigma_space}")
    # cv2.bilateralFilter работает с BGR или GRAY, поэтому конвертируем RGB -> BGR
    img_bgr = cv2.cvtColor(img_array_rgb, cv2.COLOR_RGB2BGR)
    filtered_bgr = cv2.bilateralFilter(img_bgr, d, sigma_color, sigma_space)
    # Конвертируем обратно в RGB
    filtered_rgb = cv2.cvtColor(filtered_bgr, cv2.COLOR_BGR2RGB)
    return filtered_rgb

# --- Вспомогательные функции ---
def load_config(config_path="config.json"):
    """Загружает конфигурацию."""
    # Добавлена проверка существования файла config_path
    if config_path is None or not os.path.exists(config_path):
        print(f"Внимание: Файл конфигурации '{config_path}' не найден или путь не указан. Используются жестко заданные дефолты.")
        # Создаем минимальный конфиг с дефолтами
        config = {
             "palette_rgb": {"White": [255, 255, 255], "Black": [0, 0, 0]},
             "output_dir": "out",
             "skeleton_stroke_settings": {}, # Будут заполнены дефолтами ниже
             "palettizer_settings": {} # Будут заполнены дефолтами ниже
        }
    else:
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            print(f"Конфигурация загружена из '{config_path}'.")
            if 'palette_rgb' not in config: raise ValueError("Ключ 'palette_rgb' отсутствует.")
            config['palette_rgb'] = {name: tuple(map(int, rgb)) for name, rgb in config['palette_rgb'].items()}

        except json.JSONDecodeError:
            print(f"Ошибка: Неверный формат JSON '{config_path}'. Используются жестко заданные дефолты.")
            config = {
                 "palette_rgb": {"White": [255, 255, 255], "Black": [0, 0, 0]},
                 "output_dir": "out",
                 "skeleton_stroke_settings": {},
                 "palettizer_settings": {}
            }
        except ValueError as e:
            print(f"Ошибка конфигурации: {e}. Используются жестко заданные дефолты.")
            config = {
                 "palette_rgb": {"White": [255, 255, 255], "Black": [0, 0, 0]},
                 "output_dir": "out",
                 "skeleton_stroke_settings": {},
                 "palettizer_settings": {}
            }
        except Exception as e:
            print(f"Ошибка загрузки конфигурации: {e}\n{traceback.format_exc()}. Используются жестко заданные дефолты.")
            config = {
                 "palette_rgb": {"White": [255, 255, 255], "Black": [0, 0, 0]},
                 "output_dir": "out",
                 "skeleton_stroke_settings": {},
                 "palettizer_settings": {}
            }
    config.setdefault('output_dir', 'out')

    # Дефолты для skeleton_stroke_settings
    default_skeleton_strokes = {
        "target_canvas_width_cm": 15.0, "target_canvas_height_cm": 20.0, "output_dpi": 150,
        "wide_brush_width_mm": 10.0, "thin_brush_width_mm": 3.0, "thickness_threshold_factor": 1.0,
        "min_stroke_width_px": 2, "min_stroke_length_px": 3, "max_stroke_length_mm": 50.0,
        "stroke_overlap": 0.5, "stroke_alpha_percent": 70.0, "paint_order": 'DarkToLight',
        "stroke_angle_mode": 'DominantDirection', "angle_jitter": 10.0,
        "wet_effect_blur_sigma": 0.0,
        "fill_small_holes": True, # New default
        "small_hole_max_area_mm2": 1.0, 
        "small_hole_max_area_px": 20,
        # "promotion_min_area_px" and "promotion_max_area_px" are removed
        "fill_tiny_details": True, # New default
        "tiny_detail_max_area_px": 25, # New default
        "tiny_detail_brush_type": "thin", # New default
        "enable_collinear_merge": True, # New default for collinear merge
        "collinear_angle_tolerance_deg": 5.0,
        "collinear_max_distance_mm": 1.0,
        "collinear_max_gap_mm": 2.0,
        "collinear_preferred_orientation": "Any", # Новый дефолт
        "collinear_orientation_angle_tolerance_deg": 15.0, # Новый дефолт
        "collinear_max_merged_length_mm": 100.0,
        "canvas_color": [255, 255, 255], "output_dir": "out"
    }
    skeleton_stroke_settings = config.get('skeleton_stroke_settings', {})
    for key, value in default_skeleton_strokes.items(): skeleton_stroke_settings.setdefault(key, value)
    config['skeleton_stroke_settings'] = skeleton_stroke_settings

    # Дефолты для palettizer_settings (ВКЛЮЧАЯ BILATERAL FILTER SETTINGS)
    default_palettizer_settings = {
        "max_dimension": 800,
        "blur_radius": 0.0,
        "distance_metric": "CIELAB",
        "median_filter_size": 0,
        "prefer_lighter_tolerance": 0.0,
        "dithering_method": "None",
        "segmentation_method": "None",
        "slic_n_segments": 500,
        "slic_compactness": 10.0,
        "slic_sigma": 0.0,
        "bilateral_filter_settings": { # Дефолты для Bilateral Filter
            "d": 0,
            "sigma_color": 75,
            "sigma_space": 75
        }
    }
    palettizer_settings = config.get('palettizer_settings', {})
    for key, value in default_palettizer_settings.items(): palettizer_settings.setdefault(key, value)

    # Также убедимся, что bilateral_filter_settings существует и имеет дефолты
    bilateral_settings = palettizer_settings.get('bilateral_filter_settings', {})
    default_bilateral_settings = default_palettizer_settings['bilateral_filter_settings']
    for key, value in default_bilateral_settings.items(): bilateral_settings.setdefault(key, value)
    palettizer_settings['bilateral_filter_settings'] = bilateral_settings

    config['palettizer_settings'] = palettizer_settings


    # Конвертация цветов в кортежи int
    settings_to_tuple = { 'skeleton_stroke_settings': ['canvas_color'] }
    for section, keys in settings_to_tuple.items():
         if section in config:
             for key in keys:
                 if key in config[section] and isinstance(config[section][key], list):
                     try: config[section][key] = tuple(map(int, config[section][key]))
                     except TypeError: print(f"Warning: Не удалось конвертировать цвет '{key}' в секции '{section}' в кортеж int.")

    return config


# preprocess_palette и find_closest_color
def preprocess_palette(palette_rgb):
    """Преобразует палитру RGB в LAB (если scikit-image доступна)."""
    palette_processed = []
    for name, rgb_value in palette_rgb.items(): # Изменил имя переменной для ясности
        lab_value = None
        if skimage_available:
            try:
                rgb_normalized = np.array(rgb_value) / 255.0
                lab_value = rgb2lab(rgb_normalized.reshape(1, 1, 3))[0][0]
            except Exception as e:
                print(f"Warning: Не удалось рассчитать LAB для цвета палитры '{name}': {e}")
        # Убедимся, что rgb_value сохраняется как кортеж int
        palette_processed.append({"name": name, "rgb": tuple(map(int, rgb_value)), "lab": lab_value})
    return palette_processed


def find_closest_color(pixel_value, palette_processed, metric='CIELAB', prefer_lighter_tolerance=0.0):
    """
    Находит ближайший цвет из палитры.
    pixel_value: для CIELAB - массив LAB, для RGB - кортеж/список RGB.
    """
    if metric == 'CIELAB' and not skimage_available:
        print("Warning: scikit-image не доступен, используется метрика RGB вместо CIELAB.")
        metric = 'RGB'

    min_distance = float('inf')
    best_match_color_info = None # Изменено имя переменной для ясности

    # Определение fallback_color с ключом "rgb"
    fallback_color = {
        "name": "Fallback Black",
        "rgb": (0, 0, 0), # Ключ "rgb" здесь есть
        "lab": np.array([0.0, 0.0, 0.0]) if skimage_available else None
    }

    if not palette_processed:
        # Если палитра пуста, возвращаем fallback_color, который содержит 'rgb'
        return fallback_color

    # Первый проход: найти абсолютно лучший цвет и минимальное расстояние
    for color_info in palette_processed:
        distance = float('inf')
        try:
            if metric == 'CIELAB':
                # Проверяем, что у цвета есть LAB значение (он мог быть None из preprocess_palette)
                if color_info.get("lab") is None: # Используем .get() для безопасного доступа
                    # print(f"Warning: LAB value is None for palette color {color_info.get('name')}, skipping for CIELAB metric.")
                    continue # Пропускаем этот цвет, если LAB нет
                distance = deltaE_cie76(pixel_value, color_info["lab"])
            elif metric == 'RGB':
                # Убедимся, что color_info["rgb"] существует и является кортежем/списком
                palette_rgb_value = color_info.get("rgb")
                if palette_rgb_value is None:
                    # print(f"Warning: RGB value is None for palette color {color_info.get('name')}, skipping for RGB metric.")
                    continue # Пропускаем
                palette_rgb_np = np.array(palette_rgb_value)
                pixel_rgb_np = np.array(pixel_value) # pixel_value должен быть RGB здесь
                distance = np.sqrt(np.sum((pixel_rgb_np - palette_rgb_np) ** 2))
        except Exception as e:
            print(f"Warning: Ошибка вычисления расстояния для {color_info.get('name', 'UnknownColor')}: {e}")
            distance = float('inf')

        if distance < min_distance:
            min_distance = distance
            best_match_color_info = color_info

    # Если best_match_color_info так и не был назначен (например, все цвета в палитре вызвали ошибку или были пропущены)
    if best_match_color_info is None:
        # Если палитра не пуста, но лучший не найден, берем первый элемент палитры
        # (он должен содержать "rgb", если preprocess_palette отработал)
        # или fallback, если палитра оказалась пустой после фильтрации (маловероятно)
        best_match_color_info = palette_processed[0] if palette_processed else fallback_color
        if best_match_color_info and "rgb" not in best_match_color_info: # Дополнительная проверка
            print(f"Warning: Fallback to first palette item which lacks 'rgb': {best_match_color_info}. Using absolute fallback.")
            best_match_color_info = fallback_color # Используем абсолютный fallback


    # Второй проход: если включена опция предпочтения более светлых
    if prefer_lighter_tolerance > 0 and metric == 'CIELAB' and best_match_color_info: # Добавлена проверка best_match_color_info
        good_candidates = []
        for color_info in palette_processed:
            # Проверяем наличие "lab" и "rgb"
            if color_info.get("lab") is None or color_info.get("rgb") is None:
                continue
            distance = deltaE_cie76(pixel_value, color_info["lab"])
            # Собираем кандидатов, чье расстояние не сильно хуже лучшего
            if distance <= min_distance * (1.0 + prefer_lighter_tolerance):
                good_candidates.append(color_info)

        if good_candidates:
            # Из хороших кандидатов выбираем самый светлый (наибольшее L*)
            # и убеждаемся, что у него есть 'rgb'
            potential_best = max(good_candidates, key=lambda c: c["lab"][0]) # L* это lab[0]
            if "rgb" in potential_best:
                best_match_color_info = potential_best
            else:
                 print(f"Warning: Selected lighter candidate lacks 'rgb': {potential_best}. Using previous best or fallback.")
                 if not best_match_color_info or "rgb" not in best_match_color_info: # Если и предыдущий плох
                     best_match_color_info = fallback_color


    # Финальная проверка: если best_match_color_info все еще None или не содержит "rgb", возвращаем fallback
    if best_match_color_info is None or "rgb" not in best_match_color_info:
        print(f"Warning: best_match_color_info is problematic ({best_match_color_info}). Returning fallback_color.")
        return fallback_color

    return best_match_color_info
def resize_image_new(img, max_dimension):
    if max_dimension <= 0: return img
    width, height = img.size
    if max(width, height) <= max_dimension: return img
    print(f"Изменение размера с {width}x{height} до макс. стороны {max_dimension}px")
    # Используем Resampling.LANCZOS для лучшего качества при уменьшении
    resized_img = ImageOps.contain(img, (max_dimension, max_dimension), Image.Resampling.LANCZOS)
    print(f"Новый размер: {resized_img.size[0]}x{resized_img.size[1]}")
    return resized_img

def apply_blur(img, blur_radius):
    if blur_radius <= 0: return img
    print(f"Применение Гауссова размытия с радиусом: {blur_radius}")
    return img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

# --- ФУНКЦИЯ ДЛЯ БИЛАТЕРАЛЬНОГО ФИЛЬТРА (ПРОВЕРКА НА НАЛИЧИЕ OPENCV) ---
# Перенесена выше, чтобы заглушка работала


def palettize_image(
    image_url,                       # 1
    config_path_obj,                 # 2
    max_dimension,                   # 3
    blur_radius,                     # 4
    bilateral_d,                     # 5
    bilateral_sigma_color,           # 6
    bilateral_sigma_space,           # 7
    distance_metric,                 # 8
    median_filter_size,              # 9
    prefer_lighter_tol_ui            # 10
):
    """Скачивает, обрабатывает и паллетизирует изображение. Сохраняет в PNG."""
    processing_log = []; output_image_path = None
    # ... (проверки config_path_obj и загрузка config) ...
    if not config_path_obj: processing_log.append("Ошибка: Файл конфигурации не предоставлен."); return None, "\n".join(processing_log), None
    # Проверяем, что объект файла имеет атрибут 'name'
    if not hasattr(config_path_obj, 'name'):
         processing_log.append(f"Ошибка: Ожидался объект файла конфигурации Gradio (UploadResponse), получен {type(config_path_obj)}");
         return None, "\n".join(processing_log), None

    config_path = config_path_obj.name; processing_log.append(f"Используется конфигурация: {config_path}")
    config = load_config(config_path)
    if config is None: processing_log.append("Ошибка: Не удалось загрузить конфигурацию."); return None, "\n".join(processing_log), None

    # Получаем palettizer_settings из конфига, используем дефолты, если нет
    palettizer_config_settings = config.get('palettizer_settings', {})

    # Используем значение из UI, если оно передано, иначе берем из конфига или дефолт
    # Важно: Gradio Number и Slider могут возвращать None, если поле пустое или слайдер сброшен
    # Проверяем, что prefer_lighter_tol_ui не None перед попыткой float()
    prefer_lighter_tolerance = float(prefer_lighter_tol_ui) if prefer_lighter_tol_ui is not None else palettizer_config_settings.get('prefer_lighter_tolerance', 0.0)

    if distance_metric == 'CIELAB' and not skimage_available:
        processing_log.append("ПРЕДУПРЕЖДЕНИЕ: scikit-image не найдена. Используется метрика RGB вместо CIELAB.")
        distance_metric = 'RGB'
        # Если переключились на RGB, опция предпочтения светлых бесполезна
        if prefer_lighter_tolerance > 0:
            processing_log.append("ПРЕДУПРЕЖДЕНИЕ: Опция 'предпочитать светлые' отключена, т.к. CIELAB недоступен.")
            prefer_lighter_tolerance = 0.0 # Сбрасываем, т.к. она не работает без CIELAB

    # Убедимся, что median_filter_size - целое число (Gradio Slider step=2 дает int)
    median_filter_size_int = int(median_filter_size) if median_filter_size is not None else 0

    processing_log.append(f"Параметры: Макс. размер = {max_dimension if max_dimension > 0 else 'Без изменений'}, Радиус размытия = {blur_radius}")
    processing_log.append(f"Паллетизация: Метрика = {distance_metric}, Предп.светлые (tol={prefer_lighter_tolerance:.2f}), Медианный фильтр = {median_filter_size_int if median_filter_size_int >= 3 else 'Выкл'}") # Убрали старые параметры

    # !!! ИНИЦИАЛИЗИРУЕМ img ПЕРЕД ЗАГРУЗКОЙ !!!
    img = None # img должен быть None перед блоком try/except загрузки

    processing_log.append(f"Загрузка изображения по URL: {image_url}")
    try:
        if not image_url or not image_url.lower().startswith(('http://', 'https://')):
            raise ValueError("Некорректный URL изображения. Должен начинаться с http:// или https://")
        response = requests.get(image_url, timeout=20)
        response.raise_for_status() # Проверка на HTTP ошибки (4xx, 5xx)
        # Проверка MIME типа (опционально, но полезно)
        if 'content-type' in response.headers and 'image' not in response.headers['content-type']:
             raise ValueError(f"URL ведет не на изображение. MIME тип: {response.headers['content-type']}")

        img_data = BytesIO(response.content)
        img = Image.open(img_data) # img определяется здесь как PIL Image

    except ValueError as e:
        processing_log.append(f"Ошибка URL или контента: {e}")
        return None, "\n".join(processing_log), None, None # Возвращаем 4 None, как ожидает Gradio

    except requests.exceptions.RequestException as e:
        processing_log.append(f"Ошибка сети или URL: {e}")
        return None, "\n".join(processing_log), None, None # Возвращаем 4 None

    except IOError:
        processing_log.append("Ошибка: Не удалось открыть изображение. Возможно, URL ведет не на картинку или формат не поддерживается PIL.")
        return None, "\n".join(processing_log), None, None # Возвращаем 4 None

    except Exception as e:
        processing_log.append(f"Непредвиденная ошибка при загрузке: {e}")
        processing_log.append(traceback.format_exc())
        return None, "\n".join(processing_log), None, None # Возвращаем 4 None


    processing_log.append("Предварительная обработка палитры...")
    try:
        # config['palette_rgb'] должен быть словарем {name: (R,G,B)}
        palette_processed = preprocess_palette(config.get('palette_rgb', {})) # Используем .get с дефолтом
        if not palette_processed:
            # Это произойдет, если palette_rgb отсутствует или пуста в конфиге
            raise ValueError("Палитра в конфигурации пуста или некорректна.")
        processing_log.append(f"Палитра содержит {len(palette_processed)} цветов.")
    except Exception as e:
        processing_log.append(f"Ошибка обработки палитры: {e}")
        processing_log.append(traceback.format_exc())
        return None, "\n".join(processing_log), None, None # Возвращаем 4 None


    processing_log.append("Обработка изображения...")
    output_image_obj_pil = None
    try:
        # !!! ДОБАВЛЯЕМ ПРОВЕРКУ, ЧТО img БЫЛ ЗАГРУЖЕН !!!
        if img is None:
            # Это сообщение уже должно было быть поймано в блоке загрузки,
            # но как последняя линия обороны.
            raise ValueError("Изображение не было загружено корректно на предыдущем этапе.")

        img = img.convert('RGB') # Теперь img точно определен как PIL Image (RGB)
        original_size = img.size

        # Изменение размера
        img = resize_image_new(img, max_dimension)
        if img.size != original_size:
            processing_log.append(f"Размер изменен с {original_size[0]}x{original_size[1]} до {img.size[0]}x{img.size[1]}")

        # Предварительное Гауссово размытие
        img = apply_blur(img, blur_radius)
        # Логирование размытия уже внутри apply_blur

        # --- ЭТОТ КОД НУЖНО УДАЛИТЬ ИЛИ ЗАКОММЕНТИРОВАТЬ ---
        # # Применение билатерального фильтра (если включен) - ЭТОТ КОД НУЖНО УДАЛИТЬ
        # # Нужны значения для bilateral_d, bilateral_sigma_color, bilateral_sigma_space
        # # Этого нет в UI и документации для Шага 1
        # # img_array_rgb_uint8 = np.array(img) # Преобразование в NumPy (если нужно перед билатеральным)
        # # if isinstance(bilateral_d, int) and bilateral_d > 0:
        # #     processing_log.append(f"Применение билатерального фильтра (d={bilateral_d}, scr={bilateral_sigma_color}, ssp={bilateral_sigma_space})")
        # #     # apply_bilateral_filter НЕ ОПРЕДЕЛЕНА - ВЫЗЫВАЕТ NameError
        # #     # img_array_rgb_uint8 = apply_bilateral_filter(img_array_rgb_uint8, bilateral_d, bilateral_sigma_color, bilateral_sigma_space)
        # --- КОНЕЦ УДАЛЯЕМОГО КОДА ---


        # Преобразование PIL Image в NumPy array (после всех фильтров PIL)
        img_array = np.array(img) # Теперь img_array корректно содержит результат после Гауссова размытия
        height, width, _ = img_array.shape
        processing_log.append(f"Размер изображения для паллетизации: {width}x{height}")


        # Подготовка данных в зависимости от метрики расстояния
        pixel_data_for_distance = None
        if distance_metric == 'CIELAB':
            processing_log.append("Преобразование изображения в CIELAB...")
            try:
                img_array_normalized = img_array / 255.0 # Normalizing to [0, 1] for rgb2lab
                # rgb2lab expects shape (..., 3)
                pixel_data_for_distance = rgb2lab(img_array_normalized)
            except Exception as e:
                # Fallback to RGB if CIELAB conversion fails (e.g. weird pixel values or skimage issue)
                processing_log.append(f"Ошибка конвертации в CIELAB ({e}). Используется метрика RGB.")
                distance_metric = 'RGB' # Принудительно меняем метрику
                pixel_data_for_distance = img_array # Используем исходные RGB данные (0-255)
                # Также отключаем 'prefer_lighter_tolerance' если CIELAB недоступен/сломался
                if prefer_lighter_tolerance > 0:
                    processing_log.append("Предупреждение: Опция 'предпочитать светлые' отключена, т.к. CIELAB недоступен.")
                    prefer_lighter_tolerance = 0.0

        else: # Если выбрана метрика RGB или переключились на нее из-за ошибки
            processing_log.append("Использование метрики RGB.")
            pixel_data_for_distance = img_array # Используем исходные RGB данные (0-255)

        # --- Основной цикл паллетизации ---
        processing_log.append("Поиск ближайших цветов палитры...")
        output_array = np.zeros_like(img_array, dtype=np.uint8) # Холст для результата
        used_colors = set() # Для отслеживания использованных цветов

        # Итерируем по каждому пикселю
        for y in range(height):
            for x in range(width):
                # Получаем значение пикселя в нужном формате (LAB или RGB)
                pixel_value_for_dist = pixel_data_for_distance[y, x]
                # Находим ближайший цвет из предобработанной палитры
                closest_color_info = find_closest_color(
                    pixel_value_for_dist,
                    palette_processed,
                    distance_metric,
                    prefer_lighter_tolerance
                )
                # Устанавливаем цвет пикселя в выходном массиве
                output_array[y, x] = closest_color_info["rgb"]
                # Добавляем имя цвета в набор использованных цветов
                used_colors.add(closest_color_info["name"])

            # Опционально: выводим прогресс в консоль
            if y % max(1, height // 20) == 0 or y == height - 1:
                print(f"Обработано строк: {y+1}/{height}")

        # Преобразование NumPy array обратно в PIL Image
        output_image_obj_pil = Image.fromarray(output_array, 'RGB')

        # --- Применение Медианного фильтра (если включен) ---
        # Проверяем, что размер фильтра >= 3 и нечетный
        if median_filter_size_int >= 3 and median_filter_size_int % 2 != 0:
            size = median_filter_size_int
            processing_log.append(f"Применение медианного фильтра с размером ядра: {size}x{size}")
            processing_log.append("ВНИМАНИЕ: Медианный фильтр может исказить цвета!")
            print(f"Применение медианного фильтра с размером ядра: {size}x{size}")
            try:
                output_image_obj_pil = output_image_obj_pil.filter(ImageFilter.MedianFilter(size=size))
            except Exception as e:
                 # Log warning but don't fail the whole process
                 processing_log.append(f"Предупреждение: Не удалось применить медианный фильтр: {e}")

    except Exception as e:
        processing_log.append(f"Ошибка во время обработки изображения: {e}");
        processing_log.append(traceback.format_exc())
        return None, "\n".join(processing_log), None, None # Возвращаем 4 None

    # --- Сохранение результата ---
    try:
        output_dir = config.get('output_dir', 'out');
        os.makedirs(output_dir, exist_ok=True);
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S");

        # Формируем имя файла на основе URL
        try:
            # Парсим URL для получения имени файла
            parsed_url = requests.utils.urlparse(image_url)
            base_name = os.path.basename(parsed_url.path)
            # Отделяем имя файла от расширения
            file_name_part, _ = os.path.splitext(base_name)
            # Очищаем имя файла от недопустимых символов
            file_name_part = "".join(c if c.isalnum() or c in ('_', '-') else '_' for c in file_name_part)[:50]; # Ограничиваем длину
            if not file_name_part or file_name_part == '/': # Если имя получилось пустым или корнем
                file_name_part = "image"
        except Exception:
             # Fallback имя, если парсинг или очистка не удались
            file_name_part = "image"

        # Формируем строку параметров для имени файла
        params_str = f"_sz{max_dimension}_blur{blur_radius}_m{distance_metric}_med{median_filter_size_int}_prefL{prefer_lighter_tolerance:.1f}"
        # Формируем финальное имя файла
        output_filename = f"{file_name_part}_palettized{params_str}_{timestamp}.png";
        output_path = os.path.join(output_dir, output_filename);

        processing_log.append(f"Сохранение паллетизированного результата в: {output_path}");

        # Убедимся, что PIL Image объект был создан
        if output_image_obj_pil is not None and isinstance(output_image_obj_pil, Image.Image):
            output_image_obj_pil.save(output_path, format='PNG');
            output_image_path = output_path # Путь успешно сохраненного файла
        else:
            processing_log.append("Ошибка: Не удалось создать финальное изображение для сохранения.")
            output_image_path = None # Устанавливаем None, если сохранение не удалось

        # Добавляем список использованных цветов в лог
        if 'used_colors' in locals(): # Проверяем, что набор used_colors был создан
            used_colors_list = sorted(list(used_colors));
            processing_log.append(f"Использованные цвета ({len(used_colors_list)}): {', '.join(used_colors_list)}")

        # Возвращаем 4 значения: отображаемое изображение, лог, путь для передачи на следующий шаг, и None для четвертого выхода
        return output_image_path, "\n".join(processing_log), output_image_path 

    except Exception as e:
        processing_log.append(f"Ошибка при сохранении файла: {e}");
        processing_log.append(traceback.format_exc())
        return None, "\n".join(processing_log), None, None # Возвращаем 4 None
    
def run_skeleton_stroke_wrapper(palettized_image_path, config_path_obj,
                                target_canvas_width_cm, target_canvas_height_cm, output_dpi,
                                wide_brush_width_mm, thin_brush_width_mm,
                                thickness_threshold_factor,
                                max_stroke_length_mm,
                                fill_small_holes_ui, small_hole_max_area_mm2_ui,
                                # promotion_min_area_px_ui, promotion_max_area_px_ui are removed
                                fill_tiny_details_ui, # New
                                tiny_detail_max_area_px_ui, 
                                enable_collinear_merge_ui, # New
                                collinear_angle_tolerance_deg_ui, # New UI
                                collinear_max_distance_mm_ui,   # New UI
                                collinear_max_gap_mm_ui,        # New UI
                                collinear_preferred_orientation_ui, # New UI
                                collinear_orientation_angle_tolerance_deg_ui_new, # New UI
                                collinear_max_merged_length_mm_ui, # New UI
                                tiny_detail_brush_type_ui, # New
                                stroke_overlap, stroke_alpha_percent,
                                paint_order, stroke_angle_mode, angle_jitter,
                                wet_effect_blur_sigma):
    """Загружает конфиг и вызывает generate_skeleton_stroke_visualization."""
    if not skeleton_stroke_available or generate_skeleton_stroke_visualization is None:
        return None, [], [], None, "Ошибка: Модуль skeleton_stroke_visualizer не импортирован или функция недоступна."

    if not palettized_image_path or not os.path.exists(palettized_image_path):
         return None, [], [], None, f"Ошибка: Паллетизированное изображение не найдено по пути: {palettized_image_path}. Выполните Шаг 1 сначала."

    viz_log = "" # Инициализируем лог для обертки
    if not config_path_obj:
         viz_log = "Внимание: Файл конфигурации не предоставлен через UI для Шага 2А."
         config = load_config(None)
         if config is None: return None, [], [], None, viz_log + "\nОшибка: Не удалось загрузить конфигурацию."
         viz_log += "\nИспользуются настройки из config.json по умолчанию или жесткие дефолты."
    else:
        if not hasattr(config_path_obj, 'name'): return None, [], [], None, f"Ошибка: Ожидался объект файла конфигурации, получен {type(config_path_obj)}"
        config_path = config_path_obj.name
        config = load_config(config_path)
        if config is None: return None, [], [], None, f"Ошибка: Не удалось загрузить конфигурацию '{config_path}'."
        viz_log = f"Используется конфигурация: {config_path}"


    skeleton_stroke_settings = config.get('skeleton_stroke_settings', {}).copy()

    try:
        if target_canvas_width_cm is not None: skeleton_stroke_settings['target_canvas_width_cm'] = float(target_canvas_width_cm)
        if target_canvas_height_cm is not None: skeleton_stroke_settings['target_canvas_height_cm'] = float(target_canvas_height_cm)
        if output_dpi is not None: skeleton_stroke_settings['output_dpi'] = int(output_dpi)
        if wide_brush_width_mm is not None: skeleton_stroke_settings['wide_brush_width_mm'] = float(wide_brush_width_mm)
        if thin_brush_width_mm is not None: skeleton_stroke_settings['thin_brush_width_mm'] = float(thin_brush_width_mm)
        if thickness_threshold_factor is not None: skeleton_stroke_settings['thickness_threshold_factor'] = float(thickness_threshold_factor)
        if max_stroke_length_mm is not None: skeleton_stroke_settings['max_stroke_length_mm'] = float(max_stroke_length_mm)
        # New settings from UI
        if fill_small_holes_ui is not None: skeleton_stroke_settings['fill_small_holes'] = bool(fill_small_holes_ui)
        if small_hole_max_area_mm2_ui is not None: skeleton_stroke_settings['small_hole_max_area_mm2'] = float(small_hole_max_area_mm2_ui)

        if fill_tiny_details_ui is not None: skeleton_stroke_settings['fill_tiny_details'] = bool(fill_tiny_details_ui)
        if tiny_detail_max_area_px_ui is not None: skeleton_stroke_settings['tiny_detail_max_area_px'] = int(tiny_detail_max_area_px_ui)
        if tiny_detail_brush_type_ui is not None: skeleton_stroke_settings['tiny_detail_brush_type'] = str(tiny_detail_brush_type_ui)
        # Новые настройки для объединения
        # Сначала общая галка
        if enable_collinear_merge_ui is not None: skeleton_stroke_settings['enable_collinear_merge'] = bool(enable_collinear_merge_ui)
        if collinear_angle_tolerance_deg_ui is not None: skeleton_stroke_settings['collinear_angle_tolerance_deg'] = float(collinear_angle_tolerance_deg_ui)
        if collinear_max_distance_mm_ui is not None: skeleton_stroke_settings['collinear_max_distance_mm'] = float(collinear_max_distance_mm_ui)
        if collinear_max_gap_mm_ui is not None: skeleton_stroke_settings['collinear_max_gap_mm'] = float(collinear_max_gap_mm_ui)
        if collinear_preferred_orientation_ui is not None: skeleton_stroke_settings['collinear_preferred_orientation'] = str(collinear_preferred_orientation_ui)
        if collinear_orientation_angle_tolerance_deg_ui_new is not None: skeleton_stroke_settings['collinear_orientation_angle_tolerance_deg'] = float(collinear_orientation_angle_tolerance_deg_ui_new)
        if collinear_max_merged_length_mm_ui is not None: skeleton_stroke_settings['collinear_max_merged_length_mm'] = float(collinear_max_merged_length_mm_ui)
        # Остальные параметры объединения (collinear_*) будут браться из config.json или дефолтов, если не добавлены в UI
        # Для простоты, сейчас они не управляются из UI, кроме enable.
        # Если нужно полное управление, добавьте слайдеры/поля и здесь их присвоение.



        if stroke_overlap is not None: skeleton_stroke_settings['stroke_overlap'] = float(stroke_overlap)
        if stroke_alpha_percent is not None: skeleton_stroke_settings['stroke_alpha_percent'] = float(stroke_alpha_percent)
        if paint_order is not None: skeleton_stroke_settings['paint_order'] = str(paint_order)
        if stroke_angle_mode is not None: skeleton_stroke_settings['stroke_angle_mode'] = str(stroke_angle_mode)
        if angle_jitter is not None: skeleton_stroke_settings['angle_jitter'] = float(angle_jitter)
        if wet_effect_blur_sigma is not None: skeleton_stroke_settings['wet_effect_blur_sigma'] = float(wet_effect_blur_sigma)

        skeleton_stroke_settings.setdefault('canvas_color', (255, 255, 255))
        skeleton_stroke_settings.setdefault('output_dir', config.get('output_dir', 'out'))
        skeleton_stroke_settings.setdefault('min_stroke_width_px', 2)
        skeleton_stroke_settings.setdefault('min_stroke_length_px', 3)
        # Ensure new settings have a fallback if not from UI (load_config should handle most of this)
        global _skeleton_stroke_defaults # Assuming _skeleton_stroke_defaults is accessible
        skeleton_stroke_settings.setdefault('small_hole_max_area_px', _skeleton_stroke_defaults.get('small_hole_max_area_px', 20))
        skeleton_stroke_settings.setdefault('fill_tiny_details', _skeleton_stroke_defaults.get('fill_tiny_details', True))
        skeleton_stroke_settings.setdefault('tiny_detail_max_area_px', _skeleton_stroke_defaults.get('tiny_detail_max_area_px', 25))
        skeleton_stroke_settings.setdefault('tiny_detail_brush_type', _skeleton_stroke_defaults.get('tiny_detail_brush_type', 'thin'))
        # Дефолты для объединения
        skeleton_stroke_settings.setdefault('enable_collinear_merge', _skeleton_stroke_defaults.get('enable_collinear_merge', True))
        skeleton_stroke_settings.setdefault('collinear_angle_tolerance_deg', _skeleton_stroke_defaults.get('collinear_angle_tolerance_deg', 5.0))
        skeleton_stroke_settings.setdefault('collinear_max_distance_mm', _skeleton_stroke_defaults.get('collinear_max_distance_mm', 1.0))
        skeleton_stroke_settings.setdefault('collinear_max_gap_mm', _skeleton_stroke_defaults.get('collinear_max_gap_mm', 2.0))
        skeleton_stroke_settings.setdefault('collinear_preferred_orientation', _skeleton_stroke_defaults.get('collinear_preferred_orientation', "Any"))
        skeleton_stroke_settings.setdefault('collinear_orientation_angle_tolerance_deg', _skeleton_stroke_defaults.get('collinear_orientation_angle_tolerance_deg', 15.0))
        skeleton_stroke_settings.setdefault('collinear_max_merged_length_mm', _skeleton_stroke_defaults.get('collinear_max_merged_length_mm', 100.0))

    except (ValueError, TypeError) as e:
         return None, [], [], None, viz_log + f"\nОшибка: Неверный тип данных в настройках мазков из UI: {e}\n{traceback.format_exc()}"

    palette_rgb = config.get('palette_rgb')
    if not palette_rgb: return None, [], [], None, viz_log + "\nОшибка: Палитра не найдена в конфигурации."

    viz_image_path, wide_layer_paths, thin_layer_paths, stroke_data_path, function_log = generate_skeleton_stroke_visualization(
        palettized_image_path, palette_rgb, skeleton_stroke_settings
    )
    full_log = viz_log + "\n" + (function_log if function_log else "")
    return viz_image_path, wide_layer_paths, thin_layer_paths, stroke_data_path, full_log

# Функция run_curve_stroke_wrapper будет удалена
def run_curve_stroke_wrapper(
    palettized_image_path,
    config_path_obj,
    target_canvas_width_cm,
    target_canvas_height_cm,
    output_dpi,
    wide_brush_width_mm,        # Для кривых
    thin_brush_width_mm,        # Для кривых
    thickness_threshold_factor, # Для кривых
    min_curve_length_mm,        # Для кривых
    simplification_tolerance_px,
    stroke_alpha_percent,
    paint_order,
    wet_effect_blur_sigma
):
    # Эта функция больше не будет использоваться
    return None, None, "Функциональность кривых мазков удалена."

    viz_log = "" # Инициализируем лог для обертки
    if not config_path_obj:
         viz_log = "Внимание: Файл конфигурации не предоставлен через UI для Шага 2Б."
         config = load_config(None)
         if config is None: return None, None, None, viz_log + "\nОшибка: Не удалось загрузить конфигурацию."
         viz_log += "\nИспользуются настройки из config.json по умолчанию или жесткие дефолты."
    else:
        if not hasattr(config_path_obj, 'name'):
            return None, None, None, f"Ошибка: Ожидался объект файла конфигурации, получен {type(config_path_obj)}"
        config_path = config_path_obj.name
        config = load_config(config_path)
        if config is None:
            return None, None, None, f"Ошибка: Не удалось загрузить конфигурацию '{config_path}'."
        viz_log = f"Используется конфигурация: {config_path}"


    curve_stroke_settings_ui = config.get('curve_stroke_settings', {}).copy()
    try:
        # Присваиваем значения из аргументов функции в словарь настроек
        # для передачи в generate_curve_strokes_from_skeleton
        if target_canvas_width_cm is not None: curve_stroke_settings_ui['target_canvas_width_cm'] = float(target_canvas_width_cm)
        if target_canvas_height_cm is not None: curve_stroke_settings_ui['target_canvas_height_cm'] = float(target_canvas_height_cm)
        if output_dpi is not None: curve_stroke_settings_ui['output_dpi'] = int(output_dpi)
        # Новые параметры для кистей в кривых мазках
        if wide_brush_width_mm is not None: curve_stroke_settings_ui['wide_brush_width_mm'] = float(wide_brush_width_mm)
        if thin_brush_width_mm is not None: curve_stroke_settings_ui['thin_brush_width_mm'] = float(thin_brush_width_mm)
        if thickness_threshold_factor is not None: curve_stroke_settings_ui['thickness_threshold_factor'] = float(thickness_threshold_factor)
        # Параметр длины кривой
        if min_curve_length_mm is not None: curve_stroke_settings_ui['min_curve_length_mm'] = float(min_curve_length_mm)
        # Остальные параметры
        if simplification_tolerance_px is not None: curve_stroke_settings_ui['simplification_tolerance_px'] = float(simplification_tolerance_px)
        if stroke_alpha_percent is not None: curve_stroke_settings_ui['stroke_alpha_percent'] = float(stroke_alpha_percent)
        if paint_order is not None: curve_stroke_settings_ui['paint_order'] = str(paint_order)
        if wet_effect_blur_sigma is not None: curve_stroke_settings_ui['wet_effect_blur_sigma'] = float(wet_effect_blur_sigma)

        # Убедимся, что canvas_color и output_dir есть (load_config должен их обеспечить)
        curve_stroke_settings_ui.setdefault('canvas_color', (255, 255, 255))
        curve_stroke_settings_ui.setdefault('output_dir', config.get('output_dir', 'out_curves')) # или просто 'out'

    except (ValueError, TypeError) as e:
        return None, None, None, viz_log + f"\nОшибка: Неверный тип данных в настройках кривых мазков из UI: {e}\n{traceback.format_exc()}"

    palette_rgb = config.get('palette_rgb')
    if not palette_rgb:
        return None, None, None, viz_log + "\nОшибка: Палитра не найдена в конфигурации."

    viz_image_path, stroke_data_path, function_log = generate_curve_strokes_from_skeleton(
        palettized_image_path, palette_rgb, curve_stroke_settings_ui
    )
    full_log = viz_log + "\n" + (function_log if function_log else "")
    return viz_image_path, stroke_data_path, full_log


# --- Интерфейс Gradio ---
print("Запуск интерфейса Gradio...")
with gr.Blocks() as iface:
    gr.Markdown("# Image Palettizer & Strokes Generator")
    gr.Markdown("Шаг 1: Паллетизация -> Шаг 2: Генерация Мазков (Анализ толщины)")

    # Общие компоненты
    shared_palettized_image_path = gr.Textbox(visible=False, label="Path to Palettized Image")

    # Загружаем дефолтный путь конфига и проверяем его существование при запуске
    default_config_path_value = "config.json"
    # Проверяем, что load_config может его обработать
    temp_config_check = load_config(default_config_path_value)
    if temp_config_check is None or not os.path.exists(default_config_path_value):
        print(f"ПРЕДУПРЕЖДЕНИЕ: Файл '{default_config_path_value}' не найден или некорректен при запуске. Пожалуйста, загрузите файл config.json вручную.")
        default_config_path_value = None # Устанавливаем None, чтобы UI поле было пустым
    else:
        print(f"Файл '{default_config_path_value}' доступен при запуске.")

    shared_config_file = gr.File(label="Config JSON File (Общий)", value=default_config_path_value, file_types=['.json'])

    _config_defaults = load_config() # Пытаемся загрузить конфиг

    # Инициализируем словари настроек по умолчанию ПЕРЕД их использованием
    _palettizer_defaults = {}
    _skeleton_stroke_defaults = {}

    if _config_defaults: # Если конфиг успешно загружен, извлекаем из него значения
        _palettizer_defaults = _config_defaults.get('palettizer_settings', {})
        _skeleton_stroke_defaults = _config_defaults.get('skeleton_stroke_settings', {})

    with gr.Tab("Шаг 1: Паллетизация"):
        with gr.Row():
            with gr.Column(scale=2):
                palettizer_image_url = gr.Textbox(label="Image URL", placeholder="Вставьте URL изображения...")
                # shared_config_file находится выше и является общим

                palettizer_run_button = gr.Button("1. Generate Palettized Image", variant="primary")
            with gr.Column(scale=1):
                gr.Markdown("### Настройки паллетизации")
                palettizer_max_dimension = gr.Slider(0, 4000, step=100, value=_palettizer_defaults.get('max_dimension', 800), label="Макс. размер (px)", info="0 = Без изменения")
                palettizer_blur_radius = gr.Slider(0.0, 10.0, step=0.1, value=_palettizer_defaults.get('blur_radius', 0.0), label="Предв. размытие (sigma)", info="Гауссово размытие перед паллетизацией.")

                # --- ЭЛЕМЕНТЫ УПРАВЛЕНИЯ ДЛЯ БИЛАТЕРАЛЬНОГО ФИЛЬТРА ---
                with gr.Accordion("Биллатеральный фильтр (для сглаживания областей)", open=False):
                     bf_defaults_ui = _palettizer_defaults.get('bilateral_filter_settings', {})
                     # !!! ИЗМЕНЕНИЕ ИМЕН ЗДЕСЬ !!!
                     palettizer_bilateral_d = gr.Slider(0, 15, step=1, value=bf_defaults_ui.get('d', 0), label="Diameter (d)", info="Размер окрестности. 0 = Выкл. Увеличение замедляет.")
                     palettizer_bilateral_sigma_color = gr.Slider(0, 200, step=1, value=bf_defaults_ui.get('sigma_color', 75), label="Sigma Color", info="Чем больше, тем дальше по цвету пиксели включаются.")
                     palettizer_bilateral_sigma_space = gr.Slider(0, 200, step=1, value=bf_defaults_ui.get('sigma_space', 75), label="Sigma Space", info="Чем больше, тем дальше по пространству пиксели включаются.")
                     # Подсказка о доступности
                     if not opencv_available:
                         gr.Markdown("Биллатеральный фильтр недоступен, т.к. не установлен OpenCV (cv2). Установите: `pip install opencv-python`")


                # Метрика CIELAB доступна только если установлен scikit-image
                metric_choices = ["RGB"]
                if skimage_available: metric_choices.append("CIELAB")
                default_metric = _palettizer_defaults.get('distance_metric', "CIELAB")
                # Fallback на RGB если дефолт из конфига недоступен или skimage нет
                if default_metric not in metric_choices or (default_metric == 'CIELAB' and not skimage_available):
                    default_metric = "RGB"
                palettizer_distance_metric = gr.Dropdown(metric_choices, value=default_metric, label="Метрика расстояния цветов")

                # Предпочитать светлые только для CIELAB
                palettizer_prefer_lighter_tol = gr.Slider(minimum=0.0, maximum=1.0, step=0.05,
                                                          value=_palettizer_defaults.get('prefer_lighter_tolerance', 0.0),
                                                          label="Предпочитать светлые (допуск DeltaE)",
                                                          info="Только для метрики CIELAB. 0 = выкл.")
                # Скрываем или отключаем слайдер, если CIELAB недоступен
                if not skimage_available:
                     palettizer_prefer_lighter_tol.visible = False
                     # Можно добавить gr.Markdown("CIELAB недоступен, опция 'предпочитать светлые' отключена.")


                # --- ЭЛЕМЕНТ УПРАВЛЕНИЯ ДЛЯ СЕГМЕНТАЦИИ ---
                segmentation_choices = ["None"]
                if skimage_available: segmentation_choices.append("SLIC")
                default_segmentation_method = _palettizer_defaults.get('segmentation_method', 'None')
                # Fallback на None если дефолт из конфига недоступен или skimage нет
                if default_segmentation_method not in segmentation_choices or (default_segmentation_method == 'SLIC' and not skimage_available):
                     default_segmentation_method = 'None'
                palettizer_segmentation_method = gr.Dropdown(segmentation_choices, value=default_segmentation_method, label="Метод сегментации", info="Разбивает на однородные области перед паллетизацией.")

                # Настройки SLIC
                slic_defaults_ui = _palettizer_defaults # Настройки в том же словаре
                slic_n_segments = gr.Number(label="SLIC: Прибл. кол-во сегментов", value=slic_defaults_ui.get('slic_n_segments', 500), minimum=10, precision=0)
                slic_compactness = gr.Slider(0.1, 30.0, step=0.1, value=slic_defaults_ui.get('slic_compactness', 10.0), label="SLIC: Компактность", info="Баланс цвет/пространство. Больше -> более квадратные сегменты.")
                slic_sigma = gr.Slider(0.0, 5.0, step=0.1, value=slic_defaults_ui.get('slic_sigma', 0.0), label="SLIC: Предв. размытие (sigma)", info="Размытие перед сегментацией SLIC.")
                # Подсказка о доступности
                if not skimage_available:
                     gr.Markdown("SLIC сегментация недоступна, т.к. не установлен scikit-image (skimage). Установите: `pip install scikit-image`")


                # Элемент диттеринга
                dithering_choices = ["None", "Floyd-Steinberg"] # Пока только один метод + None
                default_dithering_method = _palettizer_defaults.get('dithering_method', 'None')
                # Fallback на None если дефолт из конфига недоступен
                if default_dithering_method not in dithering_choices: default_dithering_method = 'None'
                palettizer_dithering_method = gr.Dropdown(dithering_choices, value=default_dithering_method, label="Метод диттеринга", info="Игнорируется, если выбран метод сегментации.")
                 # Подсказка о доступности для диттеринга, требующего skimage
                if not skimage_available:
                     gr.Markdown("Диттеринг недоступен, т.к. не установлен scikit-image (skimage). Установите: `pip install scikit-image`")


                # Медианный фильтр
                palettizer_median_filter = gr.Slider(minimum=0, maximum=9, step=2, value=_palettizer_defaults.get('median_filter_size', 0), label="Сглаж. контуров (Median Filter Size)", info="ВНИМАНИЕ: Может исказить цвета! 0 = Выкл.")


        # Вывод Шага 1
        with gr.Row():
            palettizer_output_image = gr.Image(label="Palettized Image Result (PNG)", type="filepath")
            palettizer_processing_info = gr.Textbox(label="Palettizer Log", lines=10, interactive=False)

        # --- ПРИВЯЗКА ОБНОВЛЕНИЯ GR.STATE ДЛЯ ПАРАМЕТРОВ БИЛАТЕРАЛЬНОГО ФИЛЬТРА ---
        # Определяем функцию, которая будет получать значения со слайдеров и возвращать список
        # Эту функцию можно определить прямо здесь или выше
        # def update_bilateral_params(d_val, sc_val, ss_val):
        #      return [d_val, sc_val, ss_val]

        # # Привязываем эту функцию к изменению каждого слайдера, указывая State как выход
        # # В качестве inputs указываем ВСЕ слайдеры, значения которых нужны для формирования списка State
        # bilateral_d.change(
        #      fn=update_bilateral_params,
        #      inputs=[bilateral_d, bilateral_sigma_color, bilateral_sigma_space],
        #      outputs=bilateral_state # Обновляем наш State компонент
        # )
        # bilateral_sigma_color.change(
        #      fn=update_bilateral_params,
        #      inputs=[bilateral_d, bilateral_sigma_color, bilateral_sigma_space],
        #      outputs=bilateral_state # Обновляем наш State компонент
        # )
        # bilateral_sigma_space.change(
        #      fn=update_bilateral_params,
        #      inputs=[bilateral_d, bilateral_sigma_color, bilateral_sigma_space],
        #      outputs=bilateral_state # Обновляем наш State компонент
        # )


    # Шаг 2 - Генерация мазков (анализ толщины)
    with gr.Tab("Шаг 2: Визуализация Мазков (Динамич. длина)"):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Настройки мазков (анализ толщины)")
                # Читаем дефолты для UI из _skeleton_stroke_defaults
                skeleton_stroke_target_width_cm = gr.Number(label="Целевая Ширина (см)", value=_skeleton_stroke_defaults.get('target_canvas_width_cm', 15.0), minimum=0.1, info="0.0 = авто по высоте и DPI")
                skeleton_stroke_target_height_cm = gr.Number(label="Целевая Высота (см)", value=_skeleton_stroke_defaults.get('target_canvas_height_cm', 20.0), minimum=0.1, info="0.0 = авто по ширине и DPI")
                skeleton_stroke_output_dpi = gr.Number(label="Выходное DPI", value=_skeleton_stroke_defaults.get('output_dpi', 150), minimum=10)
                skeleton_stroke_wide_brush_mm = gr.Number(label="Шир. Широкой кисти (мм)", value=_skeleton_stroke_defaults.get('wide_brush_width_mm', 10.0), minimum=0.1)
                skeleton_stroke_thin_brush_mm = gr.Number(label="Шир. Тонкой кисти (мм)", value=_skeleton_stroke_defaults.get('thin_brush_width_mm', 3.0), minimum=0.1)
                skeleton_thickness_threshold_factor = gr.Slider(0.5, 3.0, step=0.05, value=_skeleton_stroke_defaults.get('thickness_threshold_factor', 1.0), label="Фактор порога толщины", info="Толщина >= Шир.Шир.Кисти * Фактор")
                skeleton_max_stroke_length_mm = gr.Number(label="Макс. длина мазка (мм)", value=_skeleton_stroke_defaults.get('max_stroke_length_mm', 50.0), minimum=1.0)
                skeleton_stroke_overlap = gr.Slider(0.0, 0.99, step=0.01, value=_skeleton_stroke_defaults.get('stroke_overlap', 0.5), label="Перекрытие (общее)", info="От 0 (нет) до 0.99 (почти полное)")
                with gr.Accordion("Оптимизация: Заполнение мелких дыр", open=False):
                    fill_small_holes_ui = gr.Checkbox(label="Включить заполнение мелких дыр", value=_skeleton_stroke_defaults.get('fill_small_holes', True))
                    small_hole_max_area_mm2_ui = gr.Number(label="Макс. площадь дыры для заполнения (мм²)", value=_skeleton_stroke_defaults.get('small_hole_max_area_mm2', 1.0), minimum=0.0, info="0.0 = выкл. Заполняет дыры *другого* цвета внутри области текущего цвета.")

                with gr.Accordion("Оптимизация: Заполнение очень мелких деталей", open=False):
                    fill_tiny_details_ui = gr.Checkbox(label="Включить заполнение очень мелких деталей", value=_skeleton_stroke_defaults.get('fill_tiny_details', True))
                    tiny_detail_max_area_px_ui = gr.Number(label="Макс. площадь мелкой детали (px)", value=_skeleton_stroke_defaults.get('tiny_detail_max_area_px', 25), minimum=0, precision=0)
                    tiny_detail_brush_type_ui = gr.Dropdown(choices=['thin', 'wide'], value=_skeleton_stroke_defaults.get('tiny_detail_brush_type', 'thin'), label="Кисть для мелких деталей")
                
                with gr.Accordion("Оптимизация: Объединение коллинеарных мазков", open=False):
                    enable_collinear_merge_ui = gr.Checkbox(label="Включить объединение коллинеарных мазков", value=_skeleton_stroke_defaults.get('enable_collinear_merge', True))
                    collinear_angle_tolerance_deg_ui = gr.Slider(minimum=0.0, maximum=45.0, step=0.5, value=_skeleton_stroke_defaults.get('collinear_angle_tolerance_deg', 5.0), label="Допуск угла (град.)", info="Макс. разница углов для объединения.")
                    collinear_max_distance_mm_ui = gr.Slider(minimum=0.0, maximum=10.0, step=0.1, value=_skeleton_stroke_defaults.get('collinear_max_distance_mm', 1.0), label="Макс. перпенд. расст. (мм)", info="Макс. боковое смещение между линиями мазков.")
                    collinear_max_gap_mm_ui = gr.Slider(minimum=0.0, maximum=20.0, step=0.1, value=_skeleton_stroke_defaults.get('collinear_max_gap_mm', 2.0), label="Макс. зазор (мм)", info="Макс. продольный разрыв между концами мазков.")
                    collinear_preferred_orientation_ui = gr.Dropdown(choices=['Any', 'Horizontal', 'Vertical', 'Diag45', 'DiagNeg45'], value=_skeleton_stroke_defaults.get('collinear_preferred_orientation', "Any"), label="Предпочтительная ориентация", info="Объединять только мазки, близкие к этой ориентации. 'Any' - без предпочтений.")
                    collinear_orientation_angle_tolerance_deg_ui_new = gr.Slider(minimum=0.0, maximum=45.0, step=0.5, value=_skeleton_stroke_defaults.get('collinear_orientation_angle_tolerance_deg', 15.0), label="Допуск угла ориентации (град.)", info="Макс. отклонение от предпочтительной ориентации.")
                    collinear_max_merged_length_mm_ui = gr.Number(label="Макс. длина объед. мазка (мм)", value=_skeleton_stroke_defaults.get('collinear_max_merged_length_mm', 100.0), minimum=1.0, info="Ограничение на итоговую длину после слияния.")

                skeleton_stroke_alpha_percent = gr.Slider(0.0, 100.0, step=1.0, value=_skeleton_stroke_defaults.get('stroke_alpha_percent', 70.0), label="Прозрачность (общая, %)")
                skeleton_stroke_wet_blur = gr.Slider(0.0, 5.0, step=0.1, value=_skeleton_stroke_defaults.get('wet_effect_blur_sigma', 0.0), label="Эффект 'По сырому' (Blur Sigma)", info="0.0 = выкл. Сигма для Гауссова размытия слоя.")
                skeleton_stroke_paint_order = gr.Dropdown(['DarkToLight', 'LightToDark', 'AreaLargeToSmall', 'AreaSmallToLarge', 'Random'], value=_skeleton_stroke_defaults.get('paint_order', 'DarkToLight'), label="Порядок закраски")
                skeleton_stroke_angle_mode = gr.Dropdown(['DominantDirection', 'Horizontal', 'Vertical', 'RandomJitter'], value=_skeleton_stroke_defaults.get('stroke_angle_mode', 'DominantDirection'), label="Угол мазков")
                skeleton_stroke_angle_jitter = gr.Slider(0.0, 45.0, step=0.5, value=_skeleton_stroke_defaults.get('angle_jitter', 10.0), label="Случ. отклонение угла (град)")

                # Кнопка запуска Шага 2. Делаем ее неактивной, если модуль не импортировался
                skeleton_stroke_run_button = gr.Button("2. Generate Dynamic Length Strokes", variant="primary", interactive=skeleton_stroke_available) # Переименовали кнопку
                if not skeleton_stroke_available:
                     gr.Markdown("Модуль skeleton_stroke_visualizer недоступен.")


            with gr.Column(scale=2):
                 # Вывод Шага 2
                 skeleton_stroke_output_composite_image = gr.Image(label="Результат: Композитное изображение мазков", type="filepath")
                 skeleton_stroke_output_wide_layers_gallery = gr.Gallery(label="Слои Широкой кисти", type="filepath", columns=8, height=200, rows=1, object_fit="contain")
                 skeleton_stroke_output_thin_layers_gallery = gr.Gallery(label="Слои Тонкой кисти", type="filepath", columns=8, height=200, rows=1, object_fit="contain")
                 skeleton_stroke_output_data_file = gr.File(label="Данные о мазках (JSON)")
                 skeleton_stroke_processing_info = gr.Textbox(label="Лог генерации мазков", lines=10, interactive=False)

    # ---
    # --- Связывание компонентов ---
    # Клик для Шага 1 (Паллетизация)
    palettizer_run_button.click(
        fn=palettize_image,
        inputs=[
            palettizer_image_url,
            shared_config_file,
            palettizer_max_dimension,               # <--- РАСКОММЕНТИРУЙТЕ И УБЕДИТЕСЬ, ЧТО ЭТОТ КОМПОНЕНТ ОПРЕДЕЛЕН ВЫШЕ
            palettizer_blur_radius,
            palettizer_bilateral_d,                 # <--- ИСПРАВЛЕНО ИМЯ
            palettizer_bilateral_sigma_color,       # <--- ИСПРАВЛЕНО ИМЯ
            palettizer_bilateral_sigma_space,       # <--- ИСПРАВЛЕНО ИМЯ (и удален дубликат)
            palettizer_distance_metric,
            palettizer_median_filter,
            palettizer_prefer_lighter_tol
        ],
        outputs=[ # И здесь 3, как и возвращает функция
            palettizer_output_image,
            palettizer_processing_info,
            shared_palettized_image_path
        ]
    )

    # Клик для Шага 2 (Генерация Мазков) - без изменений
    # Привязываем, только если модуль импортировался
    if skeleton_stroke_available:
        skeleton_stroke_run_button.click(
            fn=run_skeleton_stroke_wrapper,
            inputs=[
               shared_palettized_image_path,                 # 1
                shared_config_file,                           # 2
                skeleton_stroke_target_width_cm,              # 3
                skeleton_stroke_target_height_cm,             # 4
                skeleton_stroke_output_dpi,                   # 5
                skeleton_stroke_wide_brush_mm,                # 6
                skeleton_stroke_thin_brush_mm,                # 7
                skeleton_thickness_threshold_factor,          # 8
                skeleton_max_stroke_length_mm,                # 9
                fill_small_holes_ui,                          # 10
                small_hole_max_area_mm2_ui,                   # 11
                fill_tiny_details_ui,                         # 12
                tiny_detail_max_area_px_ui,                   # 13
                enable_collinear_merge_ui,                    # 14
                collinear_angle_tolerance_deg_ui,             # 15
                collinear_max_distance_mm_ui,                 # 16
                collinear_max_gap_mm_ui,                      # 17
                collinear_preferred_orientation_ui,           # 18 (Новый UI для выбора ориентации)
                collinear_orientation_angle_tolerance_deg_ui_new, # 19 (Новый UI для допуска угла ориентации)
                collinear_max_merged_length_mm_ui,            # 20
                tiny_detail_brush_type_ui,                    # 21 <--- ВОТ ЗДЕСЬ, СКОРЕЕ ВСЕГО, БЫЛА ОШИБКА В ПОРЯДКЕ
                skeleton_stroke_overlap,                      # 22
                skeleton_stroke_alpha_percent,                # 23
                skeleton_stroke_paint_order,                  # 24
                skeleton_stroke_angle_mode,                   # 25
                skeleton_stroke_angle_jitter,                 # 26
                skeleton_stroke_wet_blur                      # 27
            ],
            outputs=[
                skeleton_stroke_output_composite_image,
                skeleton_stroke_output_wide_layers_gallery,
                skeleton_stroke_output_thin_layers_gallery,
                skeleton_stroke_output_data_file,
                skeleton_stroke_processing_info
            ]
        )
    else:
        # Если модуль недоступен, добавляем сообщение в лог при попытке использовать кнопку
        def module_not_available_message_skel():
            return None, [], [], None, "Ошибка: Модуль skeleton_stroke_visualizer не загружен. Установите все зависимости и перезапустите."
        skeleton_stroke_run_button.click(
             fn=module_not_available_message_skel,
             inputs=[], # Нет входных параметров, т.к. они не будут использоваться
             outputs=[
                skeleton_stroke_output_composite_image,
                skeleton_stroke_output_wide_layers_gallery,
                skeleton_stroke_output_thin_layers_gallery,
                skeleton_stroke_output_data_file,
                skeleton_stroke_processing_info
            ]
        )

# Запуск интерфейса Gradio
if __name__ == "__main__":
    # Проверка зависимостей при запуске скрипта
    if not skimage_available:
        print("\n***\nПРЕДУПРЕЖДЕНИЕ: scikit-image (skimage) не найдена.\nМетрика CIELAB, LAB диттеринг и СЕГМЕНТАЦИЯ недоступны.\nУстановите: pip install scikit-image\n***")
    if not opencv_available:
        print("\n***\nПРЕДУПРЕЖДЕНИЕ: Модуль OpenCV (cv2) не найден.\nБиллатеральный фильтр недоступен.\nУстановите: pip install opencv-python\n***")
    if not skeleton_stroke_available:
         print("\n***\nПРЕДУПРЕЖДЕНИЕ: Модуль skeleton_stroke_visualizer не найден.\nУбедитесь, что файл skeleton_stroke_visualizer.py существует в той же директории.\n***")

    print("\nЗапуск UI. Доступно по локальному URL.")
    iface.launch()