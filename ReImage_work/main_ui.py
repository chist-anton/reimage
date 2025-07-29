# main_ui.py
import json
import os
import requests
from PIL import Image, ImageOps, ImageFilter
import numpy as np
try:
    from skimage.color import rgb2lab, deltaE_cie76
    skimage_available = True
except ImportError: print("ПРЕДУПРЕЖДЕНИЕ: scikit-image не найдена..."); skimage_available = False; 
def rgb2lab(img):
    """Заглушка для rgb2lab, если skimage недоступна."""
    raise ImportError("scikit-image не установлена для использования CIELAB")
def deltaE_cie76(lab1, lab2):
    """Заглушка для deltaE_cie76, если skimage недоступна."""
    raise ImportError("scikit-image не установлена для использования CIELAB")
from io import BytesIO
import gradio as gr
import datetime
import math
import traceback

try: from skeleton_stroke_visualizer import generate_skeleton_stroke_visualization; skeleton_stroke_available = True
except ImportError: print("ОШИБКА: Импорт skeleton_stroke_visualizer не удался."); generate_skeleton_stroke_visualization = None; skeleton_stroke_available = False

# --- Вспомогательные функции ---
def load_config(config_path="config.json"):
    """Загружает конфигурацию."""
    try:
        with open(config_path, 'r', encoding='utf-8') as f: config = json.load(f)
        if 'palette_rgb' not in config: raise ValueError("Ключ 'palette_rgb' отсутствует.")
        config['palette_rgb'] = {name: tuple(rgb) for name, rgb in config['palette_rgb'].items()}
        config.setdefault('output_dir', 'out')
        default_skeleton_strokes = {"target_canvas_width_cm": 15.0, "target_canvas_height_cm": 20.0, "output_dpi": 150, "wide_brush_width_mm": 10.0, "thin_brush_width_mm": 3.0, "thickness_threshold_factor": 1.0, "max_stroke_length_mm": 50.0, "stroke_overlap": 0.5, "stroke_alpha_percent": 70.0, "paint_order": 'DarkToLight', "stroke_angle_mode": 'DominantDirection', "angle_jitter": 10.0, "wet_effect_blur_sigma": 0.0, "canvas_color": [255, 255, 255]} # Удалили brush_length_factor, max_stroke_merge_count, добавили max_stroke_length_mm     
        skeleton_stroke_settings = config.get('skeleton_stroke_settings', {})
        for key, value in default_skeleton_strokes.items(): skeleton_stroke_settings.setdefault(key, value)
        config['skeleton_stroke_settings'] = skeleton_stroke_settings
        # Конвертация цветов
        settings = config['skeleton_stroke_settings']
        for key in ["canvas_color"]: # Только один цвет здесь
             if key in settings and isinstance(settings[key], list):
                 try: settings[key] = tuple(settings[key])
                 except TypeError: print(f"Warning: Не удалось конвертировать {key} в кортеж")
        return config
    except FileNotFoundError: print(f"Ошибка: Файл конфигурации '{config_path}' не найден."); return None
    except json.JSONDecodeError: print(f"Ошибка: Неверный формат JSON '{config_path}'."); return None
    except ValueError as e: print(f"Ошибка конфигурации: {e}"); return None
    except Exception as e: print(f"Ошибка загрузки конфигурации: {e}"); traceback.print_exc(); return None

# ... (preprocess_palette, find_closest_color, resize_image_new, apply_blur, palettize_image - БЕЗ ИЗМЕНЕНИЙ) ...
def preprocess_palette(palette_rgb):
    """Преобразует палитру RGB в LAB (если scikit-image доступна)."""
    palette_processed = []
    for name, rgb in palette_rgb.items():
        lab_value = None # По умолчанию LAB нет
        if skimage_available: # Проверяем доступность библиотеки
            try:
                rgb_normalized = np.array(rgb) / 255.0
                # rgb2lab требует форму (..., 3)
                lab_value = rgb2lab(rgb_normalized.reshape(1, 1, 3))[0][0]
            except Exception as e:
                # Предупреждение, если расчет не удался, но не прерываем всё
                print(f"Warning: Не удалось рассчитать LAB для цвета палитры '{name}': {e}")
        # Добавляем цвет в список, сохраняя None для lab, если расчет не удался или skimage нет
        # Убедимся, что rgb сохраняется как кортеж int
        palette_processed.append({"name": name, "rgb": tuple(map(int, rgb)), "lab": lab_value})
    return palette_processed

def find_closest_color(pixel_value, palette_processed, metric='CIELAB'):
    if metric == 'CIELAB' and not skimage_available: metric = 'RGB'
    min_distance = float('inf'); closest_color = None
    fallback_color = {"name": "Fallback Black", "rgb": (0, 0, 0), "lab": None}
    if not palette_processed: return fallback_color
    for color_info in palette_processed:
        distance = float('inf')
        try:
            if metric == 'CIELAB':
                if color_info["lab"] is None: continue
                distance = deltaE_cie76(pixel_value, color_info["lab"])
            elif metric == 'RGB':
                palette_rgb = np.array(color_info["rgb"]); pixel_rgb = np.array(pixel_value)
                distance = np.sqrt(np.sum((pixel_rgb - palette_rgb) ** 2))
        except Exception as e: print(f"Warning: Ошибка вычисления расстояния для {color_info['name']}: {e}"); distance = float('inf')
        if distance < min_distance: min_distance = distance; closest_color = color_info
    return closest_color if closest_color is not None else palette_processed[0]

def resize_image_new(img, max_dimension):
    if max_dimension <= 0: return img
    width, height = img.size
    if max(width, height) <= max_dimension: return img
    print(f"Изменение размера с {width}x{height} до макс. стороны {max_dimension}px")
    resized_img = ImageOps.contain(img, (max_dimension, max_dimension), Image.Resampling.LANCZOS)
    print(f"Новый размер: {resized_img.size[0]}x{resized_img.size[1]}")
    return resized_img

def apply_blur(img, blur_radius):
    if blur_radius <= 0: return img
    print(f"Применение Гауссова размытия с радиусом: {blur_radius}")
    return img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

def palettize_image(image_url, config_path_obj, max_dimension, blur_radius, distance_metric, median_filter_size):
    processing_log = []; output_image_path = None
    if not config_path_obj: processing_log.append("Ошибка: Файл конфигурации не предоставлен."); return None, "\n".join(processing_log), None
    if not hasattr(config_path_obj, 'name'): processing_log.append(f"Ошибка: Ожидался объект файла конфигурации, получен {type(config_path_obj)}"); return None, "\n".join(processing_log), None
    config_path = config_path_obj.name; processing_log.append(f"Используется конфигурация: {config_path}")
    config = load_config(config_path)
    if config is None: processing_log.append("Ошибка: Не удалось загрузить конфигурацию."); return None, "\n".join(processing_log), None
    if distance_metric == 'CIELAB' and not skimage_available: processing_log.append("ПРЕДУПРЕЖДЕНИЕ: scikit-image не найдена. Используется метрика RGB вместо CIELAB."); distance_metric = 'RGB'
    processing_log.append(f"Параметры: Макс. размер = {max_dimension if max_dimension > 0 else 'Без изменений'}, Радиус размытия = {blur_radius}, Метрика = {distance_metric}, Медианный фильтр = {median_filter_size if median_filter_size >= 3 else 'Выкл'}")
    processing_log.append(f"Загрузка изображения по URL: {image_url}")
    try:
        if not image_url or not image_url.startswith(('http://', 'https://')): raise ValueError("Некорректный URL")
        response = requests.get(image_url, timeout=20); response.raise_for_status()
        img_data = BytesIO(response.content); img = Image.open(img_data)
    except ValueError as e: processing_log.append(f"Ошибка URL: {e}"); return None, "\n".join(processing_log), None
    except requests.exceptions.RequestException as e: processing_log.append(f"Ошибка сети или URL: {e}"); return None, "\n".join(processing_log), None
    except IOError: processing_log.append("Ошибка: Не удалось открыть изображение."); return None, "\n".join(processing_log), None
    except Exception as e: processing_log.append(f"Непредвиденная ошибка при загрузке: {e}"); return None, "\n".join(processing_log), None
    processing_log.append("Предварительная обработка палитры...")
    try:
        palette_processed = preprocess_palette(config['palette_rgb'])
        if not palette_processed: raise ValueError("Палитра пуста или некорректна.")
        processing_log.append(f"Палитра содержит {len(palette_processed)} цветов.")
    except Exception as e: processing_log.append(f"Ошибка обработки палитры: {e}"); return None, "\n".join(processing_log), None
    processing_log.append("Обработка изображения...")
    output_image = None
    try:
        img = img.convert('RGB'); original_size = img.size
        img = resize_image_new(img, max_dimension);
        if img.size != original_size: processing_log.append(f"Размер изменен с {original_size[0]}x{original_size[1]} до {img.size[0]}x{img.size[1]}")
        img = apply_blur(img, blur_radius)
        if blur_radius > 0: processing_log.append(f"Применено Гауссово размытие с радиусом {blur_radius}")
        img_array = np.array(img); height, width, _ = img_array.shape
        processing_log.append(f"Размер изображения для паллетизации: {width}x{height}")
        output_array = np.zeros_like(img_array, dtype=np.uint8); used_colors = set()
        pixel_data_source = None
        if distance_metric == 'CIELAB':
            processing_log.append("Преобразование изображения в CIELAB...")
            try: img_array_normalized = img_array / 255.0; pixel_data_source = rgb2lab(img_array_normalized)
            except Exception as e: processing_log.append(f"Ошибка конвертации в CIELAB ({e}). Возврат к RGB."); distance_metric = 'RGB'; pixel_data_source = img_array
        else: processing_log.append("Использование метрики RGB."); pixel_data_source = img_array
        processing_log.append("Поиск ближайших цветов палитры...")
        for y in range(height):
            for x in range(width):
                pixel_value = pixel_data_source[y, x]
                closest_color_info = find_closest_color(pixel_value, palette_processed, distance_metric)
                output_array[y, x] = closest_color_info["rgb"]; used_colors.add(closest_color_info["name"])
            if y % max(1, height // 20) == 0 or y == height - 1 : print(f"Обработано строк: {y+1}/{height}")
        output_image = Image.fromarray(output_array, 'RGB')
        if isinstance(median_filter_size, (int, float)) and median_filter_size >= 3:
            size = int(median_filter_size); size += (size % 2 == 0)
            processing_log.append(f"Применение медианного фильтра с размером ядра: {size}x{size}"); processing_log.append("ПРЕДУПРЕЖДЕНИЕ: Медианный фильтр может исказить цвета!")
            print(f"Применение медианного фильтра с размером ядра: {size}x{size}")
            try: output_image = output_image.filter(ImageFilter.MedianFilter(size=size))
            except Exception as e: processing_log.append(f"Предупреждение: Не удалось применить медианный фильтр: {e}")
    except Exception as e: processing_log.append(f"Ошибка во время обработки изображения: {e}"); processing_log.append(traceback.format_exc()); return None, "\n".join(processing_log), None
    try:
        output_dir = config.get('output_dir', 'out'); os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        try: base_name = os.path.basename(requests.utils.urlparse(image_url).path); file_name_part, _ = os.path.splitext(base_name); #...
        except Exception: file_name_part = "image"
        params_str = f"_sz{max_dimension}_blur{blur_radius}_m{distance_metric}_med{median_filter_size}"
        output_filename = f"{file_name_part}_palettized{params_str}_{timestamp}.png"
        output_path = os.path.join(output_dir, output_filename)
        processing_log.append(f"Сохранение паллетизированного результата в: {output_path}")
        if output_image is not None and isinstance(output_image, Image.Image): output_image.save(output_path, format='PNG'); output_image_path = output_path
        else: processing_log.append("Ошибка: Не удалось создать финальное изображение для сохранения.")
        if 'used_colors' in locals(): used_colors_list = sorted(list(used_colors)); processing_log.append(f"Использованные цвета ({len(used_colors_list)}): {', '.join(used_colors_list)}")
        return output_image_path, "\n".join(processing_log), output_image_path
    except Exception as e: processing_log.append(f"Ошибка при сохранении файла: {e}"); processing_log.append(traceback.format_exc()); return None, "\n".join(processing_log), None


# --- Функции-обертки ---
def run_skeleton_stroke_wrapper(palettized_image_path, config_path_obj,
                                target_canvas_width_cm, target_canvas_height_cm, output_dpi,
                                wide_brush_width_mm, thin_brush_width_mm,
                                thickness_threshold_factor,
                                max_stroke_length_mm, # <-- Новый параметр
                                stroke_overlap, stroke_alpha_percent,
                                paint_order, stroke_angle_mode, angle_jitter,
                                wet_effect_blur_sigma): # <-- Убраны factor, merge, fill
    """Загружает конфиг и вызывает generate_skeleton_stroke_visualization."""
    if generate_skeleton_stroke_visualization is None: return None, [], [], None, "Ошибка: Модуль skeleton_stroke_visualizer не импортирован."
    if not config_path_obj: return None, [], [], None, "Ошибка: Файл конфигурации не предоставлен."
    if not hasattr(config_path_obj, 'name'): return None, [], [], None, f"Ошибка: Ожидался объект файла конфигурации, получен {type(config_path_obj)}"
    config_path = config_path_obj.name; config = load_config(config_path)
    if config is None: return None, [], [], None, f"Ошибка: Не удалось загрузить конфигурацию '{config_path}'."

    skeleton_stroke_settings = config.get('skeleton_stroke_settings', {}).copy()
    try:
        # Собираем настройки из аргументов
        skeleton_stroke_settings['target_canvas_width_cm'] = float(target_canvas_width_cm) if target_canvas_width_cm is not None else skeleton_stroke_settings.get('target_canvas_width_cm')
        skeleton_stroke_settings['target_canvas_height_cm'] = float(target_canvas_height_cm) if target_canvas_height_cm is not None else skeleton_stroke_settings.get('target_canvas_height_cm')
        skeleton_stroke_settings['output_dpi'] = int(output_dpi) if output_dpi is not None else skeleton_stroke_settings.get('output_dpi')
        skeleton_stroke_settings['wide_brush_width_mm'] = float(wide_brush_width_mm) if wide_brush_width_mm is not None else skeleton_stroke_settings.get('wide_brush_width_mm')
        skeleton_stroke_settings['thin_brush_width_mm'] = float(thin_brush_width_mm) if thin_brush_width_mm is not None else skeleton_stroke_settings.get('thin_brush_width_mm')
        skeleton_stroke_settings['thickness_threshold_factor'] = float(thickness_threshold_factor) if thickness_threshold_factor is not None else skeleton_stroke_settings.get('thickness_threshold_factor')
        skeleton_stroke_settings['max_stroke_length_mm'] = float(max_stroke_length_mm) if max_stroke_length_mm is not None else skeleton_stroke_settings.get('max_stroke_length_mm') # <-- Новый
        skeleton_stroke_settings['stroke_overlap'] = float(stroke_overlap) if stroke_overlap is not None else skeleton_stroke_settings.get('stroke_overlap')
        skeleton_stroke_settings['stroke_alpha_percent'] = float(stroke_alpha_percent) if stroke_alpha_percent is not None else skeleton_stroke_settings.get('stroke_alpha_percent')
        skeleton_stroke_settings['paint_order'] = str(paint_order) if paint_order is not None else skeleton_stroke_settings.get('paint_order')
        skeleton_stroke_settings['stroke_angle_mode'] = str(stroke_angle_mode) if stroke_angle_mode is not None else skeleton_stroke_settings.get('stroke_angle_mode')
        skeleton_stroke_settings['angle_jitter'] = float(angle_jitter) if angle_jitter is not None else skeleton_stroke_settings.get('angle_jitter')
        skeleton_stroke_settings['wet_effect_blur_sigma'] = float(wet_effect_blur_sigma) if wet_effect_blur_sigma is not None else skeleton_stroke_settings.get('wet_effect_blur_sigma')


    except (ValueError, TypeError) as e: return None, [], [], None, f"Ошибка: Неверный тип данных в настройках мазков из UI: {e}"

    skeleton_stroke_settings['output_dir'] = config.get('output_dir', 'out')
    palette_rgb = config.get('palette_rgb')
    if not palette_rgb: return None, [], [], None, "Ошибка: Палитра не найдена в конфигурации."

    viz_image_path, wide_layer_paths, thin_layer_paths, stroke_data_path, viz_log = generate_skeleton_stroke_visualization(
        palettized_image_path, palette_rgb, skeleton_stroke_settings
    )
    return viz_image_path, wide_layer_paths, thin_layer_paths, stroke_data_path, viz_log


# --- Интерфейс Gradio ---
print("Запуск интерфейса Gradio...")
with gr.Blocks() as iface:
    gr.Markdown("# Image Palettizer & Strokes Generator") # Упростили заголовок
    gr.Markdown("Шаг 1: Паллетизация -> Шаг 2: Генерация Мазков (Анализ толщины)") # Упростили описание

    shared_palettized_image_path = gr.Textbox(visible=False, label="Path to Palettized Image")
    shared_config_file = gr.File(label="Config JSON File (Общий)", value="config.json", file_types=['.json'])

    _config_defaults = load_config()
    # Убрали _outline_defaults, _stroke_defaults
    _skeleton_stroke_defaults = _config_defaults.get('skeleton_stroke_settings', {}) if _config_defaults else {}

    with gr.Tab("Шаг 1: Паллетизация"):
        # ... (код вкладки 1 без изменений) ...
        with gr.Row():
             with gr.Column(scale=2): palettizer_image_url = gr.Textbox(label="Image URL", placeholder="Вставьте URL..."); shared_config_file; palettizer_run_button = gr.Button("1. Generate Palettized Image", variant="primary")
             with gr.Column(scale=1): gr.Markdown("### Настройки паллетизации"); palettizer_max_dimension = gr.Slider(0, 4000, step=100, value=800, label="Макс. размер"); palettizer_blur_radius = gr.Slider(0.0, 10.0, step=0.1, value=0.0, label="Предв. размытие"); metric_choices = ["RGB", "CIELAB"] if skimage_available else ["RGB"]; default_metric = "CIELAB" if skimage_available else "RGB"; palettizer_distance_metric = gr.Dropdown(metric_choices, value=default_metric, label="Метрика"); palettizer_median_filter = gr.Slider(minimum=0, maximum=9, step=2, value=0, label="Сглаж. контуров (Median)", info="ВНИМАНИЕ: Может исказить цвета!")
        with gr.Row(): palettizer_output_image = gr.Image(label="Palettized Image Result (PNG)", type="filepath"); palettizer_processing_info = gr.Textbox(label="Palettizer Log", lines=10, interactive=False)

    # !!! УДАЛЕНЫ ВКЛАДКИ ДЛЯ ШАГОВ 2 и 3 !!!

    # Шаг 2 (бывший Шаг 4) - "Умные" мазки
    with gr.Tab("Шаг 4: Визуализация Мазков (Динамич. длина)"):
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Настройки мазков (динамич. длина)")
                skeleton_stroke_target_width_cm = gr.Number(label="Целевая Ширина (см)", value=_skeleton_stroke_defaults.get('target_canvas_width_cm', 15.0), minimum=1)
                skeleton_stroke_target_height_cm = gr.Number(label="Целевая Высота (см)", value=_skeleton_stroke_defaults.get('target_canvas_height_cm', 20.0), minimum=1)
                skeleton_stroke_output_dpi = gr.Number(label="Выходное DPI", value=_skeleton_stroke_defaults.get('output_dpi', 150), minimum=72)
                skeleton_stroke_wide_brush_mm = gr.Number(label="Шир. Широкой кисти (мм)", value=_skeleton_stroke_defaults.get('wide_brush_width_mm', 10.0), minimum=0.1)
                skeleton_stroke_thin_brush_mm = gr.Number(label="Шир. Тонкой кисти (мм)", value=_skeleton_stroke_defaults.get('thin_brush_width_mm', 3.0), minimum=0.1)
                skeleton_thickness_threshold_factor = gr.Slider(0.5, 2.0, step=0.1, value=_skeleton_stroke_defaults.get('thickness_threshold_factor', 1.0), label="Фактор порога толщины")
                # !!! НОВЫЙ ПАРАМЕТР ДЛИНЫ !!!
                skeleton_max_stroke_length_mm = gr.Number(label="Макс. длина мазка (мм)", value=_skeleton_stroke_defaults.get('max_stroke_length_mm', 50.0), minimum=1.0)
                skeleton_stroke_overlap = gr.Slider(0.0, 0.95, step=0.05, value=_skeleton_stroke_defaults.get('stroke_overlap', 0.5), label="Перекрытие (общее)")
                skeleton_stroke_alpha_percent = gr.Slider(0.0, 100.0, step=5.0, value=_skeleton_stroke_defaults.get('stroke_alpha_percent', 70.0), label="Прозрачность (общая, %)")
                skeleton_stroke_wet_blur = gr.Slider(0.0, 3.0, step=0.1, value=_skeleton_stroke_defaults.get('wet_effect_blur_sigma', 0.0), label="Эффект 'По сырому' (Blur Sigma)")
                skeleton_stroke_paint_order = gr.Dropdown(['DarkToLight', 'LightToDark', 'AreaLargeToSmall', 'AreaSmallToLarge', 'Random'], value=_skeleton_stroke_defaults.get('paint_order', 'DarkToLight'), label="Порядок закраски")
                skeleton_stroke_angle_mode = gr.Dropdown(['DominantDirection', 'Horizontal', 'Vertical', 'RandomJitter'], value=_skeleton_stroke_defaults.get('stroke_angle_mode', 'DominantDirection'), label="Угол мазков")
                skeleton_stroke_angle_jitter = gr.Slider(0.0, 45.0, step=1.0, value=_skeleton_stroke_defaults.get('angle_jitter', 10.0), label="Случ. отклонение угла")
                # !!! УДАЛЕНЫ factor, merge, fill !!!
                skeleton_stroke_run_button = gr.Button("4. Generate Dynamic Length Strokes", variant="secondary", interactive=(generate_skeleton_stroke_visualization is not None))
            with gr.Column(scale=2):
                 skeleton_stroke_output_composite_image = gr.Image(label="Визуализация (Динамич. длина)", type="filepath")
                 skeleton_stroke_output_wide_layers_gallery = gr.Gallery(label="Слои Широкой кисти", type="filepath", columns=8, height=150)
                 skeleton_stroke_output_thin_layers_gallery = gr.Gallery(label="Слои Тонкой кисти", type="filepath", columns=8, height=150)
                 skeleton_stroke_output_data_file = gr.File(label="Данные о мазках (JSON)")
                 skeleton_stroke_processing_info = gr.Textbox(label="Лог визуализации (Динамич. длина)", lines=10, interactive=False)


    # --- Связывание компонентов ---
    # Клик для Шага 1
    palettizer_run_button.click( fn=palettize_image, inputs=[ palettizer_image_url, shared_config_file, palettizer_max_dimension, palettizer_blur_radius, palettizer_distance_metric, palettizer_median_filter ], outputs=[ palettizer_output_image, palettizer_processing_info, shared_palettized_image_path ] )

    # !!! УДАЛЕНЫ КЛИКИ ДЛЯ СТАРЫХ ШАГОВ 2 и 3 !!!

    # Клик для НОВОГО Шага 2 ("Умные" / Скелетные мазки)
    if generate_skeleton_stroke_visualization is not None:
        skeleton_stroke_run_button.click(
            fn=run_skeleton_stroke_wrapper, # <-- Вызываем ПРАВИЛЬНУЮ обертку
            inputs=[ # Список из 15 аргументов
                shared_palettized_image_path, shared_config_file,
                skeleton_stroke_target_width_cm, skeleton_stroke_target_height_cm, skeleton_stroke_output_dpi,
                skeleton_stroke_wide_brush_mm, skeleton_stroke_thin_brush_mm,
                skeleton_thickness_threshold_factor,
                skeleton_max_stroke_length_mm, # <-- Новый
                skeleton_stroke_overlap, skeleton_stroke_alpha_percent,
                skeleton_stroke_paint_order, skeleton_stroke_angle_mode, skeleton_stroke_angle_jitter,
                # fill_small_areas убран
                # max_stroke_merge_count убран
                skeleton_stroke_wet_blur
            ],
            outputs=[ # Ожидаем 5 выходов
                skeleton_stroke_output_composite_image,
                skeleton_stroke_output_wide_layers_gallery,
                skeleton_stroke_output_thin_layers_gallery,
                skeleton_stroke_output_data_file,
                skeleton_stroke_processing_info
            ]
        )

if __name__ == "__main__":
    imports_ok = True
    # Убрали лишние проверки
    if generate_skeleton_stroke_visualization is None: print("\n***\nПРЕДУПРЕЖДЕНИЕ: Модуль skeleton_stroke_visualizer не импортирован.\n***"); imports_ok = False
    iface.launch()