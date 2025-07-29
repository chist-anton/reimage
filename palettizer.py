import json
import os
import requests
from PIL import Image, ImageOps, ImageFilter, ImageDraw, ImageFont
import numpy as np
from skimage.color import rgb2lab, deltaE_cie76
from io import BytesIO
import gradio as gr
import datetime
import math
import traceback
import cv2

# --- Вспомогательные функции ---

def load_config(config_path="config.json"):
    """Загружает конфигурацию."""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
        if 'palette_rgb' not in config: raise ValueError("Ключ 'palette_rgb' отсутствует.")
        config['palette_rgb'] = {name: tuple(rgb) for name, rgb in config['palette_rgb'].items()}
        config.setdefault('output_dir', 'out')
        default_planner = {
            "canvas_width_cm": 15, "canvas_height_cm": 20, "brush_width_mm": 5,
            "plan_background_color": [255, 255, 255], "contour_color": [0, 0, 0],
            "text_color": [50, 50, 50], "ignore_area_threshold_px": 4, "line_thinness_factor": 1.5
        }
        planner_settings = config.get('planner_settings', {})
        for key, value in default_planner.items():
            planner_settings.setdefault(key, value)
        config['planner_settings'] = planner_settings
        for key in ["plan_background_color", "contour_color", "text_color"]:
             if key in config['planner_settings']:
                 config['planner_settings'][key] = tuple(config['planner_settings'][key])
        return config
    except FileNotFoundError: print(f"Ошибка: Файл конфигурации '{config_path}' не найден."); return None
    except json.JSONDecodeError: print(f"Ошибка: Неверный формат JSON '{config_path}'."); return None
    except ValueError as e: print(f"Ошибка конфигурации: {e}"); return None
    except Exception as e: print(f"Ошибка загрузки конфигурации: {e}"); return None

def preprocess_palette(palette_rgb):
    """Преобразует палитру RGB в LAB."""
    palette_processed = []
    for name, rgb in palette_rgb.items():
        rgb_normalized = np.array(rgb) / 255.0
        lab = rgb2lab(rgb_normalized.reshape(1, 1, 3))[0][0]
        palette_processed.append({"name": name, "rgb": rgb, "lab": lab})
    return palette_processed

def find_closest_color(pixel_value, palette_processed, metric='CIELAB'):
    """Находит ближайший цвет."""
    min_distance = float('inf'); closest_color = None
    fallback_color = {"name": "Fallback Black", "rgb": (0, 0, 0), "lab": rgb2lab(np.array([[[0,0,0]]]))[0][0]}
    if not palette_processed: return fallback_color
    for color_info in palette_processed:
        distance = float('inf')
        try:
            if metric == 'CIELAB': distance = deltaE_cie76(pixel_value, color_info["lab"])
            elif metric == 'RGB':
                palette_rgb = np.array(color_info["rgb"]); pixel_rgb = np.array(pixel_value)
                distance = np.sqrt(np.sum((pixel_rgb - palette_rgb) ** 2))
            else: distance = deltaE_cie76(pixel_value, color_info["lab"])
        except Exception as e: print(f"Warning: Ошибка вычисления расстояния для {color_info['name']}: {e}"); distance = float('inf')
        if distance < min_distance: min_distance = distance; closest_color = color_info
    return closest_color if closest_color is not None else palette_processed[0]

def resize_image_new(img, max_dimension):
    """Изменяет размер."""
    if max_dimension <= 0: return img
    width, height = img.size
    if max(width, height) <= max_dimension: return img
    print(f"Изменение размера с {width}x{height} до макс. стороны {max_dimension}px")
    resized_img = ImageOps.contain(img, (max_dimension, max_dimension), Image.Resampling.LANCZOS)
    print(f"Новый размер: {resized_img.size[0]}x{resized_img.size[1]}")
    return resized_img

def apply_blur(img, blur_radius):
    """Применяет размытие."""
    if blur_radius <= 0: return img
    print(f"Применение Гауссова размытия с радиусом: {blur_radius}")
    return img.filter(ImageFilter.GaussianBlur(radius=blur_radius))

# --- Основная функция паллетизации ---
def palettize_image(image_url, config_path_obj, max_dimension, blur_radius, distance_metric, median_filter_size):
    """Скачивает, обрабатывает и паллетизирует изображение."""
    processing_log = []; output_image_path = None
    if not config_path_obj: processing_log.append("Ошибка: Файл конфигурации не предоставлен."); return None, "\n".join(processing_log), None
    config_path = config_path_obj.name; processing_log.append(f"Используется конфигурация: {config_path}")
    config = load_config(config_path)
    if config is None: processing_log.append("Ошибка: Не удалось загрузить конфигурацию."); return None, "\n".join(processing_log), None
    processing_log.append(f"Параметры: Макс. размер = {max_dimension if max_dimension > 0 else 'Без изменений'}, Радиус размытия = {blur_radius}, Метрика = {distance_metric}, Медианный фильтр = {median_filter_size if median_filter_size >= 3 else 'Выкл'}")
    processing_log.append(f"Загрузка изображения по URL: {image_url}")
    try:
        response = requests.get(image_url, timeout=20); response.raise_for_status()
        img_data = BytesIO(response.content); img = Image.open(img_data)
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
        img = resize_image_new(img, max_dimension)
        if img.size != original_size: processing_log.append(f"Размер изменен с {original_size[0]}x{original_size[1]} до {img.size[0]}x{img.size[1]}")
        img = apply_blur(img, blur_radius)
        if blur_radius > 0: processing_log.append(f"Применено Гауссово размытие с радиусом {blur_radius}")
        img_array = np.array(img); height, width, _ = img_array.shape
        processing_log.append(f"Размер изображения для паллетизации: {width}x{height}")
        output_array = np.zeros_like(img_array, dtype=np.uint8); used_colors = set()
        pixel_data_source = None
        if distance_metric == 'CIELAB':
            processing_log.append("Преобразование изображения в CIELAB...")
            img_array_normalized = img_array / 255.0; pixel_data_source = rgb2lab(img_array_normalized)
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
            processing_log.append(f"Применение медианного фильтра с размером ядра: {size}x{size}")
            print(f"Применение медианного фильтра с размером ядра: {size}x{size}")
            try: output_image = output_image.filter(ImageFilter.MedianFilter(size=size))
            except Exception as e: processing_log.append(f"Предупреждение: Не удалось применить медианный фильтр: {e}")
    except Exception as e:
        processing_log.append(f"Ошибка во время обработки изображения: {e}"); processing_log.append(traceback.format_exc())
        return None, "\n".join(processing_log), None
    try:
        output_dir = config.get('output_dir', 'out'); os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        try:
            base_name = os.path.basename(requests.utils.urlparse(image_url).path); file_name_part, _ = os.path.splitext(base_name)
            if not file_name_part or file_name_part == '/': file_name_part = "image"
            file_name_part = "".join(c if c.isalnum() or c in ('_', '-') else '_' for c in file_name_part)[:50]
        except Exception: file_name_part = "image"
        params_str = f"_sz{max_dimension}_blur{blur_radius}_m{distance_metric}_med{median_filter_size}"
        output_filename = f"{file_name_part}_palettized{params_str}_{timestamp}.jpg"
        output_path = os.path.join(output_dir, output_filename)
        processing_log.append(f"Сохранение паллетизированного результата в: {output_path}")
        if output_image is not None and isinstance(output_image, Image.Image):
             output_image.save(output_path, 'JPEG', quality=95); output_image_path = output_path
        else: processing_log.append("Ошибка: Не удалось создать финальное изображение для сохранения.")
        if 'used_colors' in locals():
            used_colors_list = sorted(list(used_colors))
            processing_log.append(f"Использованные цвета ({len(used_colors_list)}): {', '.join(used_colors_list)}")
        return output_image_path, "\n".join(processing_log), output_image_path
    except Exception as e:
        processing_log.append(f"Ошибка при сохранении файла: {e}"); processing_log.append(traceback.format_exc())
        return None, "\n".join(processing_log), None

# --- Функция для создания плана раскрашивания (ВОЗВРАЩАЕТ 3 ЗНАЧЕНИЯ) ---
def create_paint_plan(palettized_image_path, config_path_obj,
                     canvas_width_cm_in, brush_width_mm_in):
    """
    Создает визуальный план раскрашивания.
    Возвращает:
    1. Путь к PNG плану (или None).
    2. Текстовое резюме (или None).
    3. Лог планировщика (строка).
    """
    plan_log = []; plan_image_path = None; plan_summary = None # Инициализируем None

    # --- Обработка ошибок на входе ---
    if not palettized_image_path: plan_log.append("Ошибка: Нет входного изображения."); return None, None, "\n".join(plan_log) # <-- 3 значения
    if not config_path_obj: plan_log.append("Ошибка: Файл конфигурации не предоставлен."); return None, None, "\n".join(plan_log) # <-- 3 значения
    config_path = config_path_obj.name; plan_log.append(f"Загрузка конфигурации для плана: {config_path}")
    config = load_config(config_path)
    if config is None: plan_log.append("Ошибка: Не удалось загрузить конфигурацию."); return None, None, "\n".join(plan_log) # <-- 3 значения
    planner_cfg = config.get('planner_settings', {})

    # --- Обработка входных параметров ---
    try:
        canvas_width_cm_val = float(canvas_width_cm_in) if canvas_width_cm_in is not None else planner_cfg.get("canvas_width_cm", 15)
        brush_width_mm_val = float(brush_width_mm_in) if brush_width_mm_in is not None else planner_cfg.get("brush_width_mm", 5)
        canvas_width_cm = canvas_width_cm_val if canvas_width_cm_val > 0 else 15.0
        brush_width_mm = brush_width_mm_val if brush_width_mm_val > 0 else 5.0
    except (ValueError, TypeError) as e:
         plan_log.append(f"Ошибка в параметрах холста/кисти: {e}. Используются значения по умолчанию.")
         canvas_width_cm = planner_cfg.get("canvas_width_cm", 15); brush_width_mm = planner_cfg.get("brush_width_mm", 5)

    plan_bg_color = tuple(planner_cfg.get("plan_background_color", (255, 255, 255)))
    contour_color = tuple(planner_cfg.get("contour_color", (0, 0, 0)))
    text_color = tuple(planner_cfg.get("text_color", (50, 50, 50)))
    ignore_area_px = int(planner_cfg.get("ignore_area_threshold_px", 4))
    line_factor = float(planner_cfg.get("line_thinness_factor", 1.5))
    plan_log.append(f"Параметры плана: Ширина холста={canvas_width_cm}см, Ширина кисти={brush_width_mm}мм")

    # --- Основная логика создания плана ---
    try:
        plan_log.append(f"Загрузка паллетизированного изображения: {palettized_image_path}")
        img_pil = Image.open(palettized_image_path).convert('RGB')
        img_width_px, img_height_px = img_pil.size
        if canvas_width_cm <= 0: raise ValueError("Ширина холста должна быть > 0")
        pixels_per_cm = img_width_px / canvas_width_cm
        canvas_height_cm = img_height_px / pixels_per_cm # Вычисляем высоту
        brush_width_px = (brush_width_mm / 10.0) * pixels_per_cm
        plan_log.append(f"Расчетные параметры: Пикс/см={pixels_per_cm:.2f}, Реальная высота={canvas_height_cm:.2f}см, Ширина кисти={brush_width_px:.2f}px")
        dot_area_threshold_px = max(ignore_area_px, (brush_width_px * brush_width_px) / 3)
        line_thinness_threshold_px = max(1, brush_width_px * line_factor)
        plan_log.append(f"Пороги: Точка < {dot_area_threshold_px:.2f}px^2, Толщина линии < {line_thinness_threshold_px:.2f}px")
        img_rgb_np = np.array(img_pil)
        plan_image_pil = Image.new('RGB', (img_width_px, img_height_px), plan_bg_color)
        plan_image_cv = cv2.cvtColor(np.array(plan_image_pil), cv2.COLOR_RGB2BGR)
        unique_colors_rgb = [tuple(c) for c in np.unique(img_rgb_np.reshape(-1, 3), axis=0)]
        plan_log.append(f"Найдено {len(unique_colors_rgb)} уникальных цветов.")
        color_stats = {}; palette_rgb_map = {v: k for k, v in config['palette_rgb'].items()}
        font = cv2.FONT_HERSHEY_SIMPLEX; font_scale = max(0.4, min(0.8, img_width_px / 1500)); font_thickness = 1
        for rgb_color in unique_colors_rgb:
            if rgb_color == plan_bg_color: continue
            color_name = palette_rgb_map.get(rgb_color, f"RGB({rgb_color[0]},{rgb_color[1]},{rgb_color[2]})")
            plan_log.append(f"\nОбработка цвета: {color_name} {rgb_color}")
            color_stats[color_name] = {'fill': 0, 'line': 0, 'dot': 0, 'ignored': 0}
            mask = cv2.inRange(img_rgb_np, np.array(rgb_color), np.array(rgb_color))
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            plan_log.append(f"  Найдено контуров: {len(contours)}")
            for i, contour in enumerate(contours):
                area_px = cv2.contourArea(contour)
                if area_px < ignore_area_px: color_stats[color_name]['ignored'] += 1; continue
                cv2.drawContours(plan_image_cv, [contour], -1, tuple(reversed(contour_color)), 1)
                strategy = 'Fill'; x, y, w, h = cv2.boundingRect(contour)
                if area_px < dot_area_threshold_px: strategy = 'Dot'; color_stats[color_name]['dot'] += 1
                elif min(w, h) < line_thinness_threshold_px: strategy = 'Line'; color_stats[color_name]['line'] += 1
                else: color_stats[color_name]['fill'] += 1
                try:
                    M = cv2.moments(contour); cX, cY = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])) if M["m00"] != 0 else (x + w // 2, y + h // 2)
                    indicator_text = strategy[0]; (text_w, text_h), _ = cv2.getTextSize(indicator_text, font, font_scale, font_thickness)
                    text_x = max(0, min(img_width_px - text_w, cX - text_w // 2)); text_y = max(text_h, min(img_height_px - text_h//2, cY + text_h // 2))
                    cv2.putText(plan_image_cv, indicator_text, (text_x, text_y), font, font_scale, tuple(reversed(text_color)), font_thickness, lineType=cv2.LINE_AA)
                except Exception as e: plan_log.append(f"  Предупреждение: Не удалось обработать контур {i} цвета {color_name}: {e}")
        summary_lines = [f"План раскрашивания для: {os.path.basename(palettized_image_path)}", f"Размер холста (расчетный): {canvas_width_cm:.1f} см x {canvas_height_cm:.1f} см", f"Ширина кисти: {brush_width_mm} мм", "="*20 ]
        for name, stats in color_stats.items():
            if stats['fill'] + stats['line'] + stats['dot'] > 0:
                summary_lines.append(f"Цвет: {name}")
                if stats['fill'] > 0: summary_lines.append(f"  - Заливка (F): {stats['fill']}")
                if stats['line'] > 0: summary_lines.append(f"  - Линия   (L): {stats['line']}")
                if stats['dot'] > 0:  summary_lines.append(f"  - Точка   (D): {stats['dot']}")
            if stats['ignored'] > 0: summary_lines.append(f"  (Проигнорировано мелких областей: {stats['ignored']})")
        plan_summary = "\n".join(summary_lines); plan_log.append("\n--- Резюме ---"); plan_log.extend(summary_lines)
        output_dir = config.get('output_dir', 'out'); os.makedirs(output_dir, exist_ok=True)
        base_name_plan = os.path.splitext(os.path.basename(palettized_image_path))[0]
        plan_image_filename = f"{base_name_plan}_paint_plan.png"; plan_text_filename = f"{base_name_plan}_paint_plan.txt"
        plan_image_save_path = os.path.join(output_dir, plan_image_filename); plan_text_save_path = os.path.join(output_dir, plan_text_filename)
        final_plan_image_rgb = cv2.cvtColor(plan_image_cv, cv2.COLOR_BGR2RGB)
        Image.fromarray(final_plan_image_rgb).save(plan_image_save_path)
        with open(plan_text_save_path, 'w', encoding='utf-8') as f: f.write(plan_summary)
        plan_log.append(f"\nВизуальный план сохранен: {plan_image_save_path}"); plan_log.append(f"Текстовый план сохранен: {plan_text_save_path}")
        plan_image_path = plan_image_save_path

        # !!! ИСПРАВЛЕННЫЙ ВОЗВРАТ: 3 ЗНАЧЕНИЯ !!!
        return plan_image_path, plan_summary, "\n".join(plan_log)

    # --- Обработка ошибок в create_paint_plan ---
    except FileNotFoundError: plan_log.append(f"Ошибка: Не найден файл '{palettized_image_path}'."); return None, None, "\n".join(plan_log) # <-- 3 значения
    except ImportError: plan_log.append("Ошибка: OpenCV не найден."); return None, None, "\n".join(plan_log) # <-- 3 значения
    except Exception as e: plan_log.append(f"Ошибка при создании плана: {e}"); plan_log.append(traceback.format_exc()); return None, None, "\n".join(plan_log) # <-- 3 значения

# --- Интерфейс Gradio ---
print("Запуск интерфейса Gradio...")
with gr.Blocks() as iface:
    gr.Markdown("# Image Palettizer & Paint Planner")
    gr.Markdown("Шаг 1: Преобразуйте изображение в палитру. Шаг 2: Создайте план раскрашивания.")
    with gr.Tab("Шаг 1: Паллетизация"):
        with gr.Row():
            with gr.Column(scale=2):
                palettizer_image_url = gr.Textbox(label="Image URL", placeholder="Вставьте URL...")
                palettizer_config_file = gr.File(label="Config JSON File", value="config.json", file_types=['.json'])
                palettizer_run_button = gr.Button("1. Generate Palettized Image", variant="primary")
            with gr.Column(scale=1):
                gr.Markdown("### Настройки паллетизации")
                palettizer_max_dimension = gr.Slider(0, 4000, step=100, value=800, label="Макс. размер")
                palettizer_blur_radius = gr.Slider(0.0, 10.0, step=0.1, value=0.0, label="Предв. размытие")
                palettizer_distance_metric = gr.Dropdown(["CIELAB", "RGB"], value="CIELAB", label="Метрика")
                palettizer_median_filter = gr.Slider(0, 9, step=2, value=0, label="Медианный фильтр")
        with gr.Row():
            palettizer_output_image = gr.Image(label="Palettized Image Result", type="filepath")
            palettizer_processing_info = gr.Textbox(label="Palettizer Log & Used Colors", lines=10, interactive=False)
    with gr.Tab("Шаг 2: План раскрашивания"):
        gr.Markdown("Используйте изображение с Шага 1.")
        with gr.Row():
            with gr.Column(scale=1):
                planner_input_image_path = gr.Textbox(label="Palettized Image Path", interactive=False)
                gr.Markdown("### Настройки плана")
                planner_canvas_width = gr.Number(label="Ширина холста (см)", value=15)
                planner_canvas_height = gr.Number(label="Высота холста (см) - расчет", interactive=False) # Поле только для информации
                planner_brush_width = gr.Number(label="Ширина кисти (мм)", value=5)
                planner_run_button = gr.Button("2. Generate Paint Plan", variant="primary")
            with gr.Column(scale=2):
                 planner_output_image = gr.Image(label="Paint Plan Image", type="filepath")
                 planner_output_summary = gr.Textbox(label="Paint Plan Summary", lines=15, interactive=False)
                 planner_processing_info = gr.Textbox(label="Planner Log", lines=5, interactive=False)

    # --- Связывание компонентов ---
    palettizer_run_button.click(
        fn=palettize_image,
        inputs=[
            palettizer_image_url, palettizer_config_file, palettizer_max_dimension,
            palettizer_blur_radius, palettizer_distance_metric, palettizer_median_filter
        ],
        outputs=[ # Ожидает 3 значения
            palettizer_output_image,
            palettizer_processing_info,
            planner_input_image_path
        ]
    )
    # !!! ИСПРАВЛЕННЫЙ КЛИК ДЛЯ ПЛАНИРОВЩИКА !!!
    planner_run_button.click(
        fn=create_paint_plan,
        inputs=[ # 4 входа
            planner_input_image_path,
            palettizer_config_file,
            planner_canvas_width,
            planner_brush_width
        ],
        outputs=[ # Ожидает 3 выхода
            planner_output_image,
            planner_output_summary,
            planner_processing_info
            # planner_canvas_height # Убрали обновление этого поля
        ]
    )

if __name__ == "__main__":
    iface.launch()