# skeleton_stroke_visualizer.py
import os
import numpy as np
import cv2
import random
import math
try:
    from skimage.color import rgb2lab
    # Убираем skeletonize, т.к. пока решили использовать Distance Transform напрямую
    # from skimage.morphology import skeletonize
    skimage_available = True
except ImportError:
    skimage_available = False
    def rgb2lab(img): raise ImportError("skimage not installed")
    # def skeletonize(img): raise ImportError("skimage not installed")

# !!! Добавляем импорт distance_transform_edt из SciPy !!!
try:
    from scipy.ndimage import distance_transform_edt
    scipy_available = True
except ImportError:
    print("ПРЕДУПРЕЖДЕНИЕ: Библиотека SciPy не найдена. Используется cv2.distanceTransform.")
    scipy_available = False

import traceback
import json
from collections import OrderedDict

# --- Вспомогательные функции ---
# (get_setting, calculate_lightness, get_dominant_angle, find_closest_palette_color_rgb, alpha_blend, sort_strokes_nearest_neighbor - БЕЗ ИЗМЕНЕНИЙ)
# ... (Копируем код этих функций из smart_stroke_visualizer.py) ...
def get_setting(settings_dict, key, default_value):
    value = settings_dict.get(key, default_value)
    try:
        if isinstance(default_value, int): return int(value)
        if isinstance(default_value, float): return float(value)
        if isinstance(default_value, (list, tuple)): return tuple(map(int, value))
        if isinstance(default_value, str): return str(value)
        if isinstance(default_value, bool): return bool(value)
    except (ValueError, TypeError):
        print(f"Warning: Неверное значение для '{key}': {value}. Используется: {default_value}")
        return default_value
    return value

def calculate_lightness(rgb_tuple):
    if not skimage_available: return 101
    try:
        rgb_normalized = np.array(rgb_tuple).reshape(1, 1, 3) / 255.0
        lab = rgb2lab(rgb_normalized); return lab[0, 0, 0]
    except Exception: return 101

def get_dominant_angle(contour):
    if len(contour) < 5:
        x, y, w, h = cv2.boundingRect(contour); return 0 if w >= h else 90
    try:
        ellipse = cv2.fitEllipse(contour); return ellipse[2]
    except Exception:
        x, y, w, h = cv2.boundingRect(contour); return 0 if w >= h else 90
def get_orientation_from_moments(contour):
    """Определяет угол ориентации контура через моменты инерции."""
    if len(contour) < 3: # Моменты требуют хотя бы 3 точки
         x, y, w, h = cv2.boundingRect(contour); return 0 if w >= h else 90

    try:
        M = cv2.moments(contour)
        if M['m00'] == 0: # Избегаем деления на ноль для точечных контуров
             x, y, w, h = cv2.boundingRect(contour); return 0 if w >= h else 90

        # Центральные моменты второго порядка
        mu20 = M['mu20'] / M['m00']
        mu02 = M['mu02'] / M['m00']
        mu11 = M['mu11'] / M['m00']

        # Рассчитываем угол главной оси инерции
        # atan2 возвращает угол в радианах от -pi до pi
        # Угол отсчитывается от оси X против часовой стрелки
        angle_rad = 0.5 * math.atan2(2 * mu11, mu20 - mu02)
        angle_deg = math.degrees(angle_rad)

        # Приведение к диапазону OpenCV [0, 360) (не всегда нужно, но для консистентности)
        # Или просто оставить как есть, если ellipse использует тот же диапазон?
        # fitEllipse возвращает [0, 180]. Моменты могут дать полный диапазон.
        # Оставим пока результат atan2 в градусах.
        # Если мазок рисуется правильно, корректировка не нужна.
        # Если мазки повернуты на 90/180 градусов, нужно будет скорректировать здесь.

        # print(f"Moment angle (deg): {angle_deg}") # Для отладки

        return angle_deg

    except Exception as e:
        print(f"Warning: Ошибка расчета моментов для контура: {e}")
        # Fallback на bounding box
        x, y, w, h = cv2.boundingRect(contour)
        return 0 if w >= h else 90
    
def find_closest_palette_color_rgb(target_bgr_tuple, palette_bgr_tuples):
    if not palette_bgr_tuples: return target_bgr_tuple
    target_bgr_np = np.array(target_bgr_tuple); min_dist = float('inf'); closest_color = None
    for palette_bgr in palette_bgr_tuples:
        palette_bgr_np = np.array(palette_bgr)
        dist = np.sqrt(np.sum((target_bgr_np - palette_bgr_np) ** 2))
        if dist < min_dist: min_dist = dist; closest_color = palette_bgr
    return closest_color if closest_color is not None else target_bgr_tuple

def alpha_blend(foreground_bgra, background_bgr):
    if foreground_bgra is None or background_bgr is None: return background_bgr
    if foreground_bgra.shape[:2] != background_bgr.shape[:2]:
        print(f"Warning: Размеры слоев не совпадают! FG: {foreground_bgra.shape}, BG: {background_bgr.shape}")
        try: foreground_bgra = cv2.resize(foreground_bgra, (background_bgr.shape[1], background_bgr.shape[0]))
        except Exception as e_resize: print(f"Ошибка изменения размера слоя: {e_resize}. Пропуск."); return background_bgr
    fore_bgr = foreground_bgra[:, :, :3]; fore_alpha = foreground_bgra[:, :, 3] / 255.0
    alpha_3channel = cv2.merge([fore_alpha, fore_alpha, fore_alpha])
    blended_bgr = (fore_bgr * alpha_3channel) + (background_bgr * (1.0 - alpha_3channel))
    return blended_bgr.astype(np.uint8)

def sort_strokes_nearest_neighbor(stroke_list):
    """Сортирует список мазков методом ближайшего соседа."""
    if not stroke_list or len(stroke_list) < 2:
        return stroke_list # Нечего сортировать

    sorted_strokes = []
    remaining_strokes = stroke_list[:]
    current_stroke = remaining_strokes.pop(0) # Начинаем с первого
    sorted_strokes.append(current_stroke)
    current_center = np.array(current_stroke['center_mm'])

    while remaining_strokes:
        min_dist_sq = float('inf')
        nearest_idx = -1
        for i, next_stroke in enumerate(remaining_strokes):
            next_center = np.array(next_stroke['center_mm'])
            dist_sq = np.sum((current_center - next_center) ** 2)
            if dist_sq < min_dist_sq:
                min_dist_sq = dist_sq
                nearest_idx = i
        if nearest_idx != -1:
            current_stroke = remaining_strokes.pop(nearest_idx)
            sorted_strokes.append(current_stroke)
            current_center = np.array(current_stroke['center_mm'])
        else:
            print("Warning: Не удалось найти ближайшего соседа при сортировке мазков.")
            # Добавляем оставшиеся без сортировки, чтобы не потерять
            sorted_strokes.extend(remaining_strokes)
            break

    return sorted_strokes

def draw_rounded_rectangle_stroke(canvas, center, width_px, length_px, angle_deg, color_bgra):
    """Рисует повернутый прямоугольник со скругленными краями (имитация мазка)."""
    if width_px <= 0 or length_px <= 0:
        return # Ничего не рисовать, если размеры некорректны

    # Радиус скругления равен половине ширины
    radius = width_px / 2.0
    rect_length = max(0, length_px - width_px) # Длина центральной прямоугольной части

    # Если длина меньше ширины, рисуем просто круг (или эллипс)
    if rect_length <= 1e-6: # Используем малое число для сравнения с плавающей точкой
        # Рисуем эллипс с одинаковыми полуосями (круг)
        axes = (int(round(length_px / 2.0)), int(round(width_px / 2.0)))
        if axes[0] > 0 and axes[1] > 0:
             cv2.ellipse(canvas, tuple(map(int, center)), axes, angle_deg, 0, 360, color_bgra, -1, cv2.LINE_AA)
        return

    # Центр - точка (x, y)
    center = tuple(map(int, center))
    # Угол в радианах
    angle_rad = math.radians(angle_deg)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)

    # --- Рассчитываем вершины прямоугольной части ---
    # Смещения от центра до центров полукругов
    dx_rect = cos_a * rect_length / 2.0
    dy_rect = sin_a * rect_length / 2.0
    # Смещения для ширины (перпендикулярно углу)
    dx_width = -sin_a * radius
    dy_width = cos_a * radius

    # Вершины прямоугольника
    pt1 = (int(center[0] + dx_rect + dx_width), int(center[1] + dy_rect + dy_width))
    pt2 = (int(center[0] + dx_rect - dx_width), int(center[1] + dy_rect - dy_width))
    pt3 = (int(center[0] - dx_rect - dx_width), int(center[1] - dy_rect - dy_width))
    pt4 = (int(center[0] - dx_rect + dx_width), int(center[1] - dy_rect + dy_width))

    # --- Рисуем компоненты ---
    # 1. Прямоугольник (используя contour)
    contour = np.array([pt1, pt2, pt3, pt4], dtype=np.int32)
    cv2.drawContours(canvas, [contour], 0, color_bgra, -1, cv2.LINE_AA)

    # 2. Два полукруга (рисуем как полные эллипсы/круги в центрах)
    center1 = (int(center[0] + dx_rect), int(center[1] + dy_rect))
    center2 = (int(center[0] - dx_rect), int(center[1] - dy_rect))
    axes = (int(round(radius)), int(round(radius))) # Оси для круга

    if axes[0] > 0 and axes[1] > 0: # Проверка на нулевой размер
        cv2.ellipse(canvas, center1, axes, angle_deg, 0, 360, color_bgra, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, center2, axes, angle_deg, 0, 360, color_bgra, -1, cv2.LINE_AA)

# --- Основная функция (Новая логика выбора кисти) ---
def generate_skeleton_stroke_visualization(palettized_image_path,
                                          config_palette_rgb,
                                          stroke_settings):
    log = []; viz_image_path = None; wide_layer_paths = []; thin_layer_paths = []; stroke_data_path = None
    # --- Проверка и получение настроек ---
    if not palettized_image_path or not os.path.exists(palettized_image_path): log.append(f"Ошибка: Изображение не найдено: {palettized_image_path}"); return None, [], [], None, "\n".join(log)
    if not config_palette_rgb: log.append("Ошибка: Палитра не передана."); return None, [], [], None, "\n".join(log)
    if not stroke_settings: log.append("Ошибка: Настройки мазков не переданы."); return None, [], [], None, "\n".join(log)
    log.append("Запуск визуализации мазками (анализ толщины)...")
    try:
        # --- Получаем все настройки ---
        target_canvas_width_cm = get_setting(stroke_settings, "target_canvas_width_cm", 15.0)
        target_canvas_height_cm = get_setting(stroke_settings, "target_canvas_height_cm", 20.0)
        output_dpi = get_setting(stroke_settings, "output_dpi", 150)
        wide_brush_width_mm = get_setting(stroke_settings, "wide_brush_width_mm", 10.0)
        thin_brush_width_mm = get_setting(stroke_settings, "thin_brush_width_mm", 3.0)
        stroke_overlap = get_setting(stroke_settings, "stroke_overlap", 0.5)
        stroke_alpha_percent = get_setting(stroke_settings, "stroke_alpha_percent", 70.0)
        paint_order = get_setting(stroke_settings, "paint_order", 'DarkToLight')
        max_stroke_length_mm = get_setting(stroke_settings, "max_stroke_length_mm", 50.0) 
        stroke_angle_mode = get_setting(stroke_settings, "stroke_angle_mode", 'DominantDirection')
        angle_jitter = get_setting(stroke_settings, "angle_jitter", 10.0)
        canvas_color = get_setting(stroke_settings, "canvas_color", (255, 255, 255))
        output_dir = get_setting(stroke_settings, "output_dir", "out")
        wet_effect_blur_sigma = get_setting(stroke_settings, "wet_effect_blur_sigma", 0.0) # Оставляем настройку размытия
        thickness_threshold_factor = get_setting(stroke_settings, "thickness_threshold_factor", 1.0) # !!! Новый фактор порога !!!

        log.append(f"Целевой размер: {target_canvas_width_cm}x{target_canvas_height_cm} см @ {output_dpi} DPI")
        log.append(f"Кисти: Широкая={wide_brush_width_mm}мм, Тонкая={thin_brush_width_mm}мм. Порог толщины: {thickness_threshold_factor} * шир. шир. кисти")
        # ... (остальной лог настроек) ...
        stroke_alpha = max(0.0, min(1.0, stroke_alpha_percent / 100.0)); alpha_value = int(stroke_alpha * 255)
        min_stroke_width_px = get_setting(stroke_settings, "min_stroke_width_px", 2)
        min_stroke_length_px = get_setting(stroke_settings, "min_stroke_length_px", 3)
        log.append(f"Фильтр мазков: Минимальная ширина={min_stroke_width_px}px, Минимальная длина={min_stroke_length_px}px")
    except Exception as e: log.append(f"Ошибка в настройках: {e}"); return None, [], [], None, "\n".join(log)

    try:
        # --- Загрузка, Очистка, Масштабирование ---
        log.append(f"Загрузка: {palettized_image_path}"); img_bgr_orig = cv2.imread(palettized_image_path, cv2.IMREAD_COLOR); # ...
        orig_h, orig_w, _ = img_bgr_orig.shape
        log.append("Проверка и очистка цветов до палитры...")
        # Получаем цвета палитры в BGR формате (кортежи int)
        palette_bgr_tuples = {tuple(reversed(tuple(map(int, rgb)))) for rgb in config_palette_rgb.values()}
        if not palette_bgr_tuples:
             # Палитра не может быть пустой на этом этапе, но добавим проверку
             raise ValueError("Палитра пуста в config_palette_rgb.")

        # Находим уникальные цвета в загруженном изображении
        unique_colors_bgr_in_image = [tuple(map(int, c)) for c in np.unique(img_bgr_orig.reshape(-1, 3), axis=0)]
        log.append(f"  Найдено уникальных цветов в файле: {len(unique_colors_bgr_in_image)}")

        # Создаем карту коррекции
        color_correction_map = {}
        rogue_colors_found = 0
        for bgr_color in unique_colors_bgr_in_image:
            if bgr_color not in palette_bgr_tuples:
                closest_palette_bgr = find_closest_palette_color_rgb(bgr_color, palette_bgr_tuples)
                # Проверяем, что найденный ближайший цвет действительно отличается
                # и что он ЕСТЬ в палитре (find_closest вернет исходный, если палитра пуста, но мы это проверили)
                if bgr_color != closest_palette_bgr:
                    color_correction_map[bgr_color] = closest_palette_bgr
                    rogue_colors_found += 1

        img_bgr_cleaned = img_bgr_orig # По умолчанию используем оригинал
        if rogue_colors_found > 0:
            log.append(f"  Найдено {rogue_colors_found} цветов не из палитры. Применение коррекции...")
            img_bgr_cleaned = img_bgr_orig.copy() # Создаем копию для изменений
            for rogue_bgr, correct_bgr in color_correction_map.items():
                log.append(f"    - Замена {rogue_bgr} -> {correct_bgr}")
                # Создаем маску для "неправильного" цвета в ОРИГИНАЛЕ
                mask_rogue = cv2.inRange(img_bgr_orig, np.array(rogue_bgr, dtype=np.uint8), np.array(rogue_bgr, dtype=np.uint8))
                # Заменяем пиксели в КОПИИ на правильный цвет
                img_bgr_cleaned[mask_rogue > 0] = correct_bgr
            log.append("  Очистка цветов завершена.")
        else:
            log.append("  Все цвета в файле уже соответствуют палитре. Очистка не требуется.")

        cm_to_inch = 1 / 2.54; target_w_px = int(target_canvas_width_cm * cm_to_inch * output_dpi); target_h_px = int(target_canvas_height_cm * cm_to_inch * output_dpi)
        scale = min(target_w_px / orig_w, target_h_px / orig_h); out_w = int(orig_w * scale); out_h = int(orig_h * scale)
        if out_w <= 0 or out_h <= 0: raise ValueError(f"Некорректный размер: {out_w}x{out_h}")
        log.append(f"Масштабирование до: {out_w}x{out_h} пикс.")
        img_bgr = cv2.resize(img_bgr_cleaned, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        height, width, _ = img_bgr.shape
        # --- Расчет масштаба и размеров кистей ---
        if target_canvas_width_cm > 0: pixels_per_mm = out_w / (target_canvas_width_cm * 10.0)
        elif target_canvas_height_cm > 0: pixels_per_mm = out_h / (target_canvas_height_cm * 10.0)
        else: pixels_per_mm = (output_dpi * cm_to_inch) / 10.0
        if pixels_per_mm <= 1e-6: raise ValueError(f"Некорректный pixels_per_mm ({pixels_per_mm}).")
        log.append(f"Масштаб координат: {pixels_per_mm:.3f} пикс/мм")
        wide_w_px = max(1, int(wide_brush_width_mm * pixels_per_mm))
        thin_w_px = max(1, int(thin_brush_width_mm * pixels_per_mm))
        max_stroke_length_px = max(1, int(max_stroke_length_mm * pixels_per_mm)) # Рассчитываем максимальную длину в пикселях
        log.append(f"Ширина кистей (пикс): Широкая={wide_w_px}, Тонкая={thin_w_px}. Макс. длина мазка: {max_stroke_length_px}px")
        log.append(f"Ширина кистей (пикс): Широкая={wide_w_px}, Тонкая={thin_w_px}. Макс. длина мазка: {max_stroke_length_px}px")
        canvas_width_mm = out_w / pixels_per_mm; canvas_height_mm = out_h / pixels_per_mm
        log.append(f"Факт. размер холста: {canvas_width_mm:.1f} x {canvas_height_mm:.1f} мм")

        # !!! Порог толщины для выбора широкой кисти !!!
        wide_brush_threshold_px = wide_w_px * thickness_threshold_factor
        log.append(f"Порог толщины для широкой кисти: {wide_brush_threshold_px:.1f} px")

        # --- Определение порядка цветов ---
        # ... (без изменений) ...
        log.append(f"Определение порядка цветов ({paint_order})...")
        unique_colors_bgr_int = [tuple(map(int, c)) for c in np.unique(img_bgr.reshape(-1, 3), axis=0)]; #...
        color_data = []; reverse_palette_map = {v: k for k, v in config_palette_rgb.items()}; #...
        canvas_color_bgr_int = tuple(map(int, canvas_color)); #...
        for bgr_int in unique_colors_bgr_int: #...
             if bgr_int == canvas_color_bgr_int: continue; #...
             rgb_int = tuple(reversed(bgr_int)); name = reverse_palette_map.get(rgb_int, f"RGB{rgb_int}"); #...
             lightness = calculate_lightness(rgb_int); mask = cv2.inRange(img_bgr, np.array(bgr_int, dtype=np.uint8), np.array(bgr_int, dtype=np.uint8)); #...
             area = cv2.countNonZero(mask); color_data.append({'bgr': bgr_int, 'rgb': rgb_int, 'name': name, 'lightness': lightness, 'total_area': area}); #...
        if paint_order == 'DarkToLight': color_data.sort(key=lambda x: x['lightness']); #... (rest of sort)
        elif paint_order == 'LightToDark': color_data.sort(key=lambda x: x['lightness'], reverse=True)
        elif paint_order == 'AreaLargeToSmall': color_data.sort(key=lambda x: x['total_area'], reverse=True)
        elif paint_order == 'AreaSmallToLarge': color_data.sort(key=lambda x: x['total_area'])
        elif paint_order == 'Random': random.shuffle(color_data)
        log.append(f"Порядок обработки: {[cd['name'] for cd in color_data]}")



                # --- ГЕНЕРАЦИЯ МАЗКОВ С ДВУМЯ ПРОХОДАМИ ДЛЯ КАЖДОГО ЦВЕТА ---
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(palettized_image_path))[0]
        final_strokes = {}
        log.append("\nПланирование мазков с разделением кистей...")

        for color_info in color_data:
            bgr = color_info['bgr']; color_name = color_info['name']
            log.append(f"  Обработка цвета '{color_name}'")
            if color_name not in final_strokes: final_strokes[color_name] = []
            mask = cv2.inRange(img_bgr, np.array(bgr, dtype=np.uint8), np.array(bgr, dtype=np.uint8))
            if cv2.countNonZero(mask) == 0: log.append("    Маска пуста, пропускаем."); continue

            dist_map = None
            if scipy_available:
                try:
                    result = distance_transform_edt(mask)
                    if isinstance(result, tuple) and len(result) > 0:
                        dist_map = result[0]
                    elif isinstance(result, np.ndarray):
                         dist_map = result
                    else:
                        log.append(f"    Неожиданный результат от distance_transform_edt: {type(result)}. Пробуем OpenCV.")
                        dist_map = None
                except Exception as e_scipy:
                    log.append(f"    Ошибка SciPy distance_transform_edt: {e_scipy}. Пробуем OpenCV.")
                    dist_map = None # Сбрасываем

            # Если SciPy недоступен или вызвал ошибку, пробуем OpenCV
            if dist_map is None:
                log.append("    Используем cv2.distanceTransform.")
                try:
                    dist_map = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                except Exception as e_cv2:
                    log.append(f"    Критическая ошибка distanceTransform (OpenCV): {e_cv2}. Пропуск цвета.")
                    continue # Важно: если и тут ошибка, пропускаем текущий цвет

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            processed_mask_for_color = np.zeros((height, width), dtype=np.uint8) # Маска для текущего цвета

            # --- ЭТАП 1: Планирование ШИРОКИХ мазков ---
            log.append(f"    Этап 1: Планирование широких мазков для '{color_name}'")
            for i, contour in enumerate(contours):
                x_c, y_c, w_c, h_c = cv2.boundingRect(contour)
                angle_contour = 0 # Угол для всего контура
                if stroke_angle_mode == 'DominantDirection': angle_contour = get_orientation_from_moments(contour)
                elif stroke_angle_mode == 'Horizontal': angle_contour = 0
                elif stroke_angle_mode == 'Vertical': angle_contour = 90
                
                # Шаг для поиска стартовых точек широкой кисти (может быть больше)
                step_wide_search = max(1, int(wide_w_px * (1.0 - stroke_overlap)))

                for y in range(y_c, y_c + h_c, step_wide_search):
                    for x in range(x_c, x_c + w_c, step_wide_search):
                        if processed_mask_for_color[y, x] == 0 and mask[y,x] > 0 :
                            local_thickness = 2 * dist_map[y, x]
                            if local_thickness >= wide_brush_threshold_px: # Только если точка подходит для широкой
                                current_angle = angle_contour
                                if stroke_angle_mode == 'RandomJitter': current_angle += random.uniform(-angle_jitter, angle_jitter)
                                rad_angle = math.radians(current_angle); dx = math.cos(rad_angle); dy = math.sin(rad_angle)
                                # "Выращивание" широкого мазка
                                final_length_px = 0; min_len_px = wide_w_px; grow_step = max(1.0, min_len_px / 4.0); current_half_len = min_len_px / 2.0
                                while current_half_len * 2 <= max_stroke_length_px:
                                    x1=x+dx*current_half_len; y1=y+dy*current_half_len; x2=x-dx*current_half_len; y2=y-dy*current_half_len
                                    px1,py1=int(round(x1)),int(round(y1)); px2,py2=int(round(x2)),int(round(y2))
                                    p1_ok=(0<=py1<height and 0<=px1<width and mask[py1,px1]>0)
                                    p2_ok=(0<=py2<height and 0<=px2<width and mask[py2,px2]>0)
                                    if p1_ok and p2_ok: final_length_px = int(round(current_half_len * 2)); current_half_len += grow_step
                                    else: break
                                if final_length_px < min_len_px: final_length_px = max(1, int(min_len_px/2))
                                if final_length_px >= min_stroke_length_px and wide_w_px >= min_stroke_width_px:
                                    cv2.ellipse(processed_mask_for_color,(x,y),(final_length_px//2,wide_w_px//2),current_angle,0,360,255,-1)
                                    final_strokes[color_name].append({'center_mm':(round(x/pixels_per_mm,2),round(y/pixels_per_mm,2)),'angle_deg':round(current_angle%360,1),'width_mm':round(wide_brush_width_mm,2),'length_mm':round(final_length_px/pixels_per_mm,2),'brush_type':'wide'})

            # --- ЭТАП 2: Планирование ТОНКИХ мазков (на незакрашенных участках) ---
            log.append(f"    Этап 2: Планирование тонких мазков для '{color_name}'")
            for i, contour in enumerate(contours): # Снова по всем контурам этого цвета
                x_c, y_c, w_c, h_c = cv2.boundingRect(contour)
                angle_contour = 0
                if stroke_angle_mode == 'DominantDirection': angle_contour = get_orientation_from_moments(contour)
                elif stroke_angle_mode == 'Horizontal': angle_contour = 0
                elif stroke_angle_mode == 'Vertical': angle_contour = 90
                
                step_thin_search = max(1, int(thin_w_px * (1.0 - stroke_overlap)))

                for y in range(y_c, y_c + h_c, step_thin_search):
                    for x in range(x_c, x_c + w_c, step_thin_search):
                        # !!! ТОЛЬКО ЕСЛИ ТОЧКА НЕ ОБРАБОТАНА И ПРИНАДЛЕЖИТ МАСКЕ !!!
                        if processed_mask_for_color[y, x] == 0 and mask[y,x] > 0:
                            # Здесь всегда будет тонкая кисть, т.к. широкие уже покрыли свои области
                            current_angle = angle_contour
                            if stroke_angle_mode == 'RandomJitter': current_angle += random.uniform(-angle_jitter, angle_jitter)
                            rad_angle = math.radians(current_angle); dx = math.cos(rad_angle); dy = math.sin(rad_angle)
                            # "Выращивание" тонкого мазка
                            final_length_px = 0; min_len_px = thin_w_px; grow_step = max(1.0, min_len_px / 4.0); current_half_len = min_len_px / 2.0
                            while current_half_len * 2 <= max_stroke_length_px:
                                x1=x+dx*current_half_len; y1=y+dy*current_half_len; x2=x-dx*current_half_len; y2=y-dy*current_half_len
                                px1,py1=int(round(x1)),int(round(y1)); px2,py2=int(round(x2)),int(round(y2))
                                p1_ok=(0<=py1<height and 0<=px1<width and mask[py1,px1]>0 and processed_mask_for_color[py1,px1]==0) # Проверяем и общую маску
                                p2_ok=(0<=py2<height and 0<=px2<width and mask[py2,px2]>0 and processed_mask_for_color[py2,px2]==0)
                                if p1_ok and p2_ok: final_length_px = int(round(current_half_len * 2)); current_half_len += grow_step
                                else: break
                            if final_length_px < 1 : final_length_px = 1 # Минимальная длина 1, если не получилось вырастить
                            # Проверяем минимальные размеры для тонкой кисти
                            if final_length_px >= min_stroke_length_px and thin_w_px >= min_stroke_width_px:
                                cv2.ellipse(processed_mask_for_color,(x,y),(final_length_px//2,thin_w_px//2),current_angle,0,360,255,-1)
                                final_strokes[color_name].append({'center_mm':(round(x/pixels_per_mm,2),round(y/pixels_per_mm,2)),'angle_deg':round(current_angle%360,1),'width_mm':round(thin_brush_width_mm,2),'length_mm':round(final_length_px/pixels_per_mm,2),'brush_type':'thin'})



        # --- ВИЗУАЛИЗАЦИЯ И СОХРАНЕНИЕ СЛОЕВ (РАЗДЕЛЬНО ПО КИСТЯМ) ---
        log.append("\n5. Визуализация слоев по кистям...")
        # ... (код визуализации слоев и сборки композита как в multi_stroke_visualizer.py) ...
        for layer_type, brush_type_flag in [('wide', 'wide'), ('thin', 'thin')]:
             log.append(f"  Генерация слоев для '{brush_type_flag}' кисти...")
             current_layer_list = wide_layer_paths if brush_type_flag == 'wide' else thin_layer_paths
             for layer_index, color_info in enumerate(color_data):
                 bgr = color_info['bgr']; color_name = color_info['name']
                 layer_canvas = np.zeros((height, width, 4), dtype=np.uint8); color_bgra = bgr + (alpha_value,)
                 strokes_to_draw = [s for s in final_strokes.get(color_name, []) if s['brush_type'] == brush_type_flag]
                 if not strokes_to_draw: continue
                 strokes_to_draw = sort_strokes_nearest_neighbor(strokes_to_draw)
                 log.append(f"    Слой {layer_index+1} ({color_name}, {brush_type_flag}): Найдено {len(strokes_to_draw)} мазков.")
                 drawn_count = 0
                 for stroke in strokes_to_draw:
                     center_px = (int(stroke['center_mm'][0] * pixels_per_mm), int(stroke['center_mm'][1] * pixels_per_mm)); length_px = int(stroke['length_mm'] * pixels_per_mm); width_px = int(stroke['width_mm'] * pixels_per_mm); angle = stroke['angle_deg']
                     draw_rounded_rectangle_stroke(layer_canvas, center_px, width_px, length_px, angle, color_bgra)
                     drawn_count += 1
                     cv2.ellipse(layer_canvas, center_px, (length_px // 2, width_px // 2), angle, 0, 360, color_bgra, -1, cv2.LINE_AA); drawn_count += 1
                 if drawn_count > 0 and wet_effect_blur_sigma > 0:
                     log.append(f"    Применение Wet-on-Wet Blur (Sigma={wet_effect_blur_sigma})")
                     ksize = int(wet_effect_blur_sigma * 4) + 1; ksize += (ksize % 2 == 0)
                     try:
                         bgr_channels = layer_canvas[:, :, :3]; alpha_channel = layer_canvas[:, :, 3]
                         bgr_blurred = cv2.GaussianBlur(bgr_channels, (ksize, ksize), wet_effect_blur_sigma)
                         layer_canvas = cv2.merge([bgr_blurred, alpha_channel])
                     except Exception as e_blur: log.append(f"    Предупреждение: Ошибка размытия слоя: {e_blur}")
                 if drawn_count > 0:
                     try: # Добавление подписи
                         text = f"{layer_index+1}: {color_name} ({brush_type_flag}) RGB:{tuple(reversed(bgr))}"
                         font_face=cv2.FONT_HERSHEY_SIMPLEX; font_scale_layer=0.5; font_thickness_layer=1; text_color_layer=(0,0,0,255); bg_color_layer=(255,255,255,180); text_margin=5
                         text_origin = (text_margin, height - text_margin); (text_w, text_h), baseline = cv2.getTextSize(text, font_face, font_scale_layer, font_thickness_layer)
                         rect_x1=text_origin[0]-2; rect_y1=text_origin[1]+baseline+2; rect_x2=min(width-1, text_origin[0]+text_w+2); rect_y2=max(0, text_origin[1]-text_h-2)
                         bg_layer=np.zeros_like(layer_canvas); cv2.rectangle(bg_layer, (rect_x1, rect_y1), (rect_x2, rect_y2), bg_color_layer, cv2.FILLED)
                         alpha_bg=bg_layer[:,:,3]/255.0; alpha_fg=layer_canvas[:,:,3]/255.0
                         for c in range(3): layer_canvas[:,:,c]=layer_canvas[:,:,c]*alpha_fg*(1-alpha_bg)+bg_layer[:,:,c]*alpha_bg
                         layer_canvas[:,:,3] = np.maximum(layer_canvas[:,:,3], bg_layer[:,:,3])
                         cv2.putText(layer_canvas, text, text_origin, font_face, font_scale_layer, text_color_layer, font_thickness_layer, lineType=cv2.LINE_AA)
                     except Exception as e_text: log.append(f"    Предупреждение: Не удалось добавить текст к слою: {e_text}")
                     safe_color_name = "".join(c if c.isalnum() else "_" for c in color_name)
                     layer_filename = f"{base_name}_skel_{brush_type_flag}_layer_{layer_index+1:02d}_{safe_color_name}.png" # Новое имя файла
                     layer_save_path = os.path.join(output_dir, layer_filename)
                     try: log.append(f"    Сохранение слоя: {layer_save_path}"); cv2.imwrite(layer_save_path, layer_canvas); current_layer_list.append(layer_save_path)
                     except Exception as e_save: log.append(f"    Ошибка сохранения слоя: {e_save}")

        # --- СБОРКА КОМПОЗИТА ИЗ СЛОЕВ ---
        log.append("\n6. Сборка композитного изображения из слоев...")
        # ... (код сборки как раньше) ...
        final_composite_bgr = np.full((height, width, 3), tuple(map(int, canvas_color)), dtype=np.uint8)
        if not wide_layer_paths and not thin_layer_paths: log.append("Предупреждение: Слои не сгенерированы.")
        else:
            for layer_list, layer_type_str in [(wide_layer_paths, "шир"), (thin_layer_paths, "тонк")]:
                 if not layer_list: continue
                 log.append(f"  Накладываем слои ({layer_type_str})...")
                 for layer_path in layer_list:
                     layer_bgra = cv2.imread(layer_path, cv2.IMREAD_UNCHANGED)
                     if layer_bgra is None or layer_bgra.shape[2] != 4: log.append(f"  Пропуск слоя: {os.path.basename(layer_path)}"); continue
                     final_composite_bgr = alpha_blend(layer_bgra, final_composite_bgr)

        # --- Сохранение композита и данных JSON ---
        params_str = f"_w{target_canvas_width_cm:.0f}h{target_canvas_height_cm:.0f}_dpi{output_dpi}_bw{wide_brush_width_mm:.0f}-{thin_brush_width_mm:.0f}_thick{thickness_threshold_factor:.1f}_maxlen{max_stroke_length_mm:.0f}_alpha{stroke_alpha_percent:.0f}_wet{wet_effect_blur_sigma:.1f}" # Заменили merge на maxlen
        viz_filename = f"{base_name}_dynstrokes_composite{params_str}.png" # Новое имя
        viz_image_path = os.path.join(output_dir, viz_filename)
        log.append(f"Сохранение композита: {viz_image_path}")
        save_success = cv2.imwrite(viz_image_path, final_composite_bgr)
        # !!! ПОДГОТОВКА И СОХРАНЕНИЕ JSON С НОВОЙ СОРТИРОВКОЙ !!!
        log.append("\n7. Подготовка и сохранение данных JSON (сортировка по кисти + пути)...")
        output_json_data = {
            "metadata": { # ... (metadata как раньше) ...
                 "canvas_width_mm": round(canvas_width_mm, 2), "canvas_height_mm": round(canvas_height_mm, 2), "units": "mm", "origin": "top-left", "x_direction": "right", "y_direction": "down", "angle_convention": "counter-clockwise from positive X", "color_paint_order": [cd['name'] for cd in color_data], "generation_params": stroke_settings, "source_image": os.path.basename(palettized_image_path) },
            "strokes_by_color": OrderedDict()
        }
        for color_info in color_data: # Идем по отсортированному color_data
            color_name = color_info['name']
            if color_name in final_strokes:
                # 1. Разделяем мазки по типу кисти
                wide_strokes = [s for s in final_strokes[color_name] if s['brush_type'] == 'wide']
                thin_strokes = [s for s in final_strokes[color_name] if s['brush_type'] == 'thin']
                # 2. Сортируем каждую группу отдельно
                sorted_wide = sort_strokes_nearest_neighbor(wide_strokes)
                sorted_thin = sort_strokes_nearest_neighbor(thin_strokes)
                # 3. Объединяем: сначала широкие, потом тонкие
                output_json_data["strokes_by_color"][color_name] = sorted_wide + sorted_thin
            else:
                 output_json_data["strokes_by_color"][color_name] = []

        stroke_data_filename = f"{base_name}_dynlen_data{params_str}.json"
        stroke_data_path = os.path.join(output_dir, stroke_data_filename)
        log.append(f"Сохранение данных о мазках: {stroke_data_path}")
        try:
            with open(stroke_data_path, 'w', encoding='utf-8') as f:
                json.dump(output_json_data, f, indent=2, ensure_ascii=False)
        except Exception as e_json: log.append(f"Ошибка сохранения JSON: {e_json}"); stroke_data_path = None

        return viz_image_path, wide_layer_paths, thin_layer_paths, stroke_data_path, "\n".join(log)

    # ... (обработка ошибок) ...
    except ImportError as e: log.append(f"Ошибка импорта: {e}."); return None, [], [], None, "\n".join(log)
    except Exception as e: log.append(f"Ошибка генерации 'динамических' мазков: {e}\n{traceback.format_exc()}"); return None, [], [], None, "\n".join(log)