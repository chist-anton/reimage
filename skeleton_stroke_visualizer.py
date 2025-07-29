# skeleton_stroke_visualizer.py
import os
import numpy as np
import cv2
import random
import math
try:
    from skimage.color import rgb2lab
    skimage_available = True
except ImportError:
    skimage_available = False
    def rgb2lab(img): raise ImportError("skimage not installed")

try:
    from scipy.ndimage import distance_transform_edt
    scipy_available = True
except ImportError:
    print("ПРЕДУПРЕЖДЕНИЕ: Библиотека SciPy не найдена. Используется cv2.distanceTransform.")
    scipy_available = False

import traceback
import json
from collections import OrderedDict
import datetime # Для generation_date

# --- Вспомогательные функции (без изменений, кроме добавления draw_rounded_rectangle_mask) ---

def get_setting(settings_dict, key, default_value):
    value = settings_dict.get(key, default_value)
    try:
        # Убедимся, что мы пытаемся конвертировать только если значение не None
        if value is None and default_value is not None: return default_value # Использовать значение по умолчанию, если из UI пришел None
        if isinstance(default_value, int): return int(value)
        if isinstance(default_value, float): return float(value)
        # Для списков/кортежей проверяем, что value - итерируемый тип
        if isinstance(default_value, (list, tuple)) and isinstance(value, (list, tuple)): return tuple(map(int, value))
        if isinstance(default_value, str): return str(value)
        if isinstance(default_value, bool): return bool(value)
    except (ValueError, TypeError):
        print(f"Warning: Неверное значение для '{key}': {value}. Используется значение по умолчанию: {default_value}")
        return default_value
    return value


def calculate_lightness(rgb_tuple):
    if not skimage_available: return 101 # Возвращаем значение вне диапазона [0, 100]
    try:
        # Ensure input is a valid tuple/list of 3 numbers
        if not isinstance(rgb_tuple, (list, tuple)) or len(rgb_tuple) != 3:
             print(f"Warning: Invalid RGB tuple for lightness calculation: {rgb_tuple}")
             return 101 # Возвращаем некорректное значение
        rgb_normalized = np.array(rgb_tuple).reshape(1, 1, 3) / 255.0
        # Convert RGB to LAB. rgb2lab expects float input in range [0, 1].
        lab = rgb2lab(rgb_normalized)
        # The L* component is the first element (index 0)
        return lab[0, 0, 0]
    except Exception as e:
        print(f"Warning: Ошибка расчета LAB для {rgb_tuple}: {e}")
        return 101 # Возвращаем некорректное значение

def get_orientation_from_moments(contour):
    """Определяет угол ориентации контура через моменты инерции."""
    # Требуется минимум 5 точек для fitEllipse, но моменты можно рассчитать с меньшим количеством
    # Проверка на 3 точки для моментов, на 5 для fitEllipse
    if len(contour) < 3:
         # Fallback на bounding box для очень маленьких контуров
         x, y, w, h = cv2.boundingRect(contour)
         return 0 if w >= h else 90

    try:
        M = cv2.moments(contour)
        # Проверка на нулевой момент m00 (площадь), чтобы избежать деления на ноль
        if M['m00'] == 0:
             x, y, w, h = cv2.boundingRect(contour); return 0 if w >= h else 90

        # Центральные моменты второго порядка
        # cv2.moments() возвращает mu'ji, где j - порядок по x, i - порядок по y
        # mu20: j=2, i=0; mu02: j=0, i=2; mu11: j=1, i=1
        # Формула угла: 0.5 * arctan2(2*mu11, mu20-mu02)
        # cv2.moments возвращает уже центральные моменты (mu), не нужно делить на m00
        mu20 = M['mu20']
        mu02 = M['mu02']
        mu11 = M['mu11']

        # Угол главной оси инерции в радианах
        # atan2(y, x)
        # В контексте моментов: y = 2*mu11, x = mu20 - mu02
        # Угол отсчитывается от оси X против часовой стрелки
        angle_rad = 0.5 * math.atan2(2 * mu11, mu20 - mu02)
        angle_deg = math.degrees(angle_rad)

        # atan2 возвращает угол в диапазоне [-180, 180].
        # Часто для ориентации нужен диапазон [0, 180).
        # Можно нормализовать:
        # if angle_deg < 0: angle_deg += 180 # Приведение к [0, 180) - стандарт для ориентации эллипса

        # Однако, поскольку мазки рисуются симметрично по длине от центра,
        # угол angle_deg и angle_deg + 180 дают один и тот же мазок.
        # Угол 0 в atan2(y,x) соответствует положительной оси X.
        # Если мазок должен идти по оси X, угол 0. Если по Y, угол 90.
        # fitEllipse возвращает угол в [0, 180] как угол от оси X против часовой стрелки до *первой* главной оси.
        # Моменты дают угол от оси X против часовой стрелки до *главной* оси.
        # В текущем коде мазок "выращивается" вдоль оси, заданной углом.
        # Если угол 0, мазок растет по горизонтали. Если 90, по вертикали.
        # Кажется, текущий расчет angle_deg (в [-180, 180]) корректен для dx/dy расчета.

        return angle_deg

    except Exception as e:
        print(f"Warning: Ошибка расчета моментов для контура: {e}")
        # Fallback на bounding box
        x, y, w, h = cv2.boundingRect(contour)
        return 0 if w >= h else 90


def find_closest_palette_color_rgb(target_bgr_tuple, palette_bgr_tuples):
    """Находит ближайший цвет из списка BGR кортежей по Евклидову расстоянию в RGB."""
    if not palette_bgr_tuples: return target_bgr_tuple # Возвращаем исходный, если палитра пуста
    target_bgr_np = np.array(target_bgr_tuple, dtype=np.float64) # Используем float для расчетов
    min_dist_sq = float('inf'); closest_color = None

    # Конвертируем палитру в NumPy массив для более быстрого расчета расстояний
    # Ожидаем palette_bgr_tuples как список/множество кортежей int
    palette_np = np.array(list(palette_bgr_tuples), dtype=np.float64)

    # Вычисляем разницу, квадрат разницы и сумму по последней оси (RGB)
    diff = palette_np - target_bgr_np
    dist_sq = np.sum(diff**2, axis=1)

    # Находим индекс с минимальным расстоянием
    min_idx = np.argmin(dist_sq)
    min_dist_sq = dist_sq[min_idx]
    closest_color_np = palette_np[min_idx]

    # Возвращаем цвет в исходном формате (кортеж int)
    closest_color = tuple(map(int, closest_color_np))

    # Проверка на случай, если исходный цвет был в палитре (расстояние 0)
    # Это не строго необходимо, т.к. argmin найдет его, но для ясности
    # if min_dist_sq < 1e-6: # Исходный цвет почти идентичен найденному в палитре
    #     return target_bgr_tuple # Или closest_color - они очень близки

    return closest_color if closest_color is not None else target_bgr_tuple # Fallback, хотя маловероятно после np.argmin


def alpha_blend(foreground_bgra, background_bgr):
    """Накладывает BGRA слой на BGR фон."""
    if foreground_bgra is None or background_bgr is None: return background_bgr
    # Проверяем каналы
    if foreground_bgra.shape[2] != 4:
        print(f"Warning: Foreground layer is not BGRA ({foreground_bgra.shape}). Skipping blend.")
        return background_bgr
    if background_bgr.shape[2] != 3:
         print(f"Warning: Background layer is not BGR ({background_bgr.shape}). Skipping blend.")
         return background_bgr

    # Проверяем размеры
    if foreground_bgra.shape[:2] != background_bgr.shape[:2]:
        print(f"Warning: Размеры слоев не совпадают! FG: {foreground_bgra.shape}, BG: {background_bgr.shape}")
        try:
            # Изменяем размер слоя перед наложением. Используем LINEAR для полупрозрачных слоев.
            foreground_bgra = cv2.resize(foreground_bgra, (background_bgr.shape[1], background_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
            print("Успешно изменено размер слоя.")
        except Exception as e_resize:
            print(f"Ошибка изменения размера слоя: {e_resize}. Пропуск наложения этого слоя.");
            return background_bgr # Возвращаем фон без наложения текущего слоя

    fore_bgr = foreground_bgra[:, :, :3].astype(np.float32); # Используем float32 для расчетов
    fore_alpha = foreground_bgra[:, :, 3].astype(np.float32) / 255.0 # Alpha от 0.0 до 1.0

    # Расширяем alpha до 3 каналов для поэлементного умножения
    alpha_3channel = cv2.merge([fore_alpha, fore_alpha, fore_alpha])

    # Формула альфа-смешивания: output = foreground * alpha + background * (1 - alpha)
    blended_bgr = (fore_bgr * alpha_3channel) + (background_bgr.astype(np.float32) * (1.0 - alpha_3channel))

    # Обрезаем значения до [0, 255] и конвертируем обратно в uint8
    blended_bgr = np.clip(blended_bgr, 0, 255)

    return blended_bgr.astype(np.uint8)


def sort_strokes_nearest_neighbor(stroke_list):
    """Сортирует список мазков методом ближайшего соседа."""
    if not stroke_list or len(stroke_list) < 2:
        return stroke_list # Нечего сортировать

    sorted_strokes = []
    # Создаем копию списка для оставшихся элементов
    remaining_strokes = stroke_list[:]
    # Выбираем первый мазок как начальную точку (можно выбрать случайный или центральный)
    current_stroke = remaining_strokes.pop(0)
    sorted_strokes.append(current_stroke)
    # Получаем координаты центра текущего мазка как NumPy массив для удобства расчетов
    current_center = np.array(current_stroke['center_mm'])

    while remaining_strokes:
        min_dist_sq = float('inf')
        nearest_idx = -1

        # Создаем NumPy массивы центров для оставшихся мазков
        remaining_centers = np.array([s['center_mm'] for s in remaining_strokes])

        # Вычисляем squared Euclidean distance between current_center and all remaining_centers
        # (current_center - remaining_centers) computes difference vectors
        # ** 2 squares each component
        # .sum(axis=1) sums the squared differences for each vector
        dist_sqs = np.sum((current_center - remaining_centers) ** 2, axis=1)

        # Find the index of the minimum distance in the remaining_strokes list
        nearest_idx = np.argmin(dist_sqs)
        min_dist_sq = dist_sqs[nearest_idx]

        if nearest_idx != -1:
            # Получаем ближайший мазок, удаляем его из remaining_strokes и добавляем в sorted_strokes
            current_stroke = remaining_strokes.pop(nearest_idx)
            sorted_strokes.append(current_stroke)
            # Обновляем current_center для следующей итерации
            current_center = np.array(current_stroke['center_mm'])
        else:
             # Этот случай крайне маловероятен с np.argmin на непустом списке,
             # но как подстраховка, если что-то пойдет не так.
            print("Warning: Не удалось найти ближайшего соседа при сортировке мазков.")
            # Добавляем оставшиеся без сортировки, чтобы не потерять
            sorted_strokes.extend(remaining_strokes)
            break

    return sorted_strokes

def draw_rounded_rectangle_stroke(canvas, center, width_px, length_px, angle_deg, color_bgra):
    """
    Рисует повернутый прямоугольник со скругленными краями (имитация мазка) на BGRA холсте.
    """
    if width_px <= 0 or length_px <= 0:
        return # Ничего не рисовать, если размеры некорректны

    # Радиус скругления равен половине ширины
    radius = width_px / 2.0
    rect_length = max(0, length_px - width_px) # Длина центральной прямоугольной части

    # Если длина мазка меньше или равна ширине, рисуем просто круг (или эллипс с равными полуосями)
    if rect_length <= 1e-6: # Используем малое число для сравнения с плавающей точкой
        # Рисуем эллипс/круг
        axes = (int(round(length_px / 2.0)), int(round(width_px / 2.0)))
        # Проверяем, что оси положительны
        if axes[0] > 0 and axes[1] > 0:
             # print(f"Drawing circle/ellipse at {center} with axes {axes} angle {angle_deg}") # Debug
             cv2.ellipse(canvas, tuple(map(int, center)), axes, angle_deg, 0, 360, color_bgra, -1, cv2.LINE_AA)
        return

    # Центр - точка (x, y) в пикселях
    center = tuple(map(int, center))
    # Угол в радианах
    angle_rad = math.radians(angle_deg)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)

    # --- Рассчитываем вершины прямоугольной части ---
    # Смещения от центра до центров полукругов (вдоль угла)
    # Половина длины прямоугольной части
    half_rect_length = rect_length / 2.0
    dx_rect = cos_a * half_rect_length
    dy_rect = sin_a * half_rect_length

    # Смещения для ширины (перпендикулярно углу)
    dx_width = -sin_a * radius
    dy_width = cos_a * radius

    # Координаты 4 вершин центрального прямоугольника
    # (center + dx_rect + dx_width, center + dy_rect + dy_width)
    # (center + dx_rect - dx_width, center + dy_rect - dy_width)
    # (center - dx_rect - dx_width, center - dy_rect - dy_width)
    # (center - dx_rect + dx_width, center - dy_rect + dy_width)

    pt1 = (int(center[0] + dx_rect + dx_width), int(center[1] + dy_rect + dy_width))
    pt2 = (int(center[0] + dx_rect - dx_width), int(center[1] + dy_rect - dy_width))
    pt3 = (int(center[0] - dx_rect - dx_width), int(center[1] - dy_rect - dy_width))
    pt4 = (int(center[0] - dx_rect + dx_width), int(center[1] - dy_rect + dy_width))

    # --- Рисуем компоненты на BGRA холсте ---
    # 1. Центральный прямоугольник (используем fillConvexPoly для надежности)
    contour = np.array([pt1, pt2, pt3, pt4], dtype=np.int32)
    # print(f"Drawing rect at {center} angle {angle_deg} vertices {contour.tolist()}") # Debug
    cv2.fillConvexPoly(canvas, contour, color_bgra, lineType=cv2.LINE_AA)

    # 2. Два полукруга (рисуем как полные эллипсы/круги в центрах)
    center1 = (int(center[0] + dx_rect), int(center[1] + dy_rect))
    center2 = (int(center[0] - dx_rect), int(center[1] - dy_rect))
    axes = (int(round(radius)), int(round(radius))) # Оси для круга

    # Проверяем, что радиус положительный
    if axes[0] > 0 and axes[1] > 0:
        # print(f"Drawing end circles at {center1} and {center2} with radius {radius}") # Debug
        cv2.ellipse(canvas, center1, axes, angle_deg, 0, 360, color_bgra, -1, cv2.LINE_AA)
        cv2.ellipse(canvas, center2, axes, angle_deg, 0, 360, color_bgra, -1, cv2.LINE_AA)

# --- НОВАЯ ВСПОМОГАТЕЛЬНАЯ ФУНКЦИЯ ДЛЯ МАСКИ ---
def draw_rounded_rectangle_mask(canvas_mask, center, width_px, length_px, angle_deg, fill_value=255):
    """
    Рисует повернутый прямоугольник со скругленными краями на одноканальной (uint8) маске.
    Заполняет область заданным fill_value.
    """
    if width_px <= 0 or length_px <= 0:
        return # Ничего не рисовать, если размеры некорректны

    # Радиус скругления равен половине ширины
    radius = width_px / 2.0
    rect_length = max(0, length_px - width_px) # Длина центральной прямоугольной части

    # Если длина мазка меньше или равна ширине, рисуем просто круг (или эллипс с равными полуосями)
    if rect_length <= 1e-6: # Используем малое число для сравнения с плавающей точкой
        # Рисуем эллипс/круг
        axes = (int(round(length_px / 2.0)), int(round(width_px / 2.0)))
        # Проверяем, что оси положительны
        if axes[0] > 0 and axes[1] > 0:
             cv2.ellipse(canvas_mask, tuple(map(int, center)), axes, angle_deg, 0, 360, fill_value, -1, cv2.LINE_AA)
        return

    # Центр - точка (x, y) в пикселях
    center = tuple(map(int, center))
    # Угол в радианах
    angle_rad = math.radians(angle_deg)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)

    # --- Рассчитываем вершины прямоугольной части ---
    half_rect_length = rect_length / 2.0
    dx_rect = cos_a * half_rect_length
    dy_rect = sin_a * half_rect_length

    dx_width = -sin_a * radius
    dy_width = cos_a * radius

    pt1 = (int(center[0] + dx_rect + dx_width), int(center[1] + dy_rect + dy_width))
    pt2 = (int(center[0] + dx_rect - dx_width), int(center[1] + dy_rect - dy_width))
    pt3 = (int(center[0] - dx_rect - dx_width), int(center[1] - dy_rect - dy_width))
    pt4 = (int(center[0] - dx_rect + dx_width), int(center[1] - dy_rect + dy_width))

    # --- Рисуем компоненты на одноканальной маске ---
    # 1. Центральный прямоугольник
    contour = np.array([pt1, pt2, pt3, pt4], dtype=np.int32)
    # Используем fillConvexPoly для заполнения контура
    cv2.fillConvexPoly(canvas_mask, contour, fill_value, lineType=cv2.LINE_AA)

    # 2. Два полукруга (рисуем как полные эллипсы/круги в центрах)
    center1 = (int(center[0] + dx_rect), int(center[1] + dy_rect))
    center2 = (int(center[0] - dx_rect), int(center[1] - dy_rect))
    axes = (int(round(radius)), int(round(radius))) # Оси для круга

    if axes[0] > 0 and axes[1] > 0: # Проверка на нулевой размер
        cv2.ellipse(canvas_mask, center1, axes, angle_deg, 0, 360, fill_value, -1, cv2.LINE_AA)
        cv2.ellipse(canvas_mask, center2, axes, angle_deg, 0, 360, fill_value, -1, cv2.LINE_AA)


# --- Основная функция generate_skeleton_stroke_visualization ---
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
        # Используем get_setting для получения настроек из словаря stroke_settings
        # и предоставляем значения по умолчанию, если ключ отсутствует.
        # float() и int() конвертации убеждают, что значения имеют правильный тип.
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
        output_dir = get_setting(stroke_settings, "output_dir", "out") # output_dir берем из настроек самого stroke_settings
        wet_effect_blur_sigma = get_setting(stroke_settings, "wet_effect_blur_sigma", 0.0)
        thickness_threshold_factor = get_setting(stroke_settings, "thickness_threshold_factor", 1.0)
        min_stroke_width_px = get_setting(stroke_settings, "min_stroke_width_px", 2) # Взято из конфига/документации
        min_stroke_length_px = get_setting(stroke_settings, "min_stroke_length_px", 3) # Взято из конфига/документации
        # Новые настройки для заполнения дыр
        fill_holes_enabled = get_setting(stroke_settings, "fill_small_holes", True)
        small_hole_max_area_mm2_setting = get_setting(stroke_settings, "small_hole_max_area_mm2", 1.0)
        small_hole_max_area_px_setting = get_setting(stroke_settings, "small_hole_max_area_px", 20) # Fallback
        # Новые настройки для заполнения мелких деталей
        fill_tiny_details_setting = get_setting(stroke_settings, "fill_tiny_details", True)
        tiny_detail_max_area_px_setting = get_setting(stroke_settings, "tiny_detail_max_area_px", 25)
        tiny_detail_brush_type_setting = get_setting(stroke_settings, "tiny_detail_brush_type", 'thin')
        # Новые настройки для объединения коллинеарных мазков
        enable_collinear_merge_setting = get_setting(stroke_settings, "enable_collinear_merge", True)
        collinear_angle_tolerance_deg_setting = get_setting(stroke_settings, "collinear_angle_tolerance_deg", 5.0)
        collinear_max_distance_mm_setting = get_setting(stroke_settings, "collinear_max_distance_mm", 1.0)
        collinear_max_gap_mm_setting = get_setting(stroke_settings, "collinear_max_gap_mm", 2.0)
        collinear_max_merged_length_mm_setting = get_setting(stroke_settings, "collinear_max_merged_length_mm", 100.0)
        # Новые параметры для предпочтительной ориентации объединения
        collinear_preferred_orientation_setting = get_setting(stroke_settings, "collinear_preferred_orientation", "Any")
        collinear_orientation_angle_tolerance_deg_setting = get_setting(stroke_settings, "collinear_orientation_angle_tolerance_deg", 15.0)




        log.append(f"Целевой размер: {target_canvas_width_cm}x{target_canvas_height_cm} см @ {output_dpi} DPI")
        log.append(f"Кисти: Широкая={wide_brush_width_mm}мм, Тонкая={thin_brush_width_mm}мм. Порог толщины: {thickness_threshold_factor} * шир. шир. кисти")
        log.append(f"Макс. длина мазка: {max_stroke_length_mm}мм, Перекрытие: {stroke_overlap}, Прозрачность: {stroke_alpha_percent}%")
        log.append(f"Порядок закраски: {paint_order}, Угол мазков: {stroke_angle_mode}, Отклонение угла: {angle_jitter}")
        log.append(f"Эффект 'По сырому' (Blur Sigma): {wet_effect_blur_sigma}, Цвет холста: {canvas_color}")
        log.append(f"Фильтр мазков: Минимальная ширина={min_stroke_width_px}px, Минимальная длина={min_stroke_length_px}px")
        log.append(f"Выходная директория: {output_dir}")
        log.append(f"Заполнение мелких дыр: {'Вкл' if fill_holes_enabled else 'Выкл'}, Макс. площадь (мм²): {small_hole_max_area_mm2_setting}, (px): {small_hole_max_area_px_setting}")
        log.append(f"Заполнение очень мелких деталей: {'Вкл' if fill_tiny_details_setting else 'Выкл'}")
        if fill_tiny_details_setting:
            log.append(f"  Макс. площадь мелкой детали для заполнения: {tiny_detail_max_area_px_setting} px")
            log.append(f"  Тип кисти для мелких деталей: {tiny_detail_brush_type_setting}")
        log.append(f"Объединение коллинеарных мазков: {'Вкл' if enable_collinear_merge_setting else 'Выкл'}")
        if enable_collinear_merge_setting:
            log.append(f"  Допуск угла: {collinear_angle_tolerance_deg_setting} deg")
            log.append(f"  Макс. перпенд. расстояние: {collinear_max_distance_mm_setting} mm")
            log.append(f"  Предпочтительная ориентация: {collinear_preferred_orientation_setting}")
            log.append(f"  Допуск угла ориентации: {collinear_orientation_angle_tolerance_deg_setting} deg")
            log.append(f"  Макс. зазор: {collinear_max_gap_mm_setting} mm")
            log.append(f"  Макс. длина объединенного мазка: {collinear_max_merged_length_mm_setting} mm")

        stroke_alpha = max(0.0, min(1.0, float(stroke_alpha_percent) / 100.0)); alpha_value = int(stroke_alpha * 255)

    except Exception as e:
        log.append(f"Ошибка в настройках: {e}\n{traceback.format_exc()}");
        return None, [], [], None, "\n".join(log)

    try:
        # --- Загрузка, Очистка, Масштабирование ---
        log.append(f"Загрузка: {palettized_image_path}");
        img_bgr_orig = cv2.imread(palettized_image_path, cv2.IMREAD_COLOR)
        if img_bgr_orig is None: raise FileNotFoundError(f"Не удалось загрузить изображение: {palettized_image_path}")

        orig_h, orig_w, _ = img_bgr_orig.shape
        log.append(f"Исходный размер изображения: {orig_w}x{orig_h}")

        log.append("Проверка и очистка цветов до палитры...")
        # Получаем цвета палитры в BGR формате (кортежи int) из config_palette_rgb (который уже RGB кортежи)
        # config_palette_rgb - это словарь {name: (R, G, B)}
        # Нам нужен список кортежей BGR для find_closest_palette_color_rgb
        palette_rgb_tuples = list(config_palette_rgb.values()) # Список кортежей (R, G, B)
        palette_bgr_tuples = {tuple(reversed(c)) for c in palette_rgb_tuples} # Множество кортежей (B, G, R)
        palette_bgr_list = list(palette_bgr_tuples) # Список кортежей (B, G, R) для find_closest

        if not palette_bgr_list:
             raise ValueError("Палитра пуста в config_palette_rgb.")

        # Находим уникальные цвета в загруженном изображении в BGR формате
        unique_colors_bgr_in_image = [tuple(map(int, c)) for c in np.unique(img_bgr_orig.reshape(-1, 3), axis=0)]
        log.append(f"  Найдено уникальных цветов в файле: {len(unique_colors_bgr_in_image)}")

        # Создаем карту коррекции
        color_correction_map = {}
        rogue_colors_found = 0
        for bgr_color in unique_colors_bgr_in_image:
            # Игнорируем полностью прозрачные пиксели, если вдруг изображение было BGRA (хотя тут ожидается BGR)
            # или если цвет совпадает с цветом холста (если он был в изображении до паллетизации)
            # На этом шаге мы чистим цвета *паллетизированного* изображения, поэтому сравниваем с палитрой
            if bgr_color not in palette_bgr_list: # Используем список или множество для быстрого поиска
                closest_palette_bgr = find_closest_palette_color_rgb(bgr_color, palette_bgr_list)
                if bgr_color != closest_palette_bgr: # Только если ближайший цвет отличается
                    color_correction_map[bgr_color] = closest_palette_bgr
                    rogue_colors_found += 1

        img_bgr_cleaned = img_bgr_orig # По умолчанию используем оригинал
        if rogue_colors_found > 0:
            log.append(f"  Найдено {rogue_colors_found} цветов не из палитры. Применение коррекции...")
            # Делаем копию только если есть что менять
            img_bgr_cleaned = img_bgr_orig.copy()
            # Используем inRange и замену, что эффективно для большого количества пикселей
            for rogue_bgr, correct_bgr in color_correction_map.items():
                # print(f"    - Замена {rogue_bgr} -> {correct_bgr}") # Отладочный вывод, можно убрать
                # Создаем маску для "неправильного" цвета в ОРИГИНАЛЕ (или копии, если уже копировали)
                # Важно: inRange ожидает lower/upper bounds как массивы NumPy
                lower_bound = np.array(rogue_bgr, dtype=np.uint8)
                upper_bound = np.array(rogue_bgr, dtype=np.uint8)
                mask_rogue = cv2.inRange(img_bgr_orig, lower_bound, upper_bound)
                # Заменяем пиксели в КОПИИ (img_bgr_cleaned) на правильный цвет
                img_bgr_cleaned[mask_rogue > 0] = correct_bgr
            log.append("  Очистка цветов завершена.")
        else:
            log.append("  Все цвета в файле уже соответствуют палитре. Очистка не требуется.")


        # Расчет пиксельных размеров холста на основе см и DPI
        cm_to_inch = 1 / 2.54
        target_w_px_calc = int(target_canvas_width_cm * cm_to_inch * output_dpi)
        target_h_px_calc = int(target_canvas_height_cm * cm_to_inch * output_dpi)

        # Масштабирование изображения. INTER_NEAREST подходит, т.к. изображение паллетизировано.
        # Сохраняем пропорции, масштабируя до меньшего из двух требуемых размеров
        scale_w = target_w_px_calc / orig_w
        scale_h = target_h_px_calc / orig_h
        scale = min(scale_w, scale_h) # Масштабируем до меньшей стороны, чтобы поместилось

        out_w = int(orig_w * scale)
        out_h = int(orig_h * scale)

        if out_w <= 0 or out_h <= 0: raise ValueError(f"Некорректный размер после масштабирования: {out_w}x{out_h}")

        log.append(f"Масштабирование до пиксельного размера: {out_w}x{out_h}")
        img_bgr = cv2.resize(img_bgr_cleaned, (out_w, out_h), interpolation=cv2.INTER_NEAREST)

        height, width, _ = img_bgr.shape # Фактические размеры после масштабирования

        # --- Расчет масштаба пикс/мм и размеров кистей в пикселях ---
        # Теперь расчет pixels_per_mm должен быть основан на *фактическом* пиксельном размере
        # и *целевом* размере в мм (или см)
        canvas_width_mm = target_canvas_width_cm * 10.0
        canvas_height_mm = target_canvas_height_cm * 10.0

        # Если целевые размеры в см > 0, используем их для pixels_per_mm
        if target_canvas_width_cm > 0 and target_canvas_height_cm > 0:
             # Берем среднее или одно из них, если пропорции сохранены, они должны быть близки
             pixels_per_mm_w = out_w / canvas_width_mm
             pixels_per_mm_h = out_h / canvas_height_mm
             pixels_per_mm = (pixels_per_mm_w + pixels_per_mm_h) / 2.0 # Берем среднее
             # Проверяем, что масштабы по W и H близки, иначе пропорции не сохранились как ожидалось
             if abs(pixels_per_mm_w - pixels_per_mm_h) / pixels_per_mm > 0.01:
                 log.append(f"Warning: pixels_per_mm по ширине ({pixels_per_mm_w:.3f}) и высоте ({pixels_per_mm_h:.3f}) заметно различаются. Используем среднее.")

        elif target_canvas_width_cm > 0:
             pixels_per_mm = out_w / canvas_width_mm
        elif target_canvas_height_cm > 0:
             pixels_per_mm = out_h / canvas_height_mm
        else:
            # Fallback: если целевые см не заданы, рассчитываем pixels/mm из DPI (хотя это менее точно для физического размера)
            pixels_per_inch = output_dpi
            mm_per_inch = 25.4
            pixels_per_mm = pixels_per_inch / mm_per_inch
            log.append(f"Используется расчет pixels_per_mm из DPI ({pixels_per_mm:.3f}). Целевые размеры в см не заданы.")
            # В этом случае фактический размер холста в мм будет зависеть от размера изображения
            canvas_width_mm = out_w / pixels_per_mm
            canvas_height_mm = out_h / pixels_per_mm


        if pixels_per_mm <= 1e-6: raise ValueError(f"Некорректный pixels_per_mm ({pixels_per_mm}). Проверьте настройки размера холста и DPI.")

        log.append(f"Масштаб координат: {pixels_per_mm:.3f} пикс/мм")

        # Размеры кистей и макс. длина мазка в пикселях
        wide_w_px = max(1, int(round(wide_brush_width_mm * pixels_per_mm)))
        thin_w_px = max(1, int(round(thin_brush_width_mm * pixels_per_mm)))
        max_stroke_length_px = max(1, int(round(max_stroke_length_mm * pixels_per_mm)))

        log.append(f"Ширина кистей (пикс): Широкая={wide_w_px}, Тонкая={thin_w_px}. Макс. длина мазка: {max_stroke_length_px}px")
        log.append(f"Факт. размер холста: {canvas_width_mm:.1f} x {canvas_height_mm:.1f} мм")

        # Порог толщины для выбора широкой кисти в пикселях
        wide_brush_threshold_px = wide_w_px * thickness_threshold_factor
        log.append(f"Порог толщины для широкой кисти: {wide_brush_threshold_px:.1f} px")

        # --- Определение порядка цветов ---
        log.append(f"Определение порядка цветов ({paint_order})...")
        # Получаем уникальные цвета из отмасштабированного и очищенного изображения
        unique_colors_bgr_int = [tuple(map(int, c)) for c in np.unique(img_bgr.reshape(-1, 3), axis=0)]
        reverse_palette_map = {v: k for k, v in config_palette_rgb.items()} # RGB tuple -> name

        color_data = []
        canvas_color_bgr_int = tuple(map(int, canvas_color))

        for bgr_int in unique_colors_bgr_int:
             # Пропускаем цвет холста, если он присутствует в изображении (например, белые области)
             if bgr_int == canvas_color_bgr_int:
                 # print(f"Skipping canvas color in color data: {bgr_int}") # Debug
                 continue

             rgb_int = tuple(reversed(bgr_int))
             # Находим имя цвета из палитры, используя RGB кортеж
             name = reverse_palette_map.get(rgb_int, f"RGB{rgb_int}") # Fallback name if not found (shouldn't happen after cleaning)

             # Вычисляем светлоту для сортировки (только если skimage доступна)
             lightness = calculate_lightness(rgb_int)
             # Если calculate_lightness вернул 101 (ошибка или skimage нет), используем 50 как нейтральное
             if lightness == 101: lightness = 50
             # Создаем маску для текущего цвета
             mask = cv2.inRange(img_bgr, np.array(bgr_int, dtype=np.uint8), np.array(bgr_int, dtype=np.uint8))
             # Вычисляем площадь цвета в пикселях
             area = cv2.countNonZero(mask)

             # Добавляем данные о цвете
             color_data.append({'bgr': bgr_int, 'rgb': rgb_int, 'name': name, 'lightness': lightness, 'total_area': area})

        # Сортировка списка color_data по выбранному порядку
        if paint_order == 'DarkToLight':
             color_data.sort(key=lambda x: x['lightness'])
        elif paint_order == 'LightToDark':
             color_data.sort(key=lambda x: x['lightness'], reverse=True)
        elif paint_order == 'AreaLargeToSmall':
             color_data.sort(key=lambda x: x['total_area'], reverse=True)
        elif paint_order == 'AreaSmallToLarge':
             color_data.sort(key=lambda x: x['total_area'])
        elif paint_order == 'Random':
            random.shuffle(color_data)
        # else: No sorting applied for unknown paint_order

        log.append(f"Порядок обработки: {[cd['name'] for cd in color_data]}")


        # --- ГЕНЕРАЦИЯ МАЗКОВ С ДВУМЯ ПРОХОДАМИ ДЛЯ КАЖДОГО ЦВЕТА ---
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(palettized_image_path))[0]
        final_strokes = {}
        log.append("\nПланирование мазков с разделением кистей...")

        # Список цветов в порядке обработки для JSON metadata
        color_paint_order_names = [cd['name'] for cd in color_data]

        merge_params_for_func = {
            'enable_collinear_merge': enable_collinear_merge_setting,
            'collinear_angle_tolerance_deg': collinear_angle_tolerance_deg_setting,
            'collinear_max_distance_mm': collinear_max_distance_mm_setting,
            'collinear_max_gap_mm': collinear_max_gap_mm_setting,
            'collinear_max_merged_length_mm': collinear_max_merged_length_mm_setting,
            'collinear_preferred_orientation': collinear_preferred_orientation_setting, # Новый параметр
            'collinear_orientation_angle_tolerance_deg': collinear_orientation_angle_tolerance_deg_setting # Новый параметр
        }

        for color_info in color_data:
            bgr = color_info['bgr']; color_name = color_info['name']
            log.append(f"  Обработка цвета '{color_name}'")
            if color_name not in final_strokes: final_strokes[color_name] = []

            # Маска для текущего цвета в отмасштабированном изображении
            mask = cv2.inRange(img_bgr, np.array(bgr, dtype=np.uint8), np.array(bgr, dtype=np.uint8))
            if cv2.countNonZero(mask) == 0: log.append("    Маска пуста, пропускаем."); continue

            # --- NEW: Fill small holes of OTHER colors within the current color's area ---
            actual_max_hole_area_px = small_hole_max_area_px_setting
            if small_hole_max_area_mm2_setting > 0 and pixels_per_mm > 1e-6:
                actual_max_hole_area_px = int(round(small_hole_max_area_mm2_setting * (pixels_per_mm ** 2)))
                log.append(f"    Порог для заполнения дыр (из мм²): {actual_max_hole_area_px} px ({small_hole_max_area_mm2_setting} мм^2)")
            elif small_hole_max_area_px_setting > 0:
                 log.append(f"    Порог для заполнения дыр (из px): {actual_max_hole_area_px} px")
            else: # Если оба порога 0, то actual_max_hole_area_px будет 0
                actual_max_hole_area_px = 0


            if fill_holes_enabled and actual_max_hole_area_px > 0:
                log.append(f"    Заполнение мелких дыр (макс. площадь {actual_max_hole_area_px} px)...")
                # 1. Инвертируем маску, чтобы найти области, *не* принадлежащие текущему цвету.
                inverted_mask = cv2.bitwise_not(mask)
                # 2. Находим контуры этих "не-цветных" областей.
                #    Используем RETR_EXTERNAL, так как нам нужны внешние границы этих "дыр".
                hole_contours, _ = cv2.findContours(inverted_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                num_filled_this_color = 0
                for hole_contour in hole_contours:
                    area = cv2.contourArea(hole_contour)
                    # 3. Если площадь "дыры" меньше порога, заполняем ее в *оригинальной* маске.
                    if 0 < area < actual_max_hole_area_px:
                        cv2.drawContours(mask, [hole_contour], -1, 255, cv2.FILLED)
                        num_filled_this_color += 1
                if num_filled_this_color > 0:
                    log.append(f"      Заполнено {num_filled_this_color} дыр для цвета '{color_name}'.")
            # --- END NEW ---


            # Вычисление Distance Transform
            dist_map = None
            if scipy_available:
                try:
                    dist_map = distance_transform_edt(mask)
                except Exception as e_scipy:
                    log.append(f"    Ошибка SciPy distance_transform_edt: {e_scipy}. Пробуем OpenCV.")
                    dist_map = None # Сбрасываем, чтобы попробовать OpenCV

            # Если SciPy недоступен или вызвал ошибку, пробуем OpenCV
            if dist_map is None:
                log.append("    Используем cv2.distanceTransform.")
                try:
                    # cv2.distanceTransform возвращает float32
                    dist_map = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                except Exception as e_cv2:
                    log.append(f"    Критическая ошибка distanceTransform (OpenCV): {e_cv2}. Пропуск цвета.")
                    continue # Важно: если и тут ошибка, пропускаем текущий цвет

            # Находим контуры для определения границ областей
            # Используем копию маски, т.к. findContours может ее изменять в старых версиях OpenCV
            contours, _ = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # processed_mask_for_color отслеживает пиксели, уже "закрашенные" мазками ДЛЯ ЭТОГО ЦВЕТА.
            # Создается новая маска для каждого цвета.
            processed_mask_for_color = np.zeros((height, width), dtype=np.uint8)

            # --- ЭТАП 1: Планирование ШИРОКИХ мазков ---
            log.append(f"    Этап 1: Планирование широких мазков для '{color_name}'")
            # Определяем шаг сетки для поиска стартовых точек мазков
            # Используем ширину кисти с учетом перекрытия
            step_wide_search = max(1, int(wide_w_px * (1.0 - stroke_overlap)))

            # Итерируем по сетке внутри ограничивающих прямоугольников контуров
            for i, contour in enumerate(contours):
                # Ограничивающий прямоугольник контура
                x_c, y_c, w_c, h_c = cv2.boundingRect(contour)

                # Определяем базовый угол для этого контура/области
                angle_contour = 0
                if stroke_angle_mode == 'DominantDirection':
                    # Используем моменты для более точного угла области
                    angle_contour = get_orientation_from_moments(contour)
                elif stroke_angle_mode == 'Horizontal':
                    angle_contour = 0
                elif stroke_angle_mode == 'Vertical':
                    angle_contour = 90
                # RandomJitter будет добавлен позже к индивидуальному углу мазка


                # Итерация по сетке внутри ограничивающего прямоугольника
                # Используем step_wide_search
                for y in range(y_c, y_c + h_c, step_wide_search):
                    for x in range(x_c, x_c + w_c, step_wide_search):
                        # Проверяем, что точка (x, y) находится:
                        # 1. Внутри маски текущего цвета (маска > 0)
                        # 2. Не была обработана предыдущим мазком этого цвета (processed_mask_for_color == 0)
                        # 3. Имеет достаточную локальную толщину для широкой кисти
                        #    Локальная толщина = 2 * расстояние до ближайшего края (из dist_map)
                        if mask[y, x] > 0 and processed_mask_for_color[y, x] == 0 and dist_map[y, x] * 2 >= wide_brush_threshold_px:

                            # Эта точка (x,y) является подходящей стартовой точкой для широкого мазка

                            # Определяем угол для этого конкретного мазка
                            current_angle = angle_contour
                            if stroke_angle_mode == 'RandomJitter':
                                current_angle += random.uniform(-angle_jitter, angle_jitter)

                            # Расчет вектора направления мазка
                            rad_angle = math.radians(current_angle)
                            # dx, dy - это смещение в пикселях для угла current_angle
                            # dx = cos(angle), dy = sin(angle)
                            dx = math.cos(rad_angle)
                            dy = math.sin(rad_angle)

                            # --- "Выращивание" Мазка ---
                            # Начинаем с минимальной возможной длины (равной ширине кисти)
                            # и увеличиваем ее, пока концы мазка находятся в необработанной области маски
                            final_length_px = 0
                            # Минимальная длина мазка, с которой начинаем проверку
                            min_len_px_check = wide_w_px # Начинаем проверять с длины = ширине
                            grow_step = max(1.0, wide_w_px / 4.0) # Шаг увеличения длины
                            current_half_len = min_len_px_check / 2.0 # Половина текущей длины

                            # Итерируем, увеличивая current_half_len, пока не достигнем max_stroke_length_px
                            # или пока концы мазка не выйдут за пределы маски/обработанной области
                            while current_half_len * 2 <= max_stroke_length_px:
                                # Координаты концов мазка, если бы он имел длину current_half_len * 2,
                                # центрированный в (x,y)
                                x1 = x + dx * current_half_len
                                y1 = y + dy * current_half_len
                                x2 = x - dx * current_half_len
                                y2 = y - dy * current_half_len

                                # Проверяем, находятся ли концы мазка (px1, py1) и (px2, py2)
                                # 1. Внутри границ изображения (0 <= py < height, 0 <= px < width)
                                # 2. Внутри маски текущего цвета (mask[py, px] > 0)
                                # 3. В необработанной области (processed_mask_for_color[py, px] == 0)
                                px1, py1 = int(round(x1)), int(round(y1))
                                px2, py2 = int(round(x2)), int(round(y2))

                                p1_ok = (0 <= py1 < height and 0 <= px1 < width and
                                         mask[py1, px1] > 0 and
                                         processed_mask_for_color[py1, px1] == 0)

                                p2_ok = (0 <= py2 < height and 0 <= px2 < width and
                                         mask[py2, px2] > 0 and
                                         processed_mask_for_color[py2, px2] == 0)

                                if p1_ok and p2_ok:
                                    # Оба конца в допустимой области, мазок может быть такой длины.
                                    # Обновляем final_length_px и пытаемся увеличить длину
                                    final_length_px = int(round(current_half_len * 2))
                                    current_half_len += grow_step
                                else:
                                    # Хотя бы один конец вышел или попал в обработанную область,
                                    # текущая длина - максимальная возможная. Останавливаем "выращивание".
                                    break

                            # --- Добавление мазка (если он прошел фильтры) ---
                            # Проверяем, что полученная длина и ширина кисти больше минимальных порогов
                            if final_length_px >= min_stroke_length_px and wide_w_px >= min_stroke_width_px:
                                # Добавляем мазок в список final_strokes
                                # Сохраняем координаты центра, угол, ширину и длину в мм
                                final_strokes[color_name].append({
                                    'center_mm': (round(x / pixels_per_mm, 2), round(y / pixels_per_mm, 2)),
                                    'angle_deg': round(current_angle % 360, 1),
                                    'width_mm': round(wide_brush_width_mm, 2),
                                    'length_mm': round(final_length_px / pixels_per_mm, 2),
                                    'brush_type': 'wide',
                                    'merged_count': 1 # Изначально каждый мазок - это 1 мазок
                                })
                                # !!! ОТМЕЧАЕМ ОБЛАСТЬ МАЗКА НА PROCESSED_MASK_FOR_COLOR !!!
                                # Используем новую функцию для рисования прямоугольника со скругленными краями
                                draw_rounded_rectangle_mask(processed_mask_for_color, (x,y), wide_w_px, final_length_px, current_angle, 255)
                                # print(f"  Added wide stroke for {color_name} at ({x},{y}) len={final_length_px}px ang={current_angle}") # Debug

            # --- ЭТАП 1.6: Объединение коллинеарных ШИРОКИХ мазков ---
            if enable_collinear_merge_setting:
                log.append(f"    Этап 1.6: Объединение коллинеарных широких мазков для '{color_name}'")
                current_wide_strokes = [s for s in final_strokes.get(color_name, []) if s['brush_type'] == 'wide']
                if current_wide_strokes:
                    merged_wide_strokes = _merge_collinear_strokes(current_wide_strokes, wide_brush_width_mm, pixels_per_mm, merge_params_for_func, log)
                    other_strokes_for_color = [s for s in final_strokes.get(color_name, []) if s['brush_type'] != 'wide']
                    final_strokes[color_name] = other_strokes_for_color + merged_wide_strokes
                    log.append(f"      Широкие мазки: было {len(current_wide_strokes)}, стало {len(merged_wide_strokes)} после объединения.")
                else:
                    log.append(f"      Нет широких мазков для объединения.")


            # --- ЭТАП 2: Планирование ТОНКИХ мазков (на незакрашенных участках широкими кистями) ---
            log.append(f"    Этап 2: Планирование тонких мазков для '{color_name}'")
            # Снова итерируем по сетке, но теперь ищем точки, которые еще не обработаны
            # Шаг сетки для тонкой кисти
            step_thin_search = max(1, int(thin_w_px * (1.0 - stroke_overlap)))

            for i, contour in enumerate(contours): # Снова по всем контурам этого цвета
                 x_c, y_c, w_c, h_c = cv2.boundingRect(contour)

                 # Определяем базовый угол для этой области (можно использовать тот же, что и для широкой кисти)
                 angle_contour = 0
                 if stroke_angle_mode == 'DominantDirection': angle_contour = get_orientation_from_moments(contour)
                 elif stroke_angle_mode == 'Horizontal': angle_contour = 0
                 elif stroke_angle_mode == 'Vertical': angle_contour = 90

                 # Итерация по сетке внутри ограничивающего прямоугольника
                 # Используем step_thin_search
                 for y in range(y_c, y_c + h_c, step_thin_search):
                    for x in range(x_c, x_c + w_c, step_thin_search):
                        # Проверяем, что точка (x, y) находится:
                        # 1. Внутри маски текущего цвета (маска > 0)
                        # 2. !!! Не была обработана ни широкими, ни предыдущими тонкими мазками этого цвета (processed_mask_for_color == 0) !!!
                        # Теперь мы просто заполняем оставшиеся места тонкой кистью, не требуя порога толщины
                        if mask[y, x] > 0 and processed_mask_for_color[y, x] == 0:

                            # Эта точка (x,y) является подходящей стартовой точкой для тонкого мазка

                            # Определяем угол для этого конкретного мазка
                            current_angle = angle_contour
                            if stroke_angle_mode == 'RandomJitter':
                                current_angle += random.uniform(-angle_jitter, angle_jitter)

                            # Расчет вектора направления мазка
                            rad_angle = math.radians(current_angle)
                            dx = math.cos(rad_angle)
                            dy = math.sin(rad_angle)

                            # --- "Выращивание" Мазка ---
                            # Начинаем с минимальной возможной длины (равной ширине тонкой кисти)
                            final_length_px = 0
                            min_len_px_check = thin_w_px # Начинаем проверять с длины = ширине
                            grow_step = max(1.0, thin_w_px / 4.0) # Шаг увеличения длины
                            current_half_len = min_len_px_check / 2.0 # Половина текущей длины


                            while current_half_len * 2 <= max_stroke_length_px:
                                # Координаты концов мазка, если бы он имел длину current_half_len * 2,
                                # центрированный в (x,y)
                                x1 = x + dx * current_half_len
                                y1 = y + dy * current_half_len
                                x2 = x - dx * current_half_len
                                y2 = y - dy * current_half_len

                                # Проверяем, находятся ли концы мазка (px1, py1) и (px2, py2)
                                # 1. Внутри границ изображения
                                # 2. Внутри маски текущего цвета
                                # 3. !!! В необработанной области (processed_mask_for_color[py, px] == 0) !!!
                                px1, py1 = int(round(x1)), int(round(y1))
                                px2, py2 = int(round(x2)), int(round(y2))

                                p1_ok = (0 <= py1 < height and 0 <= px1 < width and
                                         mask[py1, px1] > 0 and
                                         processed_mask_for_color[py1, px1] == 0)

                                p2_ok = (0 <= py2 < height and 0 <= px2 < width and
                                         mask[py2, px2] > 0 and
                                         processed_mask_for_color[py2, px2] == 0)

                                if p1_ok and p2_ok:
                                    # Оба конца в допустимой области, мазок может быть такой длины.
                                    final_length_px = int(round(current_half_len * 2))
                                    current_half_len += grow_step
                                else:
                                    # Хотя бы один конец вышел или попал в обработанную область
                                    break

                            # Если не удалось вырастить мазок вообще (например, точка прямо у края),
                            # устанавливаем минимальную длину 1 пиксель, если позволяет min_stroke_length_px
                            if final_length_px == 0:
                                # Если min_stroke_length_px = 1, то 0 < 1, не пройдет фильтр.
                                # Если min_stroke_length_px = 0, то 0 >= 0, пройдет.
                                # Но мазок длиной 0 нет смысла рисовать.
                                # Если минимальная требуемая длина 1 или больше, и мы не смогли вырастить ничего,
                                # то мы просто не добавляем мазок.
                                pass # Ничего не делаем, если final_length_px остался 0

                            # --- Добавление мазка (если он прошел фильтры) ---
                            # Проверяем, что полученная длина и ширина кисти больше минимальных порогов
                            if final_length_px >= min_stroke_length_px and thin_w_px >= min_stroke_width_px:
                                # Добавляем мазок в список final_strokes
                                final_strokes[color_name].append({
                                    'center_mm': (round(x / pixels_per_mm, 2),
                                                  round(y / pixels_per_mm, 2)),
                                    'angle_deg': round(current_angle % 360, 1),
                                    'width_mm': round(thin_brush_width_mm, 2),
                                    'length_mm': round(final_length_px / pixels_per_mm, 2),
                                    'brush_type': 'thin',
                                    'merged_count': 1 # Изначально каждый мазок - это 1 мазок
                                })
                                # !!! ОТМЕЧАЕМ ОБЛАСТЬ МАЗКА НА PROCESSED_MASK_FOR_COLOR !!!
                                # Используем новую функцию для рисования прямоугольника со скругленными краями
                                draw_rounded_rectangle_mask(processed_mask_for_color, (x,y), thin_w_px, final_length_px, current_angle, 255)
                                # print(f"  Added thin stroke for {color_name} at ({x},{y}) len={final_length_px}px ang={current_angle}") # Debug

            # --- ЭТАП 2.1: Объединение коллинеарных ТОНКИХ мазков ---
            if enable_collinear_merge_setting:
                log.append(f"    Этап 2.1: Объединение коллинеарных тонких мазков для '{color_name}'")
                current_thin_strokes = [s for s in final_strokes.get(color_name, []) if s['brush_type'] == 'thin']
                if current_thin_strokes:
                    merged_thin_strokes = _merge_collinear_strokes(current_thin_strokes, thin_brush_width_mm, pixels_per_mm, merge_params_for_func, log)
                    # Важно: не удалять мазки типа 'dot', если они уже были добавлены
                    other_strokes_for_color = [s for s in final_strokes.get(color_name, []) if s['brush_type'] != 'thin']
                    final_strokes[color_name] = other_strokes_for_color + merged_thin_strokes
                    log.append(f"      Тонкие мазки: было {len(current_thin_strokes)}, стало {len(merged_thin_strokes)} после объединения.")
                else:
                    log.append(f"      Нет тонких мазков для объединения.")


            # --- ЭТАП 3: Заполнение очень мелких деталей (NEW) ---
            if fill_tiny_details_setting:
                log.append(f"    Этап 3: Заполнение мелких деталей для '{color_name}'")
                remaining_details_mask = np.zeros_like(mask)
                # Находим пиксели текущего цвета, которые все еще не закрашены
                remaining_details_mask[(mask > 0) & (processed_mask_for_color == 0)] = 255

                if cv2.countNonZero(remaining_details_mask) > 0:
                    detail_contours, _ = cv2.findContours(remaining_details_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    
                    dot_brush_width_px = thin_w_px
                    dot_brush_width_mm = thin_brush_width_mm
                    if tiny_detail_brush_type_setting == 'wide':
                        dot_brush_width_px = wide_w_px
                        dot_brush_width_mm = wide_brush_width_mm
                    
                    # Длина "точки" равна ее ширине
                    dot_length_px = dot_brush_width_px 
                    num_dots_added = 0

                    for det_contour in detail_contours:
                        area = cv2.contourArea(det_contour)
                        if 0 < area <= tiny_detail_max_area_px_setting:
                            M = cv2.moments(det_contour)
                            if M["m00"] > 0: # Убедимся, что площадь не нулевая для расчета центра
                                cX = int(M["m10"] / M["m00"])
                                cY = int(M["m01"] / M["m00"])

                                if processed_mask_for_color[cY, cX] == 0: # Еще раз проверим, что центр не закрашен
                                    if dot_length_px >= min_stroke_length_px and dot_brush_width_px >= min_stroke_width_px:
                                        final_strokes[color_name].append({
                                            'center_mm': (round(cX / pixels_per_mm, 2), round(cY / pixels_per_mm, 2)),
                                            'angle_deg': 0, # Угол для точки не важен
                                            'width_mm': round(dot_brush_width_mm, 2),
                                            'length_mm': round(dot_length_px / pixels_per_mm, 2),
                                            'brush_type': 'dot',
                                            'merged_count': 1 # Точка - это 1 мазок
                                        })
                                        # Отмечаем эту точку как обработанную (рисуем круг)
                                        cv2.circle(processed_mask_for_color, (cX, cY), int(round(dot_brush_width_px / 2.0)), 255, -1)
                                        num_dots_added +=1
                    if num_dots_added > 0:
                        log.append(f"      Добавлено {num_dots_added} точечных мазков для мелких деталей.")
        # --- ВИЗУАЛИЗАЦИЯ И СОХРАНЕНИЕ СЛОЕВ (РАЗДЕЛЬНО ПО КИСТЯМ) ---
        log.append("\n5. Визуализация слоев по кистям...")
        # Идем по порядку цветов, определенному ранее
        # color_data содержит цвета уже в правильном порядке paint_order
        base_name_viz = os.path.splitext(os.path.basename(palettized_image_path))[0] # Имя файла без расширения

        # Списки путей к файлам слоев
        wide_layer_paths = []
        thin_layer_paths = []

        # Создаем базовый холст для композита (цвет холста)
        final_composite_bgr = np.full((height, width, 3), tuple(map(int, canvas_color)), dtype=np.uint8)

        # Идем по цветам в определенном порядке
        for layer_index, color_info in enumerate(color_data):
            bgr = color_info['bgr']
            color_name = color_info['name']
            rgb = color_info['rgb'] # Для подписи

            # Обработка мазков для широкой кисти этого цвета (теперь только 'wide')
            strokes_wide = [s for s in final_strokes.get(color_name, []) if s['brush_type'] == 'wide']

            if strokes_wide:
                 log.append(f"    Генерация слоя для '{color_name}' (Широкая): Найдено {len(strokes_wide)} мазков.")
                 layer_canvas_wide = np.zeros((height, width, 4), dtype=np.uint8) # Прозрачный холст для слоя
                 color_bgra_wide = bgr + (alpha_value,) # Цвет + прозрачность

                 # Сортируем мазки для этого слоя
                 sorted_strokes_wide = sort_strokes_nearest_neighbor(strokes_wide)

                 # Рисуем мазки на слое широкой кисти
                 for stroke in sorted_strokes_wide:
                     center_px = (int(round(stroke['center_mm'][0] * pixels_per_mm)), int(round(stroke['center_mm'][1] * pixels_per_mm)))
                     length_px = int(round(stroke['length_mm'] * pixels_per_mm))
                     width_px = int(round(stroke['width_mm'] * pixels_per_mm)) # Используем реальную ширину кисти
                     angle = stroke['angle_deg']
                     # Рисуем мазок на слое широкой кисти
                     draw_rounded_rectangle_stroke(layer_canvas_wide, center_px, width_px, length_px, angle, color_bgra_wide)

                 # Применяем эффект "по сырому", если задан
                 if wet_effect_blur_sigma > 0:
                     log.append(f"    Применение Wet-on-Wet Blur к слою '{color_name}' (Широкая, Sigma={wet_effect_blur_sigma})")
                     ksize = int(wet_effect_blur_sigma * 4) + 1; ksize += (ksize % 2 == 0) # Ядро должно быть нечетным
                     try:
                         # Размываем только цветовые каналы, сохраняя альфа-канал
                         bgr_channels = layer_canvas_wide[:, :, :3]
                         alpha_channel = layer_canvas_wide[:, :, 3]
                         bgr_blurred = cv2.GaussianBlur(bgr_channels, (ksize, ksize), wet_effect_blur_sigma)
                         layer_canvas_wide = cv2.merge([bgr_blurred, alpha_channel])
                     except Exception as e_blur:
                         log.append(f"    Предупреждение: Ошибка размытия слоя широкой кисти: {e_blur}")

                 # Добавляем подпись к слою
                 try:
                     text = f"{color_name} (Широкая) RGB:{rgb}"
                     # font_face=cv2.FONT_HERSHEY_SIMPLEX; font_scale_layer=0.5; font_thickness_layer=1; text_color_layer=(0,0,0,255); bg_color_layer=(255,255,255,180); text_margin=5
                     font_face=cv2.FONT_HERSHEY_SIMPLEX; font_scale_layer=out_h/1000.0; font_thickness_layer=max(1, int(out_h/500)); text_color_layer=(0,0,0,255); bg_color_layer=(255,255,255,180); text_margin=int(out_h/100)
                     (text_w, text_h), baseline = cv2.getTextSize(text, font_face, font_scale_layer, font_thickness_layer)
                     # Располагаем текст в левом нижнем углу слоя
                     text_origin_x = text_margin
                     text_origin_y = height - text_margin - baseline
                     rect_x1 = text_origin_x - 2
                     rect_y1 = text_origin_y + baseline + 2
                     rect_x2 = min(width - 1, text_origin_x + text_w + 2)
                     rect_y2 = max(0, text_origin_y - text_h - 2) # Ensure y2 is not negative

                     # Рисуем фон для текста
                     bg_layer = np.zeros_like(layer_canvas_wide)
                     cv2.rectangle(bg_layer, (rect_x1, rect_y1), (rect_x2, rect_y2), bg_color_layer, cv2.FILLED)

                     # Накладываем фон текста и текст на слой
                     # Используем альфа-смешивание для полупрозрачного фона
                     alpha_bg = bg_layer[:,:,3] / 255.0
                     alpha_fg = layer_canvas_wide[:,:,3] / 255.0

                     # Смешивание цветовых каналов:
                     for c in range(3):
                         layer_canvas_wide[:,:,c] = layer_canvas_wide[:,:,c] * alpha_fg + bg_layer[:,:,c] * alpha_bg * (1 - alpha_fg)
                         #layer_canvas_wide[:,:,c] = layer_canvas_wide[:,:,c]*(1-alpha_bg) + bg_layer[:,:,c]*alpha_bg # Проще, но не учитывает альфу мазка
                         # output = (fg.rgb * fg.alpha) + (bg.rgb * (1 - fg.alpha))
                         # output_with_text_bg = (fg.rgb*fg.alpha*(1-text_bg.alpha) + text_bg.rgb*text_bg.alpha)/(fg.alpha*(1-text_bg.alpha)+text_bg.alpha) - сложная формула
                         # Проще: накладываем текст/фон текста поверх уже нарисованных мазков
                         # Создадим временное изображение только с текстом и его фоном
                         text_img = np.zeros((height, width, 4), dtype=np.uint8)
                         cv2.rectangle(text_img, (rect_x1, rect_y1), (rect_x2, rect_y2), bg_color_layer, cv2.FILLED)
                         cv2.putText(text_img, text, (text_origin_x, text_origin_y), font_face, font_scale_layer, text_color_layer, font_thickness_layer, lineType=cv2.LINE_AA)

                         # Накладываем text_img (BGRA) на layer_canvas_wide (BGRA)
                         alpha_text = text_img[:,:,3] / 255.0
                         alpha_layer = layer_canvas_wide[:,:,3] / 255.0

                         # Новый альфа-канал: объединяем альфу слоя и альфу текста
                         new_alpha = np.maximum(alpha_layer, alpha_text)
                         # Чтобы избежать деления на ноль
                         new_alpha[new_alpha == 0] = 1e-6 # Малое значение для предотвращения Div/0

                         # Смешивание цветов: цвет текста/фона поверх цвета мазка
                         for c in range(3):
                             layer_canvas_wide[:,:,c] = (layer_canvas_wide[:,:,c] * alpha_layer * (1 - alpha_text) + text_img[:,:,c] * alpha_text) / new_alpha

                         layer_canvas_wide[:,:,3] = (new_alpha * 255).astype(np.uint8)

                 except Exception as e_text: log.append(f"    Предупреждение: Не удалось добавить текст к слою широкой кисти: {e_text}")

                 # Сохраняем слой широкой кисти
                 safe_color_name = "".join(c if c.isalnum() else "_" for c in color_name)
                 layer_filename = f"{base_name_viz}_skel_wide_layer_{layer_index+1:02d}_{safe_color_name}.png"
                 layer_save_path = os.path.join(output_dir, layer_filename)
                 try:
                     log.append(f"    Сохранение слоя: {layer_save_path}");
                     cv2.imwrite(layer_save_path, layer_canvas_wide);
                     wide_layer_paths.append(layer_save_path)
                 except Exception as e_save:
                     log.append(f"    Ошибка сохранения слоя широкой кисти: {e_save}")

            # Обработка мазков для тонкой кисти этого цвета
            # Включаем и стандартные тонкие, и "точечные" мазки в слой тонкой кисти
            strokes_thin = [s for s in final_strokes.get(color_name, []) if s['brush_type'] in ('thin', 'dot')]
            if strokes_thin:
                 log.append(f"    Генерация слоя для '{color_name}' (Тонкая): Найдено {len(strokes_thin)} мазков.")
                 layer_canvas_thin = np.zeros((height, width, 4), dtype=np.uint8) # Прозрачный холст
                 color_bgra_thin = bgr + (alpha_value,) # Цвет + прозрачность

                 # Сортируем мазки для этого слоя
                 sorted_strokes_thin = sort_strokes_nearest_neighbor(strokes_thin)

                 # Рисуем мазки на слое тонкой кисти
                 for stroke in sorted_strokes_thin:
                     center_px = (int(round(stroke['center_mm'][0] * pixels_per_mm)), int(round(stroke['center_mm'][1] * pixels_per_mm)))
                     length_px = int(round(stroke['length_mm'] * pixels_per_mm))
                     width_px = int(round(stroke['width_mm'] * pixels_per_mm)) # Используем реальную ширину кисти
                     angle = stroke['angle_deg']
                     # Рисуем мазок на слое тонкой кисти
                     draw_rounded_rectangle_stroke(layer_canvas_thin, center_px, width_px, length_px, angle, color_bgra_thin)

                 # Применяем эффект "по сырому", если задан
                 if wet_effect_blur_sigma > 0:
                      log.append(f"    Применение Wet-on-Wet Blur к слою '{color_name}' (Тонкая, Sigma={wet_effect_blur_sigma})")
                      ksize = int(wet_effect_blur_sigma * 4) + 1; ksize += (ksize % 2 == 0)
                      try:
                         bgr_channels = layer_canvas_thin[:, :, :3]
                         alpha_channel = layer_canvas_thin[:, :, 3]
                         bgr_blurred = cv2.GaussianBlur(bgr_channels, (ksize, ksize), wet_effect_blur_sigma)
                         layer_canvas_thin = cv2.merge([bgr_blurred, alpha_channel])
                      except Exception as e_blur:
                          log.append(f"    Предупреждение: Ошибка размытия слоя тонкой кисти: {e_blur}")

                 # Добавляем подпись к слою
                 try:
                     text = f"{color_name} (Тонкая) RGB:{rgb}"
                     font_face=cv2.FONT_HERSHEY_SIMPLEX; font_scale_layer=out_h/1000.0; font_thickness_layer=max(1, int(out_h/500)); text_color_layer=(0,0,0,255); bg_color_layer=(255,255,255,180); text_margin=int(out_h/100)
                     (text_w, text_h), baseline = cv2.getTextSize(text, font_face, font_scale_layer, font_thickness_layer)
                     text_origin_x = text_margin
                     text_origin_y = height - text_margin - baseline
                     rect_x1 = text_origin_x - 2
                     rect_y1 = text_origin_y + baseline + 2
                     rect_x2 = min(width - 1, text_origin_x + text_w + 2)
                     rect_y2 = max(0, text_origin_y - text_h - 2) # Ensure y2 is not negative

                     text_img = np.zeros((height, width, 4), dtype=np.uint8)
                     cv2.rectangle(text_img, (rect_x1, rect_y1), (rect_x2, rect_y2), bg_color_layer, cv2.FILLED)
                     cv2.putText(text_img, text, (text_origin_x, text_origin_y), font_face, font_scale_layer, text_color_layer, font_thickness_layer, lineType=cv2.LINE_AA)

                     alpha_text = text_img[:,:,3] / 255.0
                     alpha_layer = layer_canvas_thin[:,:,3] / 255.0
                     new_alpha = np.maximum(alpha_layer, alpha_text)
                     new_alpha[new_alpha == 0] = 1e-6

                     for c in range(3):
                         layer_canvas_thin[:,:,c] = (layer_canvas_thin[:,:,c] * alpha_layer * (1 - alpha_text) + text_img[:,:,c] * alpha_text) / new_alpha

                     layer_canvas_thin[:,:,3] = (new_alpha * 255).astype(np.uint8)

                 except Exception as e_text: log.append(f"    Предупреждение: Не удалось добавить текст к слою тонкой кисти: {e_text}")

                 # Сохраняем слой тонкой кисти
                 safe_color_name = "".join(c if c.isalnum() else "_" for c in color_name)
                 layer_filename = f"{base_name_viz}_skel_thin_layer_{layer_index+1:02d}_{safe_color_name}.png"
                 layer_save_path = os.path.join(output_dir, layer_filename)
                 try:
                     log.append(f"    Сохранение слоя: {layer_save_path}");
                     cv2.imwrite(layer_save_path, layer_canvas_thin);
                     thin_layer_paths.append(layer_save_path)
                 except Exception as e_save:
                     log.append(f"    Ошибка сохранения слоя тонкой кисти: {e_save}")


        # --- СБОРКА КОМПОЗИТА ИЗ СЛОЕВ ---
        log.append("\n6. Сборка композитного изображения из слоев...")
        # Накладываем слои в порядке их генерации (широкие, потом тонкие, в порядке color_paint_order)
        # Это уже происходит, т.к. wide_layer_paths и thin_layer_paths заполняются по этому порядку

        all_layer_paths = wide_layer_paths + thin_layer_paths # Накладываем сначала широкие, потом тонкие

        if not all_layer_paths:
             log.append("Предупреждение: Слои не сгенерированы для композита.")
        else:
            for layer_path in all_layer_paths:
                layer_bgra = cv2.imread(layer_path, cv2.IMREAD_UNCHANGED)
                if layer_bgra is None or layer_bgra.shape[2] != 4:
                    log.append(f"  Пропуск невалидного слоя при сборке композита: {os.path.basename(layer_path)}"); continue
                final_composite_bgr = alpha_blend(layer_bgra, final_composite_bgr)
            log.append("Сборка композита завершена.")


        # --- Сохранение композита и данных JSON ---
        params_str = f"_w{target_canvas_width_cm:.0f}h{target_canvas_height_cm:.0f}_dpi{output_dpi}_bw{wide_brush_width_mm:.0f}-{thin_brush_width_mm:.0f}_thick{thickness_threshold_factor:.1f}_maxlen{max_stroke_length_mm:.0f}_alpha{stroke_alpha_percent:.0f}_wet{wet_effect_blur_sigma:.1f}"
        viz_filename = f"{base_name_viz}_dynstrokes_composite{params_str}.png"
        viz_image_path = os.path.join(output_dir, viz_filename)
        log.append(f"Сохранение композита: {viz_image_path}")
        save_success = cv2.imwrite(viz_image_path, final_composite_bgr)
        if not save_success: log.append("Ошибка: Не удалось сохранить композитное изображение.")


        # --- Подготовка и Сохранение JSON ---
        log.append("\n7. Подготовка и сохранение данных JSON (сортировка по кисти + пути)...")
        output_json_data = {
            "metadata": {
                "description": f"Stroke plan generated from {os.path.basename(palettized_image_path)} with dynamic length strokes",
                "source_file": os.path.basename(palettized_image_path),
                "generation_date": datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                "canvas_width_mm": round(canvas_width_mm, 2),
                "canvas_height_mm": round(canvas_height_mm, 2),
                "color_paint_order": color_paint_order_names,
                "estimated_duration_s": -1, # Заглушка, можно рассчитать позже
                "generator_version": "skeleton_stroke_v1.1", # Пример версии
                 "units": "mm",
                 "origin": "top-left",
                 "x_direction": "right",
                 "y_direction": "down",
                "angle_convention": "counter-clockwise from positive X",
                "generation_params": stroke_settings
            },
            "strokes_by_color": OrderedDict() # Используем OrderedDict для сохранения порядка цветов
        }

        # Идем по цветам в том же порядке, что и при обработке
        stroke_global_counter = 0
        for color_name in color_paint_order_names:
            # Получаем мазки для этого цвета (если они есть)
            color_strokes = final_strokes.get(color_name, [])
            
            # Добавляем stroke_id и опциональные поля
            processed_color_strokes = []
            for idx, stroke in enumerate(color_strokes): # ИСПРАВЛЕНИЕ: используем color_strokes
                stroke_global_counter += 1
                new_stroke = stroke.copy()
                new_stroke['stroke_id'] = f"{color_name.replace(' ','_')[:5]}_{stroke_global_counter:04d}"
                new_stroke.setdefault('pressure_factor', 1.0)
                new_stroke.setdefault('speed_factor', 1.0)
                # width_mm уже должен быть в stroke
                # merged_count уже должен быть в stroke
                processed_color_strokes.append(new_stroke)

            # 1. Разделяем мазки по типу кисти
            wide_strokes = [s for s in processed_color_strokes if s['brush_type'] == 'wide']
            thin_strokes = [s for s in processed_color_strokes if s['brush_type'] in ('thin', 'dot')] # 'dot' идет с тонкими

            # 2. Сортируем каждую группу отдельно методом ближайшего соседа
            sorted_wide = sort_strokes_nearest_neighbor(wide_strokes)
            sorted_thin = sort_strokes_nearest_neighbor(thin_strokes)

            # 3. Объединяем списки: сначала все широкие, затем все тонкие
            output_json_data["strokes_by_color"][color_name] = sorted_wide + sorted_thin
            log.append(f"  Цвет '{color_name}': {len(sorted_wide)} шир. мазков, {len(sorted_thin)} тонк. мазков.")


        stroke_data_filename = f"{base_name_viz}_dynlen_data{params_str}.json"
        stroke_data_path = os.path.join(output_dir, stroke_data_filename)
        log.append(f"Сохранение данных о мазках: {stroke_data_path}")
        try:
            with open(stroke_data_path, 'w', encoding='utf-8') as f:
                # ensure_ascii=False позволяет сохранять русские символы в именах цветов
                json.dump(output_json_data, f, indent=2, ensure_ascii=False)
        except Exception as e_json:
            log.append(f"Ошибка сохранения JSON: {e_json}\n{traceback.format_exc()}");
            stroke_data_path = None # Сбрасываем путь, если сохранение не удалось

        log.append("\nВизуализация мазков завершена.")
        return viz_image_path, wide_layer_paths, thin_layer_paths, stroke_data_path, "\n".join(log)

    except ImportError as e:
        log.append(f"Ошибка импорта необходимой библиотеки: {e}. Убедитесь, что установлены scikit-image, scipy, opencv-python, numpy.");
        return None, [], [], None, "\n".join(log)
    except FileNotFoundError as e:
        log.append(f"Ошибка файла: {e}. Убедитесь, что путь к изображению корректен.");
        return None, [], [], None, "\n".join(log)
    except ValueError as e:
        log.append(f"Ошибка значения параметра: {e}. Проверьте настройки.");
        return None, [], [], None, "\n".join(log)
    except Exception as e:
        log.append(f"Непредвиденная ошибка генерации мазков: {e}\n{traceback.format_exc()}");
        return None, [], [], None, "\n".join(log)


# --- Функции для объединения коллинеарных мазков ---
def _get_stroke_endpoints_mm(stroke):
    """Вычисляет начальную и конечную точки мазка в мм."""
    center_x_mm, center_y_mm = stroke['center_mm']
    length_mm = stroke['length_mm']
    angle_rad = math.radians(stroke['angle_deg'])
    half_len_mm = length_mm / 2.0
    dx = math.cos(angle_rad) * half_len_mm
    dy = math.sin(angle_rad) * half_len_mm
    start_point_mm = (center_x_mm - dx, center_y_mm - dy)
    end_point_mm = (center_x_mm + dx, center_y_mm + dy)
    return start_point_mm, end_point_mm

def _distance_mm(p1_mm, p2_mm):
    """Расстояние между двумя точками в мм."""
    return math.sqrt((p1_mm[0] - p2_mm[0])**2 + (p1_mm[1] - p2_mm[1])**2)

def _check_stroke_mergeability(stroke1, stroke2, params):
    """
    Проверяет, можно ли объединить stroke2 с stroke1 (который может быть уже объединенным).
    Возвращает (is_mergeable, gap_mm, new_merged_stroke_params_if_merged or None).
    """
    angle_tol = params['collinear_angle_tolerance_deg']
    dist_tol_mm = params['collinear_max_distance_mm'] # Макс. перпендикулярное расстояние
    gap_tol_mm = params['collinear_max_gap_mm']       # Макс. продольный зазор
    max_merged_len_mm = params['collinear_max_merged_length_mm']
    preferred_orientation = params.get('collinear_preferred_orientation', 'Any')
    orientation_angle_tolerance = params.get('collinear_orientation_angle_tolerance_deg', 15.0)

    s1_angle = stroke1['angle_deg']; s2_angle = stroke2['angle_deg']

    # --- ПРОВЕРКА ПРЕДПОЧТИТЕЛЬНОЙ ОРИЕНТАЦИИ для stroke1 ---
    # (stroke2 будет проверен косвенно через angle_diff с s1_angle)
    if preferred_orientation != 'Any':
        target_angle_map = {
            'Horizontal': 0,
            'Vertical': 90,
            'Diag45': 45,
            'DiagNeg45': -45 # или 315
        }
        target_orientation_angle = target_angle_map.get(preferred_orientation)

        if target_orientation_angle is not None:
            # Нормализуем углы для сравнения (например, к диапазону -90 до 90 для линий)
            # Угол линии не имеет направления, поэтому 0 и 180 - это одна и та же линия.
            def normalize_line_angle(angle):
                angle = angle % 180 # Приводим к [0, 180)
                if angle > 90:      # Затем к [-90, 90) для удобства сравнения с 0, 45, 90
                    angle -= 180
                return angle

            s1_norm_angle = normalize_line_angle(s1_angle)
            target_norm_angle = normalize_line_angle(target_orientation_angle)
            
            # Разница углов с учетом цикличности
            angle_diff_to_target = abs(s1_norm_angle - target_norm_angle)
            angle_diff_to_target = min(angle_diff_to_target, 180 - angle_diff_to_target) # Учитываем, что 85 и -85 это близко к 90

            if angle_diff_to_target > orientation_angle_tolerance:
                return False, 0, None # Не соответствует предпочтительной ориентации
    # --- КОНЕЦ ПРОВЕРКИ ПРЕДПОЧТИТЕЛЬНОЙ ОРИЕНТАЦИИ ---

    angle_diff = abs(s1_angle - s2_angle)
    angle_diff = min(angle_diff, 360 - angle_diff) # Угол между 0 и 180
    if angle_diff > 90: angle_diff = 180 - angle_diff # Эффективный угол между линиями (0-90)
    if angle_diff > angle_tol: return False, 0, None

    s1_p1, s1_p2 = _get_stroke_endpoints_mm(stroke1)
    s2_p1, s2_p2 = _get_stroke_endpoints_mm(stroke2)
    s1_center = stroke1['center_mm']; s2_center = stroke2['center_mm']

    # Проверка перпендикулярного расстояния от центра s2 до линии s1
    x1, y1 = s1_p1; x2, y2 = s1_p2; x0, y0 = s2_center
    if (x1, y1) == (x2, y2): perp_dist_mm = _distance_mm(s1_center, s2_center)
    else:
        num = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1)
        den = math.sqrt((y2 - y1)**2 + (x2 - x1)**2)
        perp_dist_mm = num / den if den != 0 else _distance_mm(s1_center, s2_center)

    if perp_dist_mm > dist_tol_mm: return False, 0, None

    # Находим пару ближайших конечных точек и "внешние" точки для нового мазка
    connections = [
        (_distance_mm(s1_p1, s2_p1), s1_p2, s2_p2), # s1_start-s2_start -> new stroke s1_end-s2_end
        (_distance_mm(s1_p1, s2_p2), s1_p2, s2_p1), # s1_start-s2_end   -> new stroke s1_end-s2_start
        (_distance_mm(s1_p2, s2_p1), s1_p1, s2_p2), # s1_end-s2_start   -> new stroke s1_start-s2_end
        (_distance_mm(s1_p2, s2_p2), s1_p1, s2_p1)  # s1_end-s2_end     -> new stroke s1_start-s2_start
    ]
    connections.sort(key=lambda x: x[0]) # Сортируем по расстоянию между ближайшими концами
    
    actual_gap_mm = connections[0][0]
    if actual_gap_mm > gap_tol_mm: return False, 0, None

    # "Внешние" точки, которые образуют новый объединенный мазок
    outer_ep1, outer_ep2 = connections[0][1], connections[0][2]
    
    new_len_mm = _distance_mm(outer_ep1, outer_ep2)
    if new_len_mm > max_merged_len_mm: return False, 0, None

    new_center_x = (outer_ep1[0] + outer_ep2[0]) / 2.0
    new_center_y = (outer_ep1[1] + outer_ep2[1]) / 2.0
    new_angle_rad = math.atan2(outer_ep2[1] - outer_ep1[1], outer_ep2[0] - outer_ep1[0])
    new_angle_deg = math.degrees(new_angle_rad)

    merged_stroke = {
        'center_mm': (round(new_center_x, 2), round(new_center_y, 2)),
        'angle_deg': round(new_angle_deg % 360, 1),
        'width_mm': stroke1['width_mm'], # Ширина остается от исходного типа
        'length_mm': round(new_len_mm, 2),
        'brush_type': stroke1['brush_type'],
        'merged_count': stroke1.get('merged_count', 1) + stroke2.get('merged_count', 1)
    }
    return True, round(actual_gap_mm, 2), merged_stroke

def _merge_collinear_strokes(original_strokes, brush_width_mm, pixels_per_mm, merge_params, log):
    """Объединяет коллинеарные мазки."""
    if not original_strokes or not merge_params.get('enable_collinear_merge', False):
        return original_strokes

    available = [s.copy() for s in original_strokes]
    for s_orig in available: s_orig.setdefault('merged_count', 1) # Инициализация
    
    final_strokes = []
    
    while available:
        current_chain = available.pop(0) # Начинаем новую цепочку
        
        merged_in_iteration = True
        while merged_in_iteration:
            merged_in_iteration = False
            best_candidate_idx = -1
            best_merged_candidate_stroke = None
            smallest_gap = float('inf')

            for i, candidate in enumerate(available):
                is_mergeable, gap, potential_merged = _check_stroke_mergeability(current_chain, candidate, merge_params)
                if is_mergeable and gap < smallest_gap:
                    smallest_gap = gap
                    best_candidate_idx = i
                    best_merged_candidate_stroke = potential_merged
            
            if best_candidate_idx != -1:
                current_chain = best_merged_candidate_stroke
                available.pop(best_candidate_idx)
                merged_in_iteration = True
        
        final_strokes.append(current_chain)
        
    return final_strokes

# --- Конец функций для объединения ---


# --- Заглушки, если модуль запускается напрямую (для тестов) ---
if __name__ == "__main__":
    print("Запуск skeleton_stroke_visualizer.py напрямую (тестовый режим)...")

    # Пример тестовых данных
    # Требуется dummy_palettized.png и config.json для запуска
    dummy_image_path = "dummy_palettized.png"
    config_path = "config.json"

    # Создаем dummy_palettized.png, если его нет
    if not os.path.exists(dummy_image_path):
        print(f"Создание заглушки изображения: {dummy_image_path}")
        dummy_img = np.full((100, 100, 3), (255, 255, 255), dtype=np.uint8) # Белый квадрат
        # Добавим немного цвета
        cv2.rectangle(dummy_img, (10, 10), (50, 50), (0, 0, 255), -1) # Синий квадрат
        cv2.circle(dummy_img, (75, 75), 20, (0, 255, 0), -1) # Зеленый круг
        # Используем цвета из config.json palette_rgb
        dummy_img[60:90, 10:40] = (0, 139, 0) # Dark_Green BGR
        dummy_img[60:90, 60:90] = (255, 0, 0) # Red BGR
        cv2.imwrite(dummy_image_path, dummy_img)

    # Загрузка тестовой конфигурации
    test_config = {
        "palette_rgb": {
          "Red": [255, 0, 0],
          "Green": [0, 128, 0],
          "Dark_Green": [0, 100, 0], # Добавим из вашей палитры
          "Blue": [0, 0, 255],
          "White": [255, 255, 255],
          "Black": [0, 0, 0]
        },
         "output_dir": "out_test_skel",
         "skeleton_stroke_settings": {
            "target_canvas_width_cm": 5.0,
            "target_canvas_height_cm": 5.0,
            "output_dpi": 150,
            "wide_brush_width_mm": 2.0,
            "thin_brush_width_mm": 0.5,
            "thickness_threshold_factor": 1.0,
            "min_stroke_width_px": 1, # Снизим для теста
            "min_stroke_length_px": 1, # Снизим для теста
            "max_stroke_length_mm": 20.0,
            "stroke_overlap": 0.3,
            "stroke_alpha_percent": 80.0,
            "wet_effect_blur_sigma": 0.2,
            "paint_order": "DarkToLight",
            "stroke_angle_mode": "DominantDirection",
            "angle_jitter": 5.0,
            "canvas_color": [255, 255, 255],
            "output_dir": "out_test_skel" # Указываем тестовую директорию
         }
    }

    # Сохраняем тестовый конфиг, если нет config.json
    if not os.path.exists(config_path):
         print(f"Создание заглушки config.json: {config_path}")
         with open(config_path, 'w', encoding='utf-8') as f:
             json.dump(test_config, f, indent=2, ensure_ascii=False)
         config_data = test_config # Используем тестовые данные, если файл создан
    else:
         # Если config.json существует, пытаемся загрузить его
         try:
             with open(config_path, 'r', encoding='utf-8') as f:
                 config_data = json.load(f)
             # Добавляем дефолты для скелетных мазков, если они не в конфиге
             default_skel_settings = test_config['skeleton_stroke_settings']
             config_data.setdefault('skeleton_stroke_settings', {})
             for key, val in default_skel_settings.items():
                 config_data['skeleton_stroke_settings'].setdefault(key, val)
             config_data['skeleton_stroke_settings']['output_dir'] = "out_test_skel" # Принудительно ставим тестовый вывод
             print(f"Загружен config.json для теста.")
         except Exception as e:
             print(f"Ошибка загрузки config.json для теста: {e}. Используются жестко заданные тестовые настройки.")
             config_data = test_config


    # Конвертируем палитру в кортежи для функции
    palette_rgb_for_func = {k: tuple(v) for k, v in config_data.get('palette_rgb', {}).items()}
    skeleton_settings_for_func = config_data.get('skeleton_stroke_settings', {})


    # Запуск функции
    viz_image_path, wide_layers, thin_layers, data_path, log_output = generate_skeleton_stroke_visualization(
        dummy_image_path,
        palette_rgb_for_func,
        skeleton_settings_for_func
    )

    print("\n--- Результаты Теста ---")
    print(log_output)
    print(f"\nКомпозит: {viz_image_path}")
    print(f"Слои широкой кисти ({len(wide_layers)}): {wide_layers}")
    print(f"Слои тонкой кисти ({len(thin_layers)}): {thin_layers}")
    print(f"JSON данные: {data_path}")