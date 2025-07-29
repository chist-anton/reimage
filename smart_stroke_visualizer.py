# smart_stroke_visualizer.py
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
import traceback
import json
from collections import OrderedDict
# Добавляем sys для увеличения лимита рекурсии, если потребуется для TSP-подобных алгоритмов
# import sys
# sys.setrecursionlimit(2000) # Пример, может потребоваться больше

# --- Вспомогательные функции ---
# (get_setting, calculate_lightness, get_dominant_angle, find_closest_palette_color_rgb, alpha_blend - без изменений)
# ... (код этих функций) ...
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

def find_closest_palette_color_rgb(target_bgr_tuple, palette_bgr_tuples):
    if not palette_bgr_tuples: return target_bgr_tuple
    target_bgr_np = np.array(target_bgr_tuple); min_dist = float('inf'); closest_color = None
    for palette_bgr in palette_bgr_tuples:
        palette_bgr_np = np.array(palette_bgr)
        dist = np.sqrt(np.sum((target_bgr_np - palette_bgr_np) ** 2))
        if dist < min_dist: min_dist = dist; closest_color = palette_bgr
    return closest_color if closest_color is not None else target_bgr_tuple

def alpha_blend(foreground_bgra, background_bgr):
    """Накладывает полупрозрачное изображение BGRA на фон BGR."""
    if foreground_bgra is None or background_bgr is None: return background_bgr
    if foreground_bgra.shape[:2] != background_bgr.shape[:2]:
        print(f"Warning: Размеры слоев не совпадают! FG: {foreground_bgra.shape}, BG: {background_bgr.shape}")
        try: foreground_bgra = cv2.resize(foreground_bgra, (background_bgr.shape[1], background_bgr.shape[0]))
        except Exception as e_resize: print(f"Ошибка изменения размера слоя: {e_resize}. Пропуск."); return background_bgr
    fore_bgr = foreground_bgra[:, :, :3]; fore_alpha = foreground_bgra[:, :, 3] / 255.0
    alpha_3channel = cv2.merge([fore_alpha, fore_alpha, fore_alpha])
    blended_bgr = (fore_bgr * alpha_3channel) + (background_bgr * (1.0 - alpha_3channel))
    return blended_bgr.astype(np.uint8)


# !!! ОБНОВЛЕННАЯ ФУНКЦИЯ СОРТИРОВКИ: БЛИЖАЙШИЙ СОСЕД !!!
def sort_strokes_nearest_neighbor(stroke_list):
    """Сортирует список мазков методом ближайшего соседа."""
    if not stroke_list or len(stroke_list) < 2:
        return stroke_list # Нечего сортировать

    sorted_strokes = []
    # Копируем исходный список, чтобы не изменять его
    remaining_strokes = stroke_list[:]
    # Начинаем с первого мазка в исходном (или случайного)
    current_stroke = remaining_strokes.pop(0)
    sorted_strokes.append(current_stroke)

    current_center = np.array(current_stroke['center_mm'])

    while remaining_strokes:
        min_dist_sq = float('inf')
        nearest_idx = -1

        # Ищем ближайшего соседа среди оставшихся
        for i, next_stroke in enumerate(remaining_strokes):
            next_center = np.array(next_stroke['center_mm'])
            dist_sq = np.sum((current_center - next_center) ** 2)
            if dist_sq < min_dist_sq:
                min_dist_sq = dist_sq
                nearest_idx = i

        # Перемещаем найденного ближайшего соседа в отсортированный список
        if nearest_idx != -1:
            current_stroke = remaining_strokes.pop(nearest_idx)
            sorted_strokes.append(current_stroke)
            current_center = np.array(current_stroke['center_mm'])
        else:
            # На всякий случай, если что-то пошло не так
            print("Warning: Не удалось найти ближайшего соседа, прерываем сортировку.")
            break

    return sorted_strokes


def generate_smart_stroke_visualization(palettized_image_path,
                                        config_palette_rgb,
                                        stroke_settings):
    log = []; viz_image_path = None; wide_layer_paths = []; thin_layer_paths = []; stroke_data_path = None
    # ... (Проверка и получение настроек - без изменений) ...
    if not palettized_image_path or not os.path.exists(palettized_image_path): log.append(f"Ошибка: Изображение не найдено: {palettized_image_path}"); return None, [], [], None, "\n".join(log)
    if not config_palette_rgb: log.append("Ошибка: Палитра не передана."); return None, [], [], None, "\n".join(log)
    if not stroke_settings: log.append("Ошибка: Настройки мазков не переданы."); return None, [], [], None, "\n".join(log)
    log.append("Запуск визуализации 'умными' мазками (v3 - Оптимизация пути)...")
    try:
        target_canvas_width_cm = get_setting(stroke_settings, "target_canvas_width_cm", 15.0)
        target_canvas_height_cm = get_setting(stroke_settings, "target_canvas_height_cm", 20.0)
        output_dpi = get_setting(stroke_settings, "output_dpi", 150)
        wet_effect_blur_sigma = get_setting(stroke_settings, "wet_effect_blur_sigma", 0.0)
        wide_brush_width_mm = get_setting(stroke_settings, "wide_brush_width_mm", 10.0)
        thin_brush_width_mm = get_setting(stroke_settings, "thin_brush_width_mm", 3.0)
        min_area_for_wide_brush_px = get_setting(stroke_settings, "min_area_for_wide_brush_px", 500)
        brush_length_factor = get_setting(stroke_settings, "brush_length_factor", 3.0)
        stroke_overlap = get_setting(stroke_settings, "stroke_overlap", 0.5)
        stroke_alpha_percent = get_setting(stroke_settings, "stroke_alpha_percent", 70.0)
        paint_order = get_setting(stroke_settings, "paint_order", 'DarkToLight')
        stroke_angle_mode = get_setting(stroke_settings, "stroke_angle_mode", 'DominantDirection')
        angle_jitter = get_setting(stroke_settings, "angle_jitter", 10.0)
        fill_small_areas = get_setting(stroke_settings, "fill_small_areas", True)
        max_stroke_merge_count = get_setting(stroke_settings, "max_stroke_merge_count", 3)
        canvas_color = get_setting(stroke_settings, "canvas_color", (255, 255, 255))
        output_dir = get_setting(stroke_settings, "output_dir", "out")
        log.append(f"Целевой размер: {target_canvas_width_cm}x{target_canvas_height_cm} см @ {output_dpi} DPI")
        log.append(f"Кисти: Широкая={wide_brush_width_mm}мм, Тонкая={thin_brush_width_mm}мм. Порог={min_area_for_wide_brush_px}px")
        log.append(f"Мазки: Объед.={max_stroke_merge_count}, Фактор дл.={brush_length_factor}, Перекр={stroke_overlap}, Прозр.={stroke_alpha_percent}%...")
        if max_stroke_merge_count < 1: max_stroke_merge_count = 1
        stroke_alpha = max(0.0, min(1.0, stroke_alpha_percent / 100.0)); alpha_value = int(stroke_alpha * 255)
    except Exception as e: log.append(f"Ошибка в настройках: {e}"); return None, [], [], None, "\n".join(log)

    try:
        # --- Загрузка, Очистка, Масштабирование ---
        # ... (без изменений) ...
        log.append(f"Загрузка: {palettized_image_path}")
        img_bgr_orig = cv2.imread(palettized_image_path, cv2.IMREAD_COLOR)
        if img_bgr_orig is None: raise IOError("Не удалось загрузить изображение.")
        orig_h, orig_w, _ = img_bgr_orig.shape
        log.append("Очистка цветов..."); # ... (код очистки) ...
        palette_bgr_tuples = {tuple(reversed(tuple(map(int, rgb)))) for rgb in config_palette_rgb.values()}
        if not palette_bgr_tuples: raise ValueError("Палитра пуста.")
        unique_colors_bgr_in_image = [tuple(map(int, c)) for c in np.unique(img_bgr_orig.reshape(-1, 3), axis=0)]
        color_correction_map = {bgr: find_closest_palette_color_rgb(bgr, palette_bgr_tuples) for bgr in unique_colors_bgr_in_image if bgr not in palette_bgr_tuples}
        img_bgr_cleaned = img_bgr_orig
        if color_correction_map:
            log.append(f"  Коррекция {len(color_correction_map)} цветов..."); img_bgr_cleaned = img_bgr_orig.copy()
            for rogue_bgr, correct_bgr in color_correction_map.items(): mask = cv2.inRange(img_bgr_orig, np.array(rogue_bgr, dtype=np.uint8), np.array(rogue_bgr, dtype=np.uint8)); img_bgr_cleaned[mask > 0] = correct_bgr
        else: log.append("  Очистка не требуется.")
        cm_to_inch = 1 / 2.54; target_w_px = int(target_canvas_width_cm * cm_to_inch * output_dpi); target_h_px = int(target_canvas_height_cm * cm_to_inch * output_dpi)
        scale = min(target_w_px / orig_w, target_h_px / orig_h); out_w = int(orig_w * scale); out_h = int(orig_h * scale)
        if out_w <= 0 or out_h <= 0: raise ValueError(f"Некорректный размер: {out_w}x{out_h}")
        log.append(f"Масштабирование до: {out_w}x{out_h} пикс.")
        img_bgr = cv2.resize(img_bgr_cleaned, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        height, width, _ = img_bgr.shape

        # --- Расчет масштаба и размеров кистей ---
        # ... (без изменений) ...
        if target_canvas_width_cm > 0: pixels_per_mm = out_w / (target_canvas_width_cm * 10.0)
        elif target_canvas_height_cm > 0: pixels_per_mm = out_h / (target_canvas_height_cm * 10.0)
        else: pixels_per_mm = (output_dpi * cm_to_inch) / 10.0
        if pixels_per_mm <= 1e-6: raise ValueError(f"Некорректный pixels_per_mm ({pixels_per_mm}).")
        log.append(f"Масштаб координат: {pixels_per_mm:.3f} пикс/мм")
        wide_w_px = max(1, int(wide_brush_width_mm * pixels_per_mm)); wide_l_px = max(1, int(wide_w_px * brush_length_factor))
        thin_w_px = max(1, int(thin_brush_width_mm * pixels_per_mm)); thin_l_px = max(1, int(thin_w_px * brush_length_factor))
        log.append(f"Размеры кистей (пикс): Широкая={wide_w_px}x{wide_l_px}, Тонкая={thin_w_px}x{thin_l_px}")
        canvas_width_mm = out_w / pixels_per_mm; canvas_height_mm = out_h / pixels_per_mm
        log.append(f"Факт. размер холста: {canvas_width_mm:.1f} x {canvas_height_mm:.1f} мм")

        # --- Определение порядка цветов ---
        # ... (без изменений) ...
        log.append(f"Определение порядка цветов ({paint_order})...")
        unique_colors_bgr_int = [tuple(map(int, c)) for c in np.unique(img_bgr.reshape(-1, 3), axis=0)]
        color_data = []; reverse_palette_map = {v: k for k, v in config_palette_rgb.items()}
        canvas_color_bgr_int = tuple(map(int, canvas_color))
        for bgr_int in unique_colors_bgr_int:
            if bgr_int == canvas_color_bgr_int: continue
            rgb_int = tuple(reversed(bgr_int)); name = reverse_palette_map.get(rgb_int, f"RGB{rgb_int}")
            lightness = calculate_lightness(rgb_int)
            mask = cv2.inRange(img_bgr, np.array(bgr_int, dtype=np.uint8), np.array(bgr_int, dtype=np.uint8))
            area = cv2.countNonZero(mask)
            color_data.append({'bgr': bgr_int, 'rgb': rgb_int, 'name': name, 'lightness': lightness, 'total_area': area})
        if paint_order == 'DarkToLight': color_data.sort(key=lambda x: x['lightness'])
        elif paint_order == 'LightToDark': color_data.sort(key=lambda x: x['lightness'], reverse=True)
        elif paint_order == 'AreaLargeToSmall': color_data.sort(key=lambda x: x['total_area'], reverse=True)
        elif paint_order == 'AreaSmallToLarge': color_data.sort(key=lambda x: x['total_area'])
        elif paint_order == 'Random': random.shuffle(color_data)
        log.append(f"Порядок обработки: {[cd['name'] for cd in color_data]}")


        # --- Планирование, объединение мазков ---
        # ... (логика расчета final_strokes без изменений, она теперь содержит все мазки перед визуализацией) ...
        log.append("\n1. Расчет кандидатов тонких мазков...")
        thin_stroke_candidates = {}
        thin_step = max(1, int(thin_w_px * (1.0 - stroke_overlap)))
        # ... (цикл расчета thin_stroke_candidates) ...
        for color_info in color_data:
            bgr = color_info['bgr']; color_name = color_info['name']
            thin_stroke_candidates[color_name] = []
            mask = cv2.inRange(img_bgr, np.array(bgr, dtype=np.uint8), np.array(bgr, dtype=np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for i, contour in enumerate(contours):
                x_c, y_c, w_c, h_c = cv2.boundingRect(contour)
                angle = 0 # ... определение угла ...
                if stroke_angle_mode == 'DominantDirection': angle = get_dominant_angle(contour)
                elif stroke_angle_mode == 'Horizontal': angle = 0
                elif stroke_angle_mode == 'Vertical': angle = 90
                for y in range(y_c, y_c + h_c, thin_step):
                    for x in range(x_c, x_c + w_c, thin_step):
                        if mask[y,x] > 0:
                            current_angle = angle
                            if stroke_angle_mode == 'RandomJitter': current_angle += random.uniform(-angle_jitter, angle_jitter)
                            thin_stroke_candidates[color_name].append({'x': x, 'y': y, 'angle': current_angle, 'length_px': thin_l_px, 'contour_idx': i})

        log.append("\n2. Планирование широких мазков...")
        wide_strokes_planned_mask = np.zeros((height, width), dtype=np.uint8)
        wide_strokes_data = {}
        wide_step = max(1, int(wide_w_px * (1.0 - stroke_overlap)))
        # ... (цикл планирования wide_strokes_data) ...
        for color_info in color_data:
            bgr = color_info['bgr']; color_name = color_info['name']
            wide_strokes_data[color_name] = []
            mask = cv2.inRange(img_bgr, np.array(bgr, dtype=np.uint8), np.array(bgr, dtype=np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for i, contour in enumerate(contours):
                area = cv2.contourArea(contour)
                if area >= min_area_for_wide_brush_px:
                    x_c, y_c, w_c, h_c = cv2.boundingRect(contour)
                    angle = 0 # ... определение угла ...
                    if stroke_angle_mode == 'DominantDirection': angle = get_dominant_angle(contour)
                    elif stroke_angle_mode == 'Horizontal': angle = 0
                    elif stroke_angle_mode == 'Vertical': angle = 90
                    for y in range(y_c, y_c + h_c, wide_step):
                        for x in range(x_c, x_c + w_c, wide_step):
                            if cv2.pointPolygonTest(contour, (x, y), False) >= 0:
                                current_angle = angle
                                if stroke_angle_mode == 'RandomJitter': current_angle += random.uniform(-angle_jitter, angle_jitter)
                                cv2.ellipse(wide_strokes_planned_mask, (x, y), (wide_l_px // 2, wide_w_px // 2), current_angle, 0, 360, 255, thickness=cv2.FILLED)
                                wide_strokes_data[color_name].append({'x': x, 'y': y, 'angle': current_angle, 'length_px': wide_l_px, 'brush_type':'wide'})


        log.append("\n3. Фильтрация тонких мазков...")
        remaining_thin_strokes = {}
        # ... (код фильтрации) ...
        for color_name, candidates in thin_stroke_candidates.items():
            remaining_thin_strokes[color_name] = []
            for stroke in candidates:
                if wide_strokes_planned_mask[stroke['y'], stroke['x']] == 0:
                    stroke['brush_type'] = 'thin'; remaining_thin_strokes[color_name].append(stroke)
            log.append(f"  - '{color_name}': Оставлено {len(remaining_thin_strokes[color_name])} из {len(candidates)}")


        log.append("\n4. Объединение мазков по длине...")
        final_strokes = {}
        # ... (код объединения мазков) ...
        for stroke_map, brush_type, brush_l_px_current, brush_w_px_current in [
                (wide_strokes_data, 'wide', wide_l_px, wide_w_px),
                (remaining_thin_strokes, 'thin', thin_l_px, thin_w_px)]:
            processed_mask_for_merge = np.zeros((height, width), dtype=np.uint8)
            for color_name, strokes in stroke_map.items():
                if not strokes: continue
                if color_name not in final_strokes: final_strokes[color_name] = []
                log.append(f"  - Объединение '{color_name}' ({brush_type})...")
                strokes.sort(key=lambda s: (s['y'], s['x']))
                bgr = color_data[next(i for i, d in enumerate(color_data) if d['name'] == color_name)]['bgr']
                color_mask = cv2.inRange(img_bgr, np.array(bgr, dtype=np.uint8), np.array(bgr, dtype=np.uint8))
                current_step = max(1, int(brush_w_px_current * (1.0 - stroke_overlap)))
                for stroke in strokes:
                    x, y = stroke['x'], stroke['y']
                    if processed_mask_for_merge[y, x] == 0 and color_mask[y,x] > 0:
                        current_angle = stroke['angle']; merged_count = 1; final_length_px = brush_l_px_current
                        rad_angle = math.radians(current_angle); dx = math.cos(rad_angle); dy = math.sin(rad_angle)
                        last_x, last_y = x, y
                        for merge_attempt in range(1, max_stroke_merge_count):
                            check_dist = final_length_px * (1.0 - stroke_overlap * 0.5)
                            next_x = int(last_x + dx * check_dist); next_y = int(last_y + dy * check_dist)
                            found_next = False
                            for next_candidate in strokes:
                                nc_x, nc_y = next_candidate['x'], next_candidate['y']
                                dist_sq = (nc_x - next_x)**2 + (nc_y - next_y)**2
                                if dist_sq < (current_step * current_step * 0.5) and \
                                   0 <= nc_y < height and 0 <= nc_x < width and \
                                   processed_mask_for_merge[nc_y, nc_x] == 0 and color_mask[nc_y, nc_x] > 0 :
                                    merged_count += 1; final_length_px += brush_l_px_current
                                    cv2.ellipse(processed_mask_for_merge, (nc_x, nc_y), (brush_l_px_current // 2, brush_w_px_current // 2), current_angle, 0, 360, 255, -1)
                                    last_x, last_y = nc_x, nc_y; found_next = True; break
                            if not found_next: break
                        center_x = int(x + dx * (final_length_px - brush_l_px_current) / 2)
                        center_y = int(y + dy * (final_length_px - brush_l_px_current) / 2)
                        cv2.ellipse(processed_mask_for_merge, (center_x, center_y), (final_length_px // 2, brush_w_px_current // 2), current_angle, 0, 360, 255, -1)
                        center_x_mm = center_x / pixels_per_mm; center_y_mm = center_y / pixels_per_mm
                        width_mm = wide_brush_width_mm if brush_type == 'wide' else thin_brush_width_mm
                        length_mm = final_length_px / pixels_per_mm
                        final_stroke_info = {'center_mm': (round(center_x_mm, 2), round(center_y_mm, 2)), 'angle_deg': round(current_angle % 360, 1), 'width_mm': round(width_mm, 2), 'length_mm': round(length_mm, 2), 'brush_type': brush_type, 'merged_strokes': merged_count}
                        final_strokes[color_name].append(final_stroke_info)
                if color_name in final_strokes: log.append(f"    Сгенерировано {len([s for s in final_strokes[color_name] if s['brush_type']==brush_type])} итоговых мазков '{brush_type}'.")
        os.makedirs(output_dir, exist_ok=True) # Убедимся, что папка есть
        base_name = os.path.splitext(os.path.basename(palettized_image_path))[0]


        # --- ВИЗУАЛИЗАЦИЯ И СОХРАНЕНИЕ СЛОЕВ (РАЗДЕЛЬНО ПО КИСТЯМ) ---
        log.append("\n5. Визуализация слоев по кистям...")
        for layer_type, brush_type_flag in [('wide', 'wide'), ('thin', 'thin')]:
            log.append(f"  Генерация слоев для '{brush_type_flag}' кисти...")
            current_layer_list = wide_layer_paths if brush_type_flag == 'wide' else thin_layer_paths
            for layer_index, color_info in enumerate(color_data): # Итерируем по порядку цветов
                bgr = color_info['bgr']; color_name = color_info['name']
                layer_canvas = np.zeros((height, width, 4), dtype=np.uint8) # Прозрачный холст
                color_bgra = bgr + (alpha_value,)
                strokes_to_draw = [s for s in final_strokes.get(color_name, []) if s['brush_type'] == brush_type_flag]
                drawn_count = 0
                if not strokes_to_draw: continue
                strokes_to_draw = sort_strokes_nearest_neighbor(strokes_to_draw) # Сортируем перед рисованием
                log.append(f"    Слой {layer_index+1} ({color_name}, {brush_type_flag}): Найдено {len(strokes_to_draw)} мазков.")

                for stroke in strokes_to_draw:
                    center_px = (int(stroke['center_mm'][0] * pixels_per_mm), int(stroke['center_mm'][1] * pixels_per_mm))
                    length_px = int(stroke['length_mm'] * pixels_per_mm)
                    width_px = int(stroke['width_mm'] * pixels_per_mm)
                    angle = stroke['angle_deg']
                    cv2.ellipse(layer_canvas, center_px, (length_px // 2, width_px // 2), angle, 0, 360, color_bgra, -1, cv2.LINE_AA)
                    drawn_count += 1

                # !!! ИСПРАВЛЕНИЕ: Используем переменную wet_effect_blur_sigma из настроек !!!
                if drawn_count > 0 and wet_effect_blur_sigma > 0:
                    log.append(f"    Применение Wet-on-Wet Blur (Sigma={wet_effect_blur_sigma})")
                    ksize = int(wet_effect_blur_sigma * 4) + 1
                    if ksize % 2 == 0: ksize += 1
                    try:
                        bgr_channels = layer_canvas[:, :, :3]
                        alpha_channel = layer_canvas[:, :, 3] # Сохраняем исходную альфу
                        bgr_blurred = cv2.GaussianBlur(bgr_channels, (ksize, ksize), wet_effect_blur_sigma)
                        layer_canvas = cv2.merge([bgr_blurred, alpha_channel]) # Собираем обратно
                    except Exception as e_blur:
                        log.append(f"    Предупреждение: Ошибка размытия слоя: {e_blur}")
                # !!! КОНЕЦ ИСПРАВЛЕНИЯ !!!


                # !!! ПРИМЕНЕНИЕ РАЗМЫТИЯ "ПО СЫРОМУ" !!!
                if drawn_count > 0 and wet_effect_blur_sigma > 0:
                    log.append(f"    Применение Wet-on-Wet Blur (Sigma={wet_effect_blur_sigma})")
                    ksize = int(wet_effect_blur_sigma * 4) + 1
                    if ksize % 2 == 0: ksize += 1
                    try:
                        bgr_channels = layer_canvas[:, :, :3]
                        alpha_channel = layer_canvas[:, :, 3] # Сохраняем исходную альфу
                        bgr_blurred = cv2.GaussianBlur(bgr_channels, (ksize, ksize), wet_effect_blur_sigma)
                        layer_canvas = cv2.merge([bgr_blurred, alpha_channel]) # Собираем обратно
                    except Exception as e_blur:
                        log.append(f"    Предупреждение: Ошибка размытия слоя: {e_blur}")
                # !!! КОНЕЦ ПРИМЕНЕНИЯ РАЗМЫТИЯ !!!
                if drawn_count > 0:
                    # Добавление подписи к слою
                    # ... (код добавления текста) ...
                    try:
                        text = f"{layer_index+1}: {color_name} ({brush_type_flag}) RGB:{tuple(reversed(bgr))}"
                        font_face = cv2.FONT_HERSHEY_SIMPLEX; font_scale_layer = 0.5; font_thickness_layer = 1; text_color_layer = (0, 0, 0, 255); bg_color_layer = (255, 255, 255, 180); text_margin = 5
                        text_origin = (text_margin, height - text_margin); (text_w, text_h), baseline = cv2.getTextSize(text, font_face, font_scale_layer, font_thickness_layer)
                        rect_x1 = text_origin[0] - 2; rect_y1 = text_origin[1] + baseline + 2; rect_x2 = min(width - 1, text_origin[0] + text_w + 2); rect_y2 = max(0, text_origin[1] - text_h - 2)
                        bg_layer = np.zeros_like(layer_canvas); cv2.rectangle(bg_layer, (rect_x1, rect_y1), (rect_x2, rect_y2), bg_color_layer, cv2.FILLED)
                        alpha_bg = bg_layer[:, :, 3] / 255.0; alpha_fg = layer_canvas[:, :, 3] / 255.0
                        for c in range(3): layer_canvas[:, :, c] = layer_canvas[:, :, c] * alpha_fg * (1 - alpha_bg) + bg_layer[:, :, c] * alpha_bg
                        layer_canvas[:, :, 3] = np.maximum(layer_canvas[:, :, 3], bg_layer[:, :, 3])
                        cv2.putText(layer_canvas, text, text_origin, font_face, font_scale_layer, text_color_layer, font_thickness_layer, lineType=cv2.LINE_AA)
                    except Exception as e_text: log.append(f"    Предупреждение: Не удалось добавить текст к слою: {e_text}")
                    # Сохранение PNG слоя
                    safe_color_name = "".join(c if c.isalnum() else "_" for c in color_name)
                    layer_filename = f"{base_name}_smart_{brush_type_flag}_layer_{layer_index+1:02d}_{safe_color_name}.png"
                    layer_save_path = os.path.join(output_dir, layer_filename)
                    try: log.append(f"    Сохранение слоя: {layer_save_path}"); cv2.imwrite(layer_save_path, layer_canvas); current_layer_list.append(layer_save_path)
                    except Exception as e_save: log.append(f"    Ошибка сохранения слоя: {e_save}")

        # --- СБОРКА КОМПОЗИТА ИЗ СЛОЕВ ---
        log.append("\n6. Сборка композитного изображения из слоев...")
        # ... (код сборки без изменений) ...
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
        params_str = f"_w{target_canvas_width_cm:.0f}h{target_canvas_height_cm:.0f}_dpi{output_dpi}_bw{wide_brush_width_mm:.0f}-{thin_brush_width_mm:.0f}_area{min_area_for_wide_brush_px}_merge{max_stroke_merge_count}_alpha{stroke_alpha_percent:.0f}"
        viz_filename = f"{base_name}_smartstrokes_composite{params_str}.png"
        viz_image_path = os.path.join(output_dir, viz_filename)
        log.append(f"Сохранение композита: {viz_image_path}")
        save_success = cv2.imwrite(viz_image_path, final_composite_bgr)
        if not save_success: log.append("Ошибка сохранения композита!"); viz_image_path = None

        # --- Подготовка и сохранение JSON ---
        log.append("\n7. Подготовка и сохранение данных JSON (с сортировкой мазков)...")
        output_json_data = {
            "metadata": { # !!! Добавляем metadata !!!
                "canvas_width_mm": round(canvas_width_mm, 2),
                "canvas_height_mm": round(canvas_height_mm, 2),
                "units": "mm", "origin": "top-left", "x_direction": "right", "y_direction": "down",
                "angle_convention": "counter-clockwise from positive X",
                "color_paint_order": [cd['name'] for cd in color_data],
                "generation_params": stroke_settings,
                "source_image": os.path.basename(palettized_image_path)
            },
            "strokes_by_color": OrderedDict()
        }
        for color_info in color_data: # Идем по отсортированному color_data
            color_name = color_info['name']
            if color_name in final_strokes:
                # !!! СОРТИРУЕМ МАЗКИ методом ближайшего соседа !!!
                output_json_data["strokes_by_color"][color_name] = sort_strokes_nearest_neighbor(final_strokes[color_name])
            else:
                 output_json_data["strokes_by_color"][color_name] = []

        stroke_data_filename = f"{base_name}_smartstroke_data{params_str}.json"
        stroke_data_path = os.path.join(output_dir, stroke_data_filename)
        log.append(f"Сохранение данных о мазках: {stroke_data_path}")
        try:
            with open(stroke_data_path, 'w', encoding='utf-8') as f:
                json.dump(output_json_data, f, indent=2, ensure_ascii=False)
        except Exception as e_json: log.append(f"Ошибка сохранения JSON: {e_json}"); stroke_data_path = None

        return viz_image_path, wide_layer_paths, thin_layer_paths, stroke_data_path, "\n".join(log) # 5 return

    except ImportError: log.append("Ошибка: skimage или cv2 не найдены."); return None, [], [], None, "\n".join(log) # 5 return
    except Exception as e: log.append(f"Ошибка генерации 'умных' мазков: {e}\n{traceback.format_exc()}"); return None, [], [], None, "\n".join(log) # 5 return