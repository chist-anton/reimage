# multi_stroke_visualizer.py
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

# Вспомогательные функции (get_setting, calculate_lightness, get_dominant_angle, find_closest_palette_color_rgb, alpha_blend)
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
        print(f"Warning: Размеры слоев для смешивания не совпадают! FG: {foreground_bgra.shape}, BG: {background_bgr.shape}")
        try: # Пытаемся изменить размер, если возможно
            foreground_bgra = cv2.resize(foreground_bgra, (background_bgr.shape[1], background_bgr.shape[0]))
        except Exception as e_resize:
            print(f"Ошибка изменения размера слоя: {e_resize}. Пропуск смешивания."); return background_bgr

    fore_bgr = foreground_bgra[:, :, :3]
    fore_alpha = foreground_bgra[:, :, 3] / 255.0
    alpha_3channel = cv2.merge([fore_alpha, fore_alpha, fore_alpha])
    blended_bgr = (fore_bgr * alpha_3channel) + (background_bgr * (1.0 - alpha_3channel))
    return blended_bgr.astype(np.uint8)

# !!! Функция теперь использует несколько кистей !!!
def generate_multi_brush_visualization(palettized_image_path,
                                       config_palette_rgb,
                                       stroke_settings):
    """
    Создает визуализацию с использованием кистей разного размера,
    слои и данные о координатах мазков. Композит собирается из слоев.
    Возвращает:
    1. Путь к PNG композита.
    2. Список путей к PNG слоев.
    3. Путь к JSON данным.
    4. Лог.
    """
    log = []; viz_image_path = None; layer_paths = []; stroke_data_path = None
    # --- Проверка и получение настроек ---
    if not palettized_image_path or not os.path.exists(palettized_image_path): log.append(f"Ошибка: Изображение не найдено: {palettized_image_path}"); return None, [], None, "\n".join(log)
    if not config_palette_rgb: log.append("Ошибка: Палитра не передана."); return None, [], None, "\n".join(log)
    if not stroke_settings: log.append("Ошибка: Настройки мазков не переданы."); return None, [], None, "\n".join(log)

    log.append("Запуск визуализации многоразмерными мазками...")
    try:
        # Основные настройки холста и рендеринга
        target_canvas_width_cm = get_setting(stroke_settings, "target_canvas_width_cm", 15.0)
        target_canvas_height_cm = get_setting(stroke_settings, "target_canvas_height_cm", 20.0)
        output_dpi = get_setting(stroke_settings, "output_dpi", 150)
        canvas_color = get_setting(stroke_settings, "canvas_color", (255, 255, 255))
        output_dir = get_setting(stroke_settings, "output_dir", "out")

        # Настройки кистей и мазков
        wide_brush_width_mm = get_setting(stroke_settings, "wide_brush_width_mm", 10.0) # Широкая кисть
        thin_brush_width_mm = get_setting(stroke_settings, "thin_brush_width_mm", 3.0)   # Тонкая кисть
        min_area_for_wide_brush_px = get_setting(stroke_settings, "min_area_for_wide_brush_px", 500) # Порог площади
        paint_edges_with_thin_brush = get_setting(stroke_settings, "paint_edges_with_thin_brush", True) # Обводка краев (пока как контур)
        edge_line_thickness = get_setting(stroke_settings, "edge_line_thickness", 1) # Толщина линии обводки

        brush_length_factor = get_setting(stroke_settings, "brush_length_factor", 3.0) # Общий фактор длины
        stroke_overlap = get_setting(stroke_settings, "stroke_overlap", 0.5)           # Общее перекрытие
        stroke_alpha_percent = get_setting(stroke_settings, "stroke_alpha_percent", 70.0) # Общая прозрачность
        paint_order = get_setting(stroke_settings, "paint_order", 'DarkToLight')
        stroke_angle_mode = get_setting(stroke_settings, "stroke_angle_mode", 'DominantDirection')
        angle_jitter = get_setting(stroke_settings, "angle_jitter", 10.0)
        fill_small_areas = get_setting(stroke_settings, "fill_small_areas", True) # Заливать области меньше порога широкой кисти?

        log.append(f"Целевой размер: {target_canvas_width_cm}x{target_canvas_height_cm} см @ {output_dpi} DPI")
        log.append(f"Кисти: Широкая={wide_brush_width_mm}мм, Тонкая={thin_brush_width_mm}мм. Порог площади={min_area_for_wide_brush_px}px")
        log.append(f"Настройки мазков: Фактор дл.={brush_length_factor}, Перекрытие={stroke_overlap}, Прозр.={stroke_alpha_percent}%...")
        # ... (проверки на корректность значений) ...
        if output_dpi <= 0: raise ValueError("DPI > 0")
        if wide_brush_width_mm <=0 or thin_brush_width_mm <=0: raise ValueError("Ширина кистей > 0")
        if min_area_for_wide_brush_px < 0: raise ValueError("Порог площади >= 0")

        stroke_alpha = max(0.0, min(1.0, stroke_alpha_percent / 100.0)); alpha_value = int(stroke_alpha * 255)

    except Exception as e: log.append(f"Ошибка в настройках: {e}"); return None, [], None, "\n".join(log)

    try:
        # --- Загрузка, Очистка Цветов, Масштабирование ---
        log.append(f"Загрузка: {palettized_image_path}")
        img_bgr_orig = cv2.imread(palettized_image_path, cv2.IMREAD_COLOR)
        if img_bgr_orig is None: raise IOError("Не удалось загрузить изображение.")
        orig_h, orig_w, _ = img_bgr_orig.shape
        log.append("Очистка цветов до палитры...")
        palette_bgr_tuples = {tuple(reversed(tuple(map(int, rgb)))) for rgb in config_palette_rgb.values()}
        if not palette_bgr_tuples: raise ValueError("Палитра пуста.")
        unique_colors_bgr_in_image = [tuple(map(int, c)) for c in np.unique(img_bgr_orig.reshape(-1, 3), axis=0)]
        color_correction_map = {bgr: find_closest_palette_color_rgb(bgr, palette_bgr_tuples) for bgr in unique_colors_bgr_in_image if bgr not in palette_bgr_tuples}
        img_bgr_cleaned = img_bgr_orig
        if color_correction_map:
            log.append(f"  Коррекция {len(color_correction_map)} цветов..."); img_bgr_cleaned = img_bgr_orig.copy()
            for rogue_bgr, correct_bgr in color_correction_map.items():
                mask = cv2.inRange(img_bgr_orig, np.array(rogue_bgr, dtype=np.uint8), np.array(rogue_bgr, dtype=np.uint8)); img_bgr_cleaned[mask > 0] = correct_bgr
        else: log.append("  Очистка не требуется.")
        cm_to_inch = 1 / 2.54
        target_w_px = int(target_canvas_width_cm * cm_to_inch * output_dpi); target_h_px = int(target_canvas_height_cm * cm_to_inch * output_dpi)
        scale = min(target_w_px / orig_w, target_h_px / orig_h)
        out_w = int(orig_w * scale); out_h = int(orig_h * scale)
        if out_w <= 0 or out_h <= 0: raise ValueError(f"Некорректный размер: {out_w}x{out_h}")
        log.append(f"Масштабирование до: {out_w}x{out_h} пикс.")
        img_bgr = cv2.resize(img_bgr_cleaned, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        height, width, _ = img_bgr.shape

        # --- Расчет pixels_per_mm и размеров кистей в пикселях ---
        if target_canvas_width_cm > 0: pixels_per_mm = out_w / (target_canvas_width_cm * 10.0)
        elif target_canvas_height_cm > 0: pixels_per_mm = out_h / (target_canvas_height_cm * 10.0)
        else: pixels_per_mm = (output_dpi * cm_to_inch) / 10.0
        if pixels_per_mm <= 1e-6: raise ValueError(f"Некорректный pixels_per_mm ({pixels_per_mm}).")
        log.append(f"Масштаб координат: {pixels_per_mm:.3f} пикс/мм")
        wide_w_px = max(1, int(wide_brush_width_mm * pixels_per_mm)); wide_l_px = max(1, int(wide_w_px * brush_length_factor))
        thin_w_px = max(1, int(thin_brush_width_mm * pixels_per_mm)); thin_l_px = max(1, int(thin_w_px * brush_length_factor))
        log.append(f"Размеры кистей (пикс): Широкая={wide_w_px}x{wide_l_px}, Тонкая={thin_w_px}x{thin_l_px}")

        # --- Определение порядка цветов ---
        log.append(f"Определение порядка цветов ({paint_order})...")
        # ... (код определения и сортировки color_data как раньше) ...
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
        # Сортировка
        if paint_order == 'DarkToLight': color_data.sort(key=lambda x: x['lightness'])
        elif paint_order == 'LightToDark': color_data.sort(key=lambda x: x['lightness'], reverse=True)
        elif paint_order == 'AreaLargeToSmall': color_data.sort(key=lambda x: x['total_area'], reverse=True)
        elif paint_order == 'AreaSmallToLarge': color_data.sort(key=lambda x: x['total_area'])
        elif paint_order == 'Random': random.shuffle(color_data)
        log.append(f"Порядок обработки: {[cd['name'] for cd in color_data]}")


        # --- Генерация СЛОЕВ и данных о мазках ---
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(palettized_image_path))[0]
        stroke_data = {}

        for layer_index, color_info in enumerate(color_data):
            bgr = color_info['bgr']; color_name = color_info['name']
            log.append(f"\nГенерация слоя {layer_index+1}: {color_name} {bgr}")
            stroke_data[color_name] = []
            color_bgra = bgr + (alpha_value,)
            layer_canvas = np.zeros((height, width, 4), dtype=np.uint8) # Прозрачный холст для слоя
            mask = cv2.inRange(img_bgr, np.array(bgr, dtype=np.uint8), np.array(bgr, dtype=np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            for i, contour in enumerate(contours):
                area = cv2.contourArea(contour)
                x_c, y_c, w_c, h_c = cv2.boundingRect(contour)

                # !!! ВЫБОР КИСТИ ПО ПЛОЩАДИ !!!
                is_wide_brush_area = area >= min_area_for_wide_brush_px
                current_brush_w_px = wide_w_px if is_wide_brush_area else thin_w_px
                current_brush_l_px = wide_l_px if is_wide_brush_area else thin_l_px
                current_brush_type = 'wide' if is_wide_brush_area else 'thin'
                # Шаг зависит от текущей кисти
                current_step = max(1, int(current_brush_w_px * (1.0 - stroke_overlap)))

                # Заливка областей меньше порога (если включено)
                if area < min_area_for_wide_brush_px and fill_small_areas:
                    cv2.drawContours(layer_canvas, [contour], -1, bgr + (255,), thickness=cv2.FILLED)
                    continue # Переходим к следующему контуру

                log.append(f"  - Контур {i} (Area: {area:.0f}px): Используется {current_brush_type} кисть.")

                angle = 0
                if stroke_angle_mode == 'DominantDirection': angle = get_dominant_angle(contour)
                elif stroke_angle_mode == 'Horizontal': angle = 0
                elif stroke_angle_mode == 'Vertical': angle = 90

                stroke_count = 0
                # Итерируем по bounding box с шагом текущей кисти
                for y in range(y_c, y_c + h_c, current_step):
                    for x in range(x_c, x_c + w_c, current_step):
                        if mask[y, x] > 0: # Проверяем по маске
                            current_angle = angle
                            if stroke_angle_mode == 'RandomJitter': current_angle += random.uniform(-angle_jitter, angle_jitter)
                            # Рисуем мазок текущей кистью на холсте слоя
                            cv2.ellipse(layer_canvas, (x, y),
                                        (current_brush_l_px // 2, current_brush_w_px // 2), # Размеры текущей кисти
                                        current_angle, 0, 360, color_bgra, thickness=cv2.FILLED, lineType=cv2.LINE_AA)
                            stroke_count += 1
                            # Сохраняем данные о мазке с указанием типа кисти
                            x_mm = x / pixels_per_mm; y_mm = y / pixels_per_mm
                            width_mm = wide_brush_width_mm if is_wide_brush_area else thin_brush_width_mm
                            length_mm = current_brush_l_px / pixels_per_mm
                            stroke_info = {'center_mm': (round(x_mm, 2), round(y_mm, 2)),
                                           'angle_deg': round(current_angle % 360, 1),
                                           'width_mm': round(width_mm, 2), # Записываем ширину ИСПОЛЬЗОВАННОЙ кисти
                                           'length_mm': round(length_mm, 2),
                                           'brush_type': current_brush_type} # !!! Добавляем тип кисти !!!
                            stroke_data[color_name].append(stroke_info)

                # !!! ОБВОДКА КРАЯ (ПРОСТОЙ ВАРИАНТ - ЛИНИЯ) !!!
                if is_wide_brush_area and paint_edges_with_thin_brush and edge_line_thickness > 0:
                     log.append(f"    - Обводка контура {i} тонкой линией (Толщ: {edge_line_thickness}px)")
                     # Рисуем контур НЕПРОЗРАЧНЫМ цветом поверх мазков на слое
                     cv2.drawContours(layer_canvas, [contour], -1, bgr + (255,), thickness=edge_line_thickness, lineType=cv2.LINE_AA)

                if stroke_count > 0: log.append(f"    - Нанесено мазков ({current_brush_type}): {stroke_count}")

            # Сохранение PNG слоя
            if np.any(layer_canvas[:,:,3] > 0):
                safe_color_name = "".join(c if c.isalnum() else "_" for c in color_name)
                layer_filename = f"{base_name}_multistroke_layer_{layer_index+1:02d}_{safe_color_name}.png" # Новое имя файла
                layer_save_path = os.path.join(output_dir, layer_filename)
                try: log.append(f"  Сохранение слоя: {layer_save_path}"); cv2.imwrite(layer_save_path, layer_canvas); layer_paths.append(layer_save_path)
                except Exception as e_save: log.append(f"  Ошибка сохранения слоя {layer_index+1}: {e_save}")

        # --- СБОРКА КОМПОЗИТА ИЗ СЛОЕВ ---
        log.append("\nСборка композитного изображения из слоев...")
        final_composite_bgr = np.full((height, width, 3), tuple(map(int, canvas_color)), dtype=np.uint8)
        if not layer_paths: log.append("Предупреждение: Слои не сгенерированы.")
        else:
            for layer_path in layer_paths:
                 layer_bgra = cv2.imread(layer_path, cv2.IMREAD_UNCHANGED)
                 if layer_bgra is None: log.append(f"  Предупреждение: Не удалось загрузить слой {layer_path}."); continue
                 if layer_bgra.shape[2] != 4: log.append(f"  Предупреждение: Слой {layer_path} не имеет альфа."); continue
                 final_composite_bgr = alpha_blend(layer_bgra, final_composite_bgr)

        # --- Сохранение композита и данных ---
        params_str = f"_w{target_canvas_width_cm:.0f}h{target_canvas_height_cm:.0f}_dpi{output_dpi}_bw{wide_brush_width_mm:.0f}-{thin_brush_width_mm:.0f}_area{min_area_for_wide_brush_px}_alpha{stroke_alpha_percent:.0f}"
        viz_filename = f"{base_name}_multistrokes_composite{params_str}.png"
        viz_image_path = os.path.join(output_dir, viz_filename)
        log.append(f"Сохранение композитной визуализации: {viz_image_path}")
        save_success = cv2.imwrite(viz_image_path, final_composite_bgr)
        if not save_success: log.append("Ошибка: Не удалось сохранить композит!"); viz_image_path = None

        stroke_data_filename = f"{base_name}_multistroke_data{params_str}.json"
        stroke_data_path = os.path.join(output_dir, stroke_data_filename)
        log.append(f"Сохранение данных о мазках: {stroke_data_path}")
        try:
            with open(stroke_data_path, 'w', encoding='utf-8') as f: json.dump(stroke_data, f, indent=2, ensure_ascii=False)
        except Exception as e_json: log.append(f"Ошибка сохранения JSON: {e_json}"); stroke_data_path = None

        return viz_image_path, layer_paths, stroke_data_path, "\n".join(log)

    except ImportError: log.append("Ошибка: skimage или cv2 не найдены."); return None, [], None, "\n".join(log)
    except Exception as e: log.append(f"Ошибка генерации мазков: {e}\n{traceback.format_exc()}"); return None, [], None, "\n".join(log)