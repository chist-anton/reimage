# curve_stroke_generator.py
import os
import numpy as np
import cv2
import random
import math
try:
    from skimage.morphology import skeletonize
    from skimage.measure import approximate_polygon, find_contours
    # Для Distance Transform, если понадобится для определения ширины кисти
    from skimage.color import rgb2lab # Если будем использовать светлоту для сортировки
    skimage_available_curve = True
except ImportError:
    print("ПРЕДУПРЕЖДЕНИЕ (curve_stroke_generator): scikit-image не найдена или не все модули. Скелетизация и упрощение могут быть недоступны.")
    skimage_available_curve = False
    # Заглушки, чтобы код не падал при импорте, но функциональность будет отсутствовать
    def skeletonize(img): raise ImportError("skimage.morphology.skeletonize not available")
    def approximate_polygon(coords, tolerance): raise ImportError("skimage.measure.approximate_polygon not available")
    def find_contours(img, level): raise ImportError("skimage.measure.find_contours not available")
    def rgb2lab(img): raise ImportError("skimage.color.rgb2lab not available")


# Можно использовать distance_transform_edt из scipy, если skimage.morphology не содержит его
try:
    from scipy.ndimage import distance_transform_edt
    scipy_available_curve = True
except ImportError:
    print("ПРЕДУПРЕЖДЕНИЕ (curve_stroke_generator): SciPy не найдена. Distance Transform может быть ограничен.")
    scipy_available_curve = False
    def distance_transform_edt(img): raise ImportError("scipy.ndimage.distance_transform_edt not available")


import traceback
import json
from collections import OrderedDict
import datetime # Для generation_date

# Вспомогательные функции из skeleton_stroke_visualizer.py, которые могут понадобиться:
# get_setting, calculate_lightness, find_closest_palette_color_rgb, alpha_blend, sort_strokes_nearest_neighbor (если будем сортировать кривые)
# Их можно либо скопировать, либо импортировать из общего модуля утилит, если такой будет создан.
# Пока для простоты предположим, что они будут здесь или мы их добавим по мере необходимости.

def get_setting(settings_dict, key, default_value):
    value = settings_dict.get(key, default_value)
    # Простая реализация, можно расширить как в skeleton_stroke_visualizer
    try:
        if isinstance(default_value, int): return int(value)
        if isinstance(default_value, float): return float(value)
        if isinstance(default_value, (list, tuple)) and isinstance(value, (list, tuple)):
             return tuple(map(type(default_value[0]) if default_value else int, value)) # Попытка сохранить тип элементов
        if isinstance(default_value, str): return str(value)
        if isinstance(default_value, bool): return bool(value)
    except (ValueError, TypeError):
        print(f"Warning (curve_stroke_generator): Неверное значение для '{key}': {value}. Используется: {default_value}")
        return default_value
    return value

def calculate_lightness_curve(rgb_tuple):
    if not skimage_available_curve: return 50 # Нейтральное значение
    try:
        if not isinstance(rgb_tuple, (list, tuple)) or len(rgb_tuple) != 3: return 50
        rgb_normalized = np.array(rgb_tuple).reshape(1, 1, 3) / 255.0
        lab = rgb2lab(rgb_normalized); return lab[0, 0, 0]
    except Exception: return 50

def find_closest_palette_color_rgb_curve(target_bgr_tuple, palette_bgr_list):
    if not palette_bgr_list: return target_bgr_tuple
    target_bgr_np = np.array(target_bgr_tuple, dtype=np.float64)
    palette_np = np.array(palette_bgr_list, dtype=np.float64)
    dist_sq = np.sum((palette_np - target_bgr_np) ** 2, axis=1)
    min_idx = np.argmin(dist_sq)
    return tuple(map(int, palette_np[min_idx]))


def alpha_blend_curve(foreground_bgra, background_bgr):
    if foreground_bgra is None or background_bgr is None: return background_bgr
    if foreground_bgra.shape[2] != 4: return background_bgr # Ожидаем BGRA
    if foreground_bgra.shape[:2] != background_bgr.shape[:2]:
        # print(f"Warning (curve_stroke_generator): Размеры слоев не совпадают! FG: {foreground_bgra.shape}, BG: {background_bgr.shape}. Попытка resize.")
        try: foreground_bgra = cv2.resize(foreground_bgra, (background_bgr.shape[1], background_bgr.shape[0]))
        except: return background_bgr # Если resize не удался

    fore_bgr = foreground_bgra[:, :, :3].astype(np.float32)
    fore_alpha = foreground_bgra[:, :, 3].astype(np.float32) / 255.0
    alpha_3channel = cv2.merge([fore_alpha, fore_alpha, fore_alpha])
    blended_bgr = (fore_bgr * alpha_3channel) + (background_bgr.astype(np.float32) * (1.0 - alpha_3channel))
    return np.clip(blended_bgr, 0, 255).astype(np.uint8)

def draw_path_as_brush_stroke(canvas_bgra, path_points_px, brush_width_px, color_bgra, line_type=cv2.LINE_AA):
    """
    Рисует путь как мазок кисти, используя перекрывающиеся круги и линии.
    :param canvas_bgra: Холст BGRA для рисования.
    :param path_points_px: Список пиксельных точек пути (N, 2) или (N, 1, 2).
    :param brush_width_px: Ширина кисти в пикселях.
    :param color_bgra: Цвет мазка в формате BGRA (кортеж).
    :param line_type: Тип линии для OpenCV.
    """
    print(f"  [DRAW_PATH] Called. Brush Width: {brush_width_px}px. Path points: {len(path_points_px) if path_points_px is not None else 'None'}. Color Alpha: {color_bgra[3] if len(color_bgra)==4 else 'N/A'}")
    if path_points_px is None or len(path_points_px) < 1 or brush_width_px <= 0:
        return

    # Убедимся, что path_points_px это NumPy массив формы (N, 1, 2) для cv2.polylines
    # и (N, 2) для итерации по точкам
    path_np = np.array(path_points_px, dtype=np.int32)
    if path_np.ndim == 2: # Если (N, 2)
        path_for_polylines = path_np.reshape((-1, 1, 2))
    elif path_np.ndim == 3 and path_np.shape[1] == 1 and path_np.shape[2] == 2: # Если (N, 1, 2)
        path_for_polylines = path_np
        path_np = path_np.squeeze(axis=1) # Убираем лишнее измерение для итерации
    else:
        print(f"Warning (draw_path_as_brush_stroke): Некорректный формат path_points_px: {path_points_px.shape}")
        return

    radius = max(1, brush_width_px // 2)

    # 1. Рисуем линии между точками, чтобы заполнить промежутки
    if len(path_np) > 1:
        cv2.polylines(canvas_bgra, [path_for_polylines], isClosed=False,
                      color=color_bgra, thickness=brush_width_px, lineType=line_type)

    # 2. Рисуем круги в каждой точке, чтобы сгладить углы и концы
    #    Это особенно важно, если polylines использует cv2.CAP_BUTT для концов линий.
    #    Если polylines использует cv2.CAP_ROUND, этот шаг может быть менее критичен,
    #    но для гарантии скругленных концов добавим.
    for i in range(len(path_np)):
        center_point = tuple(path_np[i])
        cv2.circle(canvas_bgra, center_point, radius, color_bgra, -1, lineType=line_type)
# --- Основная функция генерации криволинейных мазков ---
def generate_curve_strokes_from_skeleton(palettized_image_path,
                                         config_palette_rgb, # Словарь {name: (R,G,B)}
                                         curve_settings):     # Словарь с настройками из UI/конфига
    log = []
    viz_image_path = None
    stroke_data_path = None
    # layer_paths = [] # Для слоев, если будем делать

    log.append("Запуск генерации криволинейных мазков по скелету...")

    if not skimage_available_curve:
        log.append("ОШИБКА: scikit-image (morphology, measure) не доступна. Генерация кривых мазков невозможна.")
        return None, None, "\n".join(log)

    try:
        # --- 1. Загрузка и проверка настроек ---
        if not palettized_image_path or not os.path.exists(palettized_image_path):
            log.append(f"Ошибка: Паллетизированное изображение не найдено: {palettized_image_path}")
            return None, None, "\n".join(log)
        if not config_palette_rgb:
            log.append("Ошибка: Палитра RGB не передана.")
            return None, None, "\n".join(log)
        if not curve_settings:
            log.append("Ошибка: Настройки для кривых мазков не переданы.")
            return None, None, "\n".join(log)

        # Получение настроек (используем get_setting с дефолтами на всякий случай)
        target_canvas_width_cm = get_setting(curve_settings, "target_canvas_width_cm", 15.0)
        target_canvas_height_cm = get_setting(curve_settings, "target_canvas_height_cm", 20.0)
        output_dpi = get_setting(curve_settings, "output_dpi", 150)
        brush_width_mm = get_setting(curve_settings, "brush_width_mm", 2.0)
        simplify_tol_px = get_setting(curve_settings, "simplification_tolerance_px", 1.5)
        min_curve_len_px = get_setting(curve_settings, "min_curve_length_px", 20)
        min_curve_len_mm_setting = get_setting(curve_settings, "min_curve_length_mm", 5.0)
        stroke_alpha_percent = get_setting(curve_settings, "stroke_alpha_percent", 70.0)
        paint_order_mode = get_setting(curve_settings, "paint_order", 'DarkToLight')
        wet_effect_blur_sigma = get_setting(curve_settings, "wet_effect_blur_sigma", 0.0)
        canvas_color_rgb = get_setting(curve_settings, "canvas_color", (255, 255, 255)) # Ожидаем RGB
        output_dir = get_setting(curve_settings, "output_dir", "out_curves") # Отдельная папка для вывода
        debug_fixed_brush_width_px = 20 # Поставьте здесь заведомо большое значение
        wide_brush_mm_setting = get_setting(curve_settings, "wide_brush_width_mm", 5.0)
        thin_brush_mm_setting = get_setting(curve_settings, "thin_brush_width_mm", 1.5)
        # thickness_factor_setting = get_setting(curve_settings, "thickness_threshold_factor", 1.0)

        # !! ВРЕМЕННО: Для отладки рисования, используем ШИРОКУЮ кисть всегда !!
        # Позже здесь будет логика выбора кисти на основе анализа толщины
        current_brush_width_mm = wide_brush_mm_setting # Используем ширину широкой кисти
        print(f"    ОТЛАДКА: Используется фиксированная ширина кисти: {debug_fixed_brush_width_px}px")
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(palettized_image_path))[0]

        log.append(f"Целевой размер холста: {target_canvas_width_cm}x{target_canvas_height_cm} см @ {output_dpi} DPI")
        # Удалим старый лог для brush_width_mm и min_curve_len_px, так как они будут рассчитаны позже
        log.append(f"Допуск упрощения: {simplify_tol_px} px.")
        log.append(f"Прозрачность: {stroke_alpha_percent}%, Порядок: {paint_order_mode}, Размытие: {wet_effect_blur_sigma}")

        stroke_alpha_val = max(0.0, min(1.0, stroke_alpha_percent / 100.0))
        alpha_int_cv = int(stroke_alpha_val * 255)

        # --- 2. Загрузка и предварительная обработка изображения ---
        img_bgr_orig = cv2.imread(palettized_image_path, cv2.IMREAD_COLOR)
        if img_bgr_orig is None:
            raise FileNotFoundError(f"Не удалось загрузить BGR изображение: {palettized_image_path}")

        orig_h, orig_w = img_bgr_orig.shape[:2]

        # Очистка цветов до палитры (важно, если паллетизатор оставил артефакты)
        palette_rgb_tuples = list(config_palette_rgb.values())
        palette_bgr_list_for_cleaning = [tuple(reversed(c)) for c in palette_rgb_tuples]
        img_bgr_cleaned = img_bgr_orig.copy() # Начнем с копии
        # ... (логика очистки цветов, аналогичная skeleton_stroke_visualizer, если нужна) ...
        # Сейчас пропустим детальную очистку, предполагая, что паллетизированное изображение чистое
        unique_colors_in_image = [tuple(c) for c in np.unique(img_bgr_cleaned.reshape(-1, 3), axis=0)]
        for bgr_color_img in unique_colors_in_image:
            if bgr_color_img not in palette_bgr_list_for_cleaning:
                closest_bgr = find_closest_palette_color_rgb_curve(bgr_color_img, palette_bgr_list_for_cleaning)
                img_bgr_cleaned[np.all(img_bgr_cleaned == bgr_color_img, axis=-1)] = closest_bgr
        log.append("Очистка цветов изображения (упрощенная) завершена.")


        # Масштабирование
        cm_to_inch = 1 / 2.54
        target_w_px_calc = int(target_canvas_width_cm * cm_to_inch * output_dpi)
        target_h_px_calc = int(target_canvas_height_cm * cm_to_inch * output_dpi)
        scale = min(target_w_px_calc / orig_w, target_h_px_calc / orig_h)
        out_w, out_h = int(orig_w * scale), int(orig_h * scale)
        if out_w <= 0 or out_h <= 0: raise ValueError(f"Некорректный размер после масштабирования: {out_w}x{out_h}")
        img_bgr_scaled = cv2.resize(img_bgr_cleaned, (out_w, out_h), interpolation=cv2.INTER_NEAREST)
        current_height, current_width = img_bgr_scaled.shape[:2]
        log.append(f"Изображение отмасштабировано до: {current_width}x{current_height} px")

        # Расчет pixels_per_mm и ширины кисти в пикселях
        canvas_width_mm_actual = current_width / (output_dpi * cm_to_inch) * 10.0 # Примерный
        canvas_height_mm_actual = current_height / (output_dpi * cm_to_inch) * 10.0 # Примерный
        # Более точный pixels_per_mm, если известны целевые размеры в мм
        if target_canvas_width_cm > 0 :
            pixels_per_mm = current_width / (target_canvas_width_cm * 10.0)
        elif target_canvas_height_cm > 0:
            pixels_per_mm = current_height / (target_canvas_height_cm * 10.0)
        else: # fallback
            pixels_per_mm = (output_dpi * cm_to_inch) / 10.0

        brush_width_px = max(1, int(round(brush_width_mm * pixels_per_mm)))
        wide_brush_px_calculated = max(1, int(round(wide_brush_mm_setting * pixels_per_mm)))
        thin_brush_px_calculated = max(1, int(round(thin_brush_mm_setting * pixels_per_mm)))
        # wide_brush_threshold_px_calculated = wide_brush_px_calculated * thickness_factor_setting # Позже для выбора кисти
        min_curve_len_px_calculated = max(1, int(round(min_curve_len_mm_setting * pixels_per_mm)))
        log.append(f"Широкая кисть: {wide_brush_px_calculated} px ({wide_brush_mm_setting} mm). Тонкая кисть: {thin_brush_px_calculated} px ({thin_brush_mm_setting} mm).")
        log.append(f"Мин. длина кривой для обработки: {min_curve_len_px_calculated} px ({min_curve_len_mm_setting} mm)")
        # --- 3. Определение порядка цветов ---
        # (Аналогично skeleton_stroke_visualizer, но используем calculate_lightness_curve)
        unique_colors_bgr = [tuple(map(int, c)) for c in np.unique(img_bgr_scaled.reshape(-1, 3), axis=0)]
        color_data = []
        reverse_palette_map_rgb = {v: k for k, v in config_palette_rgb.items()} # (R,G,B) -> name
        canvas_color_bgr_int = tuple(reversed(canvas_color_rgb)) # BGR для сравнения

        for bgr_val in unique_colors_bgr:
            if bgr_val == canvas_color_bgr_int: continue
            rgb_val = tuple(reversed(bgr_val))
            name = reverse_palette_map_rgb.get(rgb_val, f"RGB{rgb_val}")
            lightness = calculate_lightness_curve(rgb_val)
            mask_for_area = cv2.inRange(img_bgr_scaled, np.array(bgr_val, np.uint8), np.array(bgr_val, np.uint8))
            area = cv2.countNonZero(mask_for_area)
            color_data.append({'bgr': bgr_val, 'rgb': rgb_val, 'name': name, 'lightness': lightness, 'total_area': area})

        if paint_order_mode == 'DarkToLight': color_data.sort(key=lambda x: x['lightness'])
        elif paint_order_mode == 'LightToDark': color_data.sort(key=lambda x: x['lightness'], reverse=True)
        # ... (другие варианты сортировки) ...
        else: random.shuffle(color_data) # AsIs or Random
        log.append(f"Порядок обработки цветов: {[cd['name'] for cd in color_data]}")
        color_paint_order_names_json = [cd['name'] for cd in color_data]


        # --- 4. Генерация мазков для каждого цвета ---
        all_curve_strokes_by_color = OrderedDict() # Для JSON
        # Создаем фон для композитного изображения
        # canvas_color_rgb уже (R,G,B)
        composite_image_bgra = np.full((current_height, current_width, 4), (*canvas_color_rgb, 255), dtype=np.uint8)
        # Конвертируем в BGR для alpha_blend, если он ожидает BGR фон
        composite_image_bgr = cv2.cvtColor(composite_image_bgra, cv2.COLOR_BGRA2BGR)


        for color_info in color_data:
            color_name = color_info['name']
            color_name_safe_prefix = color_name.replace(' ','_')[:5] # для stroke_id
            bgr_color_tuple = color_info['bgr']
            log.append(f"  Обработка цвета '{color_name}' BGR: {bgr_color_tuple}")
            all_curve_strokes_by_color[color_name] = []

            # Создание бинарной маски для текущего цвета
            color_mask = cv2.inRange(img_bgr_scaled, np.array(bgr_color_tuple, dtype=np.uint8), np.array(bgr_color_tuple, dtype=np.uint8))

            if cv2.countNonZero(color_mask) == 0:
                log.append(f"    Нет пикселей для цвета '{color_name}'. Пропуск.")
                continue

            # Скелетизация (результат бинарный, 0 или 255, если из CV, или True/False из skimage)
            # skeletonize из skimage ожидает бинарный вход (True/False)
            skeleton_img_bool = skeletonize(color_mask > 0)
            skeleton_img_u8 = (skeleton_img_bool.astype(np.uint8)) * 255 # Конвертируем в 0/255 для cv2

            # Находим контуры на скелете (каждый контур - потенциальная кривая)
            # skimage.measure.find_contours работает с бинарным изображением, где объект = True
            # contours_sk = find_contours(skeleton_img_bool, 0.5) # 0.5 - уровень для поиска контуров
            # Альтернатива с OpenCV, если find_contours из skimage не подходит
            contours_sk, _ = cv2.findContours(skeleton_img_u8, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE) # CHAIN_APPROX_NONE чтобы получить все точки

            log.append(f"    Найдено {len(contours_sk)} сегментов скелета для '{color_name}'.")

            # Временный слой для рисования мазков текущего цвета
            current_color_layer_bgra = np.zeros((current_height, current_width, 4), dtype=np.uint8)

            stroke_color_counter = 0
            for i, contour_path_px in enumerate(contours_sk):
                # contour_path_px из cv2.findContours это [[x,y]], [[x,y]], ...
                # Преобразуем в формат (N, 2) для approximate_polygon
                if len(contour_path_px) < 2 : continue # Нужны хотя бы 2 точки для линии

                # Длина кривой в пикселях (грубая оценка по периметру контура)
                curve_len_approx_px = cv2.arcLength(contour_path_px, closed=False)
                if curve_len_approx_px < min_curve_len_px:
                    # log.append(f"      Кривая {i+1} слишком короткая ({curve_len_approx_px:.1f}px), пропускаем.")
                    continue

                # Упрощение пути (кривой)
                # approximate_polygon из skimage ожидает (N,2) массив координат
                # contour_path_px.squeeze() уберет лишние измерения, если они есть
                simplified_path_px = approximate_polygon(contour_path_px.squeeze(), tolerance=simplify_tol_px)

                if len(simplified_path_px) < 2: # После упрощения нужна хотя бы линия
                    # log.append(f"      Кривая {i+1} после упрощения имеет < 2 точек, пропускаем.")
                    continue
                current_brush_width_for_draw_px = wide_brush_px_calculated # Используем ранее рассчитанную ширину широкой кисти
                current_brush_width_for_json_mm = wide_brush_mm_setting # Для записи в JSON
                # Конвертация точек пути в мм
                path_points_mm = []
                for pt_px in simplified_path_px:
                    # pt_px это [x, y] или (x,y)
                    x_mm = round(pt_px[0] / pixels_per_mm, 2)
                    y_mm = round(pt_px[1] / pixels_per_mm, 2)
                    path_points_mm.append([x_mm, y_mm])

                stroke_color_counter += 1
                # Добавляем мазок в JSON данные
                stroke_info_json = {
                    "stroke_id": f"{color_name_safe_prefix}_curve_{stroke_color_counter:03d}",
                    "path_mm": path_points_mm,
                    "width_mm": round(current_brush_width_for_json_mm, 2), # Ширина использованной кисти
                    "brush_type": "curve", # Новый тип кисти
                    # "pressure_factor": 1.0, # Опционально для кривых
                    # "speed_factor": 1.0     # Опционально для кривых
                }
                all_curve_strokes_by_color[color_name].append(stroke_info_json)
                
                # Визуализация этого мазка (кривой) на слое текущего цвета
                # cv2.polylines ожидает список контуров, каждый из которых - массив точек (N,1,2) int32
                path_to_draw_cv = simplified_path_px.reshape((-1, 1, 2)).astype(np.int32)
                # Цвет для рисования BGRA
                print(f"    Вызов draw_path_as_brush_stroke: brush_width_px={current_brush_width_for_draw_px}, num_points={len(simplified_path_px)}, color_name='{color_name}'")
                if len(simplified_path_px) > 0:
                     print(f"      Пример точек пути (px): {simplified_path_px[:min(3, len(simplified_path_px))]}")
                draw_color_bgra = (*bgr_color_tuple, alpha_int_cv)
                draw_path_as_brush_stroke(current_color_layer_bgra,
                                          simplified_path_px,
                                          current_brush_width_for_draw_px, # Передаем пиксельную ширину
                                          draw_color_bgra)
                test_brush_width_mm_for_drawing = get_setting(curve_settings, "wide_brush_width_mm", 5.0) # Или thin_brush_width_mm

                # pixels_per_mm уже рассчитан
                current_brush_width_px = max(1, int(round(test_brush_width_mm_for_drawing * pixels_per_mm)))
                log.append(f"Для рисования (тест) используется ширина кисти: {current_brush_width_px} px ({test_brush_width_mm_for_drawing} mm)")
                draw_path_as_brush_stroke(current_color_layer_bgra,
                                          simplified_path_px, # Это уже (N,2) массив после approximate_polygon
                                          current_brush_width_px,
                                          draw_color_bgra)

            log.append(f"    Для '{color_name}' добавлено {len(all_curve_strokes_by_color[color_name])} кривых мазков.")

            # Применение эффекта "по сырому", если есть
            if wet_effect_blur_sigma > 0 and np.any(current_color_layer_bgra[:,:,3] > 0): # Если на слое что-то нарисовано
                log.append(f"    Применение Wet-on-Wet Blur к слою '{color_name}' (Sigma={wet_effect_blur_sigma})")
                ksize = int(wet_effect_blur_sigma * 6) + 1; ksize += (ksize % 2 == 0) # Ядро должно быть нечетным
                try:
                    bgr_channels = current_color_layer_bgra[:, :, :3]
                    alpha_channel = current_color_layer_bgra[:, :, 3]
                    bgr_blurred = cv2.GaussianBlur(bgr_channels, (ksize, ksize), wet_effect_blur_sigma)
                    current_color_layer_bgra = cv2.merge([bgr_blurred, alpha_channel])
                except Exception as e_blur:
                    log.append(f"    Предупреждение: Ошибка размытия слоя '{color_name}': {e_blur}")

            # Наложение слоя текущего цвета на общий композит
            composite_image_bgr = alpha_blend_curve(current_color_layer_bgra, composite_image_bgr)


        # --- 5. Сохранение результатов ---
        params_str_curve = f"_w{target_canvas_width_cm:.0f}h{target_canvas_height_cm:.0f}_dpi{output_dpi}_bw{brush_width_mm:.1f}_simp{simplify_tol_px:.1f}_minL{min_curve_len_px}"
        viz_filename = f"{base_name}_curve_composite{params_str_curve}.png"
        viz_image_path = os.path.join(output_dir, viz_filename)
        log.append(f"Сохранение композитного изображения (кривые): {viz_image_path}")
        cv2.imwrite(viz_image_path, composite_image_bgr)

        # Формирование и сохранение JSON
        output_json_data = {
            "metadata": {
                "description": f"Curve stroke plan generated from {os.path.basename(palettized_image_path)}",
                "source_file": os.path.basename(palettized_image_path),
                "generation_date": datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
                "canvas_width_mm": round(current_width / pixels_per_mm, 2), # Фактический размер
                "canvas_height_mm": round(current_height / pixels_per_mm, 2),
                "color_paint_order": color_paint_order_names_json,
                "estimated_duration_s": -1, # Заглушка
                "generator_version": "curve_stroke_v1.1", # Пример
                "units": "mm", "origin": "top-left", "x_direction": "right", "y_direction": "down",
                "generation_params": curve_settings, # Сохраняем все переданные настройки
                "generation_method": "curve_skeleton"
            },
            "strokes_by_color": all_curve_strokes_by_color # Уже OrderedDict
        }
        stroke_data_filename = f"{base_name}_curve_data{params_str_curve}.json"
        stroke_data_path = os.path.join(output_dir, stroke_data_filename)
        log.append(f"Сохранение данных о кривых мазках: {stroke_data_path}")
        with open(stroke_data_path, 'w', encoding='utf-8') as f:
            json.dump(output_json_data, f, indent=2, ensure_ascii=False)

        log.append("Генерация криволинейных мазков завершена.")

    except ImportError as e:
        log.append(f"Критическая ошибка импорта в curve_stroke_generator: {e}. Убедитесь, что все зависимости установлены.")
        log.append(traceback.format_exc())
        return None, None, "\n".join(log)
    except FileNotFoundError as e:
        log.append(f"Ошибка файла: {e}")
        log.append(traceback.format_exc())
        return None, None, "\n".join(log)
    except ValueError as e:
        log.append(f"Ошибка значения параметра: {e}")
        log.append(traceback.format_exc())
        return None, None, "\n".join(log)
    except Exception as e:
        log.append(f"Непредвиденная ошибка генерации кривых мазков: {e}")
        log.append(traceback.format_exc())
        return None, None, "\n".join(log)

    return viz_image_path, stroke_data_path, "\n".join(log)


# --- Тестовый блок для curve_stroke_generator.py ---
if __name__ == '__main__':
    print("Запуск curve_stroke_generator.py напрямую (тестовый режим)...")

    # Создаем dummy_palettized.png, если его нет (для тестов)
    dummy_image_path = "dummy_palettized_curves.png"
    if not os.path.exists(dummy_image_path):
        print(f"Создание заглушки изображения: {dummy_image_path}")
        dummy_img_data = np.full((200, 300, 3), (255,255,255), dtype=np.uint8) # Белый фон
        # Добавим цвета из потенциальной палитры
        cv2.line(dummy_img_data, (20, 20), (150, 50), (0,0,255), 15) # Красная линия (BGR)
        cv2.ellipse(dummy_img_data, (200,100), (70,30), 0, 0, 360, (0,128,0), -1) # Зеленый эллипс (BGR)
        cv2.rectangle(dummy_img_data, (30, 120), (100, 180), (255,0,0), -1) # Синий прямоугольник (BGR)
        cv2.imwrite(dummy_image_path, dummy_img_data)

    test_palette_rgb_curves = {
        "Red": [255, 0, 0],
        "Green": [0, 128, 0],
        "Blue": [0, 0, 255],
        "White": [255, 255, 255]
    }
    test_curve_settings = {
        "target_canvas_width_cm": 10.0,
        "target_canvas_height_cm": 7.0,
        "output_dpi": 100, # Поменьше для скорости теста
        "brush_width_mm": 1.5,
        "simplification_tolerance_px": 1.5,
        "min_curve_length_px": 10,
        "stroke_alpha_percent": 80.0,
        "paint_order": 'AreaLargeToSmall',
        "wet_effect_blur_sigma": 0.3,
        "canvas_color": [230, 230, 230], # Светло-серый фон
        "output_dir": "out_test_curves"
    }

    print(f"Тестирование с изображением: {dummy_image_path}")
    viz_path, data_path, log_out = generate_curve_strokes_from_skeleton(
        dummy_image_path,
        test_palette_rgb_curves,
        test_curve_settings
    )

    print("\n--- Результаты Теста (Кривые Мазки) ---")
    print(log_out)
    if viz_path: print(f"Композитное изображение: {viz_path}")
    if data_path: print(f"JSON данные: {data_path}")
    print("--- Тест Завершен ---")