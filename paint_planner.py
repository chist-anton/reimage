import os
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont
import cv2
import traceback

# Вспомогательная функция для безопасного получения настроек
def get_planner_setting(settings_dict, key, default_value):
    value = settings_dict.get(key, default_value)
    # Попытка преобразования в нужный тип (простая проверка)
    try:
        if isinstance(default_value, int): return int(value)
        if isinstance(default_value, float): return float(value)
        if isinstance(default_value, (list, tuple)) and len(default_value) > 0:
             # Попытка преобразовать в кортеж чисел
             return tuple(map(int, value))
    except (ValueError, TypeError):
        print(f"Warning: Неверное значение для '{key}': {value}. Используется значение по умолчанию: {default_value}")
        return default_value
    return value # Возвращаем как есть, если тип не базовый

def create_paint_plan(palettized_image_path,
                     config_palette_rgb, # Передаем палитру из основного модуля
                     planner_settings):   # Передаем словарь с настройками
    """
    Создает визуальный план раскрашивания на основе паллетизированного изображения
    и словаря настроек.
    Возвращает:
    1. Путь к PNG плану (или None).
    2. Текстовое резюме (или None).
    3. Лог планировщика (строка).
    """
    plan_log = []; plan_image_path = None; plan_summary = None

    # --- Обработка ошибок на входе ---
    if not palettized_image_path or not os.path.exists(palettized_image_path):
        plan_log.append(f"Ошибка: Паллетизированное изображение не найдено: {palettized_image_path}"); return None, None, "\n".join(plan_log)
    if not config_palette_rgb:
        plan_log.append("Ошибка: Словарь палитры (config_palette_rgb) не передан."); return None, None, "\n".join(plan_log)
    if not planner_settings:
        plan_log.append("Ошибка: Словарь настроек планировщика (planner_settings) не передан."); return None, None, "\n".join(plan_log)

    plan_log.append("Запуск создания плана раскрашивания...")

    # --- Получение настроек из словаря planner_settings ---
    try:
        canvas_width_cm = get_planner_setting(planner_settings, "canvas_width_cm", 15.0)
        brush_width_mm = get_planner_setting(planner_settings, "brush_width_mm", 5.0)
        plan_bg_color = get_planner_setting(planner_settings, "plan_background_color", (255, 255, 255))
        contour_color = get_planner_setting(planner_settings, "contour_color", (0, 0, 0))
        text_color = get_planner_setting(planner_settings, "text_color", (50, 50, 50))
        ignore_area_px = get_planner_setting(planner_settings, "ignore_area_threshold_px", 4)
        line_factor = get_planner_setting(planner_settings, "line_thinness_factor", 1.5)
        contour_thickness = get_planner_setting(planner_settings, "contour_thickness", 1)
        font_scale_factor = get_planner_setting(planner_settings, "font_scale_factor", 1.0) # Множитель для базового размера шрифта
        output_dir = get_planner_setting(planner_settings, "output_dir", "out") # Нужен output_dir

        if canvas_width_cm <= 0: raise ValueError("Ширина холста должна быть > 0")
        if brush_width_mm <= 0: raise ValueError("Ширина кисти должна быть > 0")

        plan_log.append(f"Настройки плана: Шир.холста={canvas_width_cm}см, Шир.кисти={brush_width_mm}мм, "
                        f"Порог игнор.={ignore_area_px}px, Фактор линии={line_factor}, "
                        f"Толщина контура={contour_thickness}, Масштаб шрифта={font_scale_factor}")

    except Exception as e:
        plan_log.append(f"Ошибка в настройках планировщика: {e}"); return None, None, "\n".join(plan_log)

    # --- Основная логика создания плана ---
    try:
        plan_log.append(f"Загрузка изображения: {palettized_image_path}")
        img_pil = Image.open(palettized_image_path).convert('RGB')
        img_width_px, img_height_px = img_pil.size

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

        color_stats = {}
        # Используем переданную палитру для обратного поиска имени
        palette_rgb_map = {v: k for k, v in config_palette_rgb.items()}

        font = cv2.FONT_HERSHEY_SIMPLEX
        # Адаптивный базовый размер + множитель из настроек
        base_font_scale = max(0.4, min(0.8, img_width_px / 1500))
        font_scale = base_font_scale * font_scale_factor
        font_thickness = 1 # Можно сделать настраиваемым тоже, если нужно

        # --- Цикл по цветам и контурам ---
        for rgb_color in unique_colors_rgb:
            if rgb_color == tuple(plan_bg_color): continue # Сравнение с кортежем
            color_name = palette_rgb_map.get(rgb_color, f"RGB({rgb_color[0]},{rgb_color[1]},{rgb_color[2]})")
            plan_log.append(f"\nОбработка цвета: {color_name} {rgb_color}")
            color_stats[color_name] = {'fill': 0, 'line': 0, 'dot': 0, 'ignored': 0}
            mask = cv2.inRange(img_rgb_np, np.array(rgb_color), np.array(rgb_color))
            contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            plan_log.append(f"  Найдено контуров: {len(contours)}")

            for i, contour in enumerate(contours):
                area_px = cv2.contourArea(contour)
                if area_px < ignore_area_px: color_stats[color_name]['ignored'] += 1; continue

                # Используем толщину контура из настроек
                cv2.drawContours(plan_image_cv, [contour], -1, tuple(reversed(contour_color)), contour_thickness) # BGR color

                strategy = 'Fill'; x, y, w, h = cv2.boundingRect(contour)
                if area_px < dot_area_threshold_px: strategy = 'Dot'; color_stats[color_name]['dot'] += 1
                elif min(w, h) < line_thinness_threshold_px: strategy = 'Line'; color_stats[color_name]['line'] += 1
                else: color_stats[color_name]['fill'] += 1

                try:
                    M = cv2.moments(contour); cX, cY = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])) if M["m00"] != 0 else (x + w // 2, y + h // 2)
                    indicator_text = strategy[0]; (text_w, text_h), _ = cv2.getTextSize(indicator_text, font, font_scale, font_thickness)
                    text_x = max(0, min(img_width_px - text_w, cX - text_w // 2)); text_y = max(text_h, min(img_height_px - text_h//2, cY + text_h // 2))
                    cv2.putText(plan_image_cv, indicator_text, (text_x, text_y), font, font_scale, tuple(reversed(text_color)), font_thickness, lineType=cv2.LINE_AA) # BGR color
                except Exception as e: plan_log.append(f"  Предупреждение: Не удалось обработать контур {i} цвета {color_name}: {e}")

        # --- Генерация резюме ---
        summary_lines = [f"План раскрашивания для: {os.path.basename(palettized_image_path)}", f"Размер холста (расчетный): {canvas_width_cm:.1f} см x {canvas_height_cm:.1f} см", f"Ширина кисти: {brush_width_mm} мм", "="*20 ]
        for name, stats in color_stats.items():
            if stats['fill'] + stats['line'] + stats['dot'] > 0:
                summary_lines.append(f"Цвет: {name}")
                if stats['fill'] > 0: summary_lines.append(f"  - Заливка (F): {stats['fill']}")
                if stats['line'] > 0: summary_lines.append(f"  - Линия   (L): {stats['line']}")
                if stats['dot'] > 0:  summary_lines.append(f"  - Точка   (D): {stats['dot']}")
            if stats['ignored'] > 0: summary_lines.append(f"  (Проигнорировано мелких областей: {stats['ignored']})")
        plan_summary = "\n".join(summary_lines); plan_log.append("\n--- Резюме ---"); plan_log.extend(summary_lines)

        # --- Сохранение плана ---
        os.makedirs(output_dir, exist_ok=True) # Используем output_dir из настроек
        base_name_plan = os.path.splitext(os.path.basename(palettized_image_path))[0]
        # Добавим параметры плана в имя файла для уникальности
        plan_params_str = f"_cw{canvas_width_cm:.0f}_bw{brush_width_mm:.0f}_ign{ignore_area_px}_lf{line_factor:.1f}_ct{contour_thickness}_fs{font_scale_factor:.1f}"
        plan_image_filename = f"{base_name_plan}_paint_plan{plan_params_str}.png"
        plan_text_filename = f"{base_name_plan}_paint_plan{plan_params_str}.txt"

        plan_image_save_path = os.path.join(output_dir, plan_image_filename); plan_text_save_path = os.path.join(output_dir, plan_text_filename)
        final_plan_image_rgb = cv2.cvtColor(plan_image_cv, cv2.COLOR_BGR2RGB)
        Image.fromarray(final_plan_image_rgb).save(plan_image_save_path)
        with open(plan_text_save_path, 'w', encoding='utf-8') as f: f.write(plan_summary)
        plan_log.append(f"\nВизуальный план сохранен: {plan_image_save_path}"); plan_log.append(f"Текстовый план сохранен: {plan_text_save_path}")
        plan_image_path = plan_image_save_path

        return plan_image_path, plan_summary, "\n".join(plan_log)

    except FileNotFoundError: plan_log.append(f"Ошибка: Не найден файл '{palettized_image_path}'."); return None, None, "\n".join(plan_log)
    except ImportError: plan_log.append("Ошибка: OpenCV не найден."); return None, None, "\n".join(plan_log)
    except Exception as e: plan_log.append(f"Ошибка при создании плана: {e}"); plan_log.append(traceback.format_exc()); return None, None, "\n".join(plan_log)