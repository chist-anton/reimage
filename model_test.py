import google.generativeai as genai
import os

# ВАЖНО: Никогда не храните API ключи прямо в коде для реальных приложений!
# Используйте переменные окружения или другие безопасные методы.
# Для этого примера, ключ используется напрямую, как вы указали.
API_KEY = "AIzaSyBKnuLz07F068dCzoV9LuPu2czvGyseq1oa" # ВАШ КЛЮЧ

# --- Конфигурация ---
try:
    genai.configure(api_key=API_KEY)
except Exception as e:
    print(f"Ошибка конфигурации API ключа: {e}")
    print("Пожалуйста, убедитесь, что у вас установлен пакет google-generativeai (`pip install google-generativeai`)")
    print("и что ваш API ключ действителен и имеет необходимые разрешения.")
    exit()

# --- Выбор модели ---
# Модель "gemini-2.5-pro-preview-05-06" не является стандартным названием на момент создания скрипта.
# Используем "gemini-1.5-pro-latest" как одну из наиболее продвинутых и доступных моделей.
# Если у вас есть доступ к конкретной preview-версии, можете указать ее.
MODEL_NAME = "gemini-2.0-flash"
# Альтернативы:
# MODEL_NAME = "gemini-1.5-flash-latest" # Более быстрая и экономичная модель
#MODEL_NAME = "gemini-2.5-pro-preview-05-06" 
generation_config = {
  "temperature": 0.7,       # Контролирует случайность вывода. Выше = более креативно, ниже = более детерминировано.
  "top_p": 0.95,            # Ядерная выборка.
  "top_k": 0,               # Top-k выборка.
  "max_output_tokens": 8192,# Максимальное количество токенов в ответе.
}

safety_settings = [
  {
    "category": "HARM_CATEGORY_HARASSMENT",
    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
  },
  {
    "category": "HARM_CATEGORY_HATE_SPEECH",
    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
  },
  {
    "category": "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
  },
  {
    "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
    "threshold": "BLOCK_MEDIUM_AND_ABOVE"
  },
]

try:
    model = genai.GenerativeModel(model_name=MODEL_NAME,
                                  generation_config=generation_config,
                                  safety_settings=safety_settings)
    # Начинаем сессию чата с пустой историей
    # Вы можете добавить начальный системный промпт в history:
    # history=[
    #    {'role':'user', 'parts': ["Ты полезный ИИ ассистент."]},
    #    {'role':'model', 'parts': ["Хорошо, я буду полезным ИИ ассистентом."]}
    # ]
    chat = model.start_chat(history=[])
except Exception as e:
    print(f"Ошибка инициализации модели '{MODEL_NAME}': {e}")
    print("Возможные причины: неверное имя модели, проблемы с доступом к API, или API ключ не имеет прав на эту модель.")
    exit()

print(f"Начат диалог с моделью {MODEL_NAME}.")
print("Введите 'выход', 'стоп' или 'exit' для завершения.")
print("-" * 30)

while True:
    user_input = input("Вы: ")
    if user_input.lower() in ["выход", "стоп", "exit", "quit"]:
        print("Gemini: До свидания!")
        break

    if not user_input.strip():
        print("Gemini: Пожалуйста, введите сообщение.")
        continue

    try:
        # Отправляем сообщение и получаем ответ
        # Для получения ответа по частям (стриминг) используйте:
        # response = chat.send_message(user_input, stream=True)
        # for chunk in response:
        #     print(chunk.text, end="", flush=True)
        # print() # Новая строка после стриминга

        response = chat.send_message(user_input)
        print(f"Gemini: {response.text}")

    except Exception as e:
        print(f"Ошибка при отправке сообщения или получении ответа: {e}")
        # Дополнительная информация об ошибке, если доступна
        if hasattr(response, 'prompt_feedback') and response.prompt_feedback:
             print(f"Prompt feedback: {response.prompt_feedback}")
        if hasattr(response, 'candidates') and response.candidates:
             candidate = response.candidates[0]
             if candidate.finish_reason != 1: # 1 = FINISH_REASON_STOP
                 print(f"Завершено по причине: {candidate.finish_reason.name}")
             if candidate.safety_ratings:
                 print(f"Safety ratings: {candidate.safety_ratings}")
        # Можно добавить логику повторной попытки или более детальную обработку ошибок


print("-" * 30)
print("Диалог завершен.")

# Чтобы посмотреть историю диалога:
# print("\n--- История диалога ---")
# for message in chat.history:
# print(f"{message.role.capitalize()}: {message.parts[0].text}")