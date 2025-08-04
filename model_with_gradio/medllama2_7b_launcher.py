import os
import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM

# Название модели и локальная директория
model_name = "llSourcell/medllama2_7b"
local_dir = "../models/medllama2_7b"

# model_name = "AventIQ-AI/BioGPT-MedText"
# local_dir = "../models/BioGPT_MedText"

# Загрузка и сохранение модели (если еще не сохранена)
if not os.path.isdir(local_dir):
    print("🔽 Загружаем модель и токенизатор...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    # Убираем конфликтующие параметры генерации
    model.generation_config.temperature = None
    model.generation_config.top_p = None

    print(f"💾 Сохраняем в: {local_dir}")
    tokenizer.save_pretrained(local_dir)
    model.save_pretrained(local_dir)

# Загрузка локальной модели
print("📂 Загружаем модель из локального каталога...")
tokenizer = AutoTokenizer.from_pretrained(local_dir)
model = AutoModelForCausalLM.from_pretrained(local_dir)


# Форматирование prompt в стиле [INST] ... [/INST]
def format_prompt(prompt: str, as_instruction: bool = True) -> str:
    prompt = prompt.strip()
    return f"[INST] {prompt} [/INST]" if as_instruction else prompt


# Функция генерации текста
def generate_medical_response(user_prompt, use_instruction_format=True):
    prompt = format_prompt(user_prompt, use_instruction_format)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_length=1000,
            temperature=0.1,
            top_p=0.9,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(output[0], skip_special_tokens=True)


# Gradio интерфейс
demo = gr.Interface(
    fn=generate_medical_response,
    inputs=[
        gr.Textbox(lines=4, label="Введите медицинский запрос"),
        gr.Checkbox(label="Форматировать как инструкцию [INST]...[/INST]", value=True)
    ],
    outputs=gr.Textbox(label="Ответ модели (JSON)"),
    title=f"🧠 {model_name} | Медицинская LLM",
    description="Введите медицинский вопрос, например:\nList all symptoms of Hepatitis A without hepatic coma. Output only JSON, no extra text"
)

# Запуск интерфейса
demo.launch()
