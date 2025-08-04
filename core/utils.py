# utils.py
import re
import shutil
from pprint import pprint
from pathlib import Path

import fitz
import jsonschema
import json

from bson import ObjectId
from datetime import datetime

import pymupdf
import requests
from typing import List, Dict, Union, Optional, Any, Tuple, Callable, Literal, Generator
import os
import logging
from copy import deepcopy
from pykwalify.core import Core
from pykwalify.errors import SchemaError

# Разделитель для source для разных источников
import yaml

SOURCE_SEP = "/%/"


def create_local_logger(logger: Optional[logging.Logger] = None) -> logging.Logger:
    if logger is None:
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            logging.basicConfig(level=logging.INFO)
    return logger


def save_json(data: Union[List, Dict], filepath: str, logger: Optional[logging.Logger] = None) -> bool:
    """
    Сохраняет данные в JSON-файл.

    Args:
        data (Union[List, Dict]): Данные для сохранения (список или словарь).
        filepath (str): Путь к файлу для сохранения.
        logger (Optional[logging.Logger]): Логгер для записи ошибок. Если None, ошибки не логируются.

    Returns:
        bool: True, если сохранение прошло успешно, False в случае ошибки.
    """
    # Проверяем, существует ли директория, если нет — создаем
    directory = os.path.dirname(filepath)
    if directory and not os.path.exists(directory):
        try:
            os.makedirs(directory)
        except OSError as e:
            if logger:
                logger.error(f"❌ Не удалось создать директорию {directory}: {str(e)}")
            else:
                print(f"❌ Не удалось создать директорию {directory}: {str(e)}")
            return False

    try:
        with open(filepath, "w", encoding="utf-8") as fp:
            json.dump(data, fp, ensure_ascii=False, indent=4)
        if logger:
            logger.info(f"✅ Данные успешно сохранены в файл: {os.path.abspath(filepath)}")
        else:
            print(f"✅ Данные успешно сохранены в файл: {os.path.abspath(filepath)}")
        return True
    except json.JSONEncodeError as e:
        if logger:
            logger.error(f"❌ Ошибка кодирования JSON для файла {filepath}: {str(e)}")
        else:
            print(f"❌ Ошибка кодирования JSON для файла {filepath}: {str(e)}")
        return False
    except IOError as e:
        if logger:
            logger.error(f"❌ Ошибка записи в файл {filepath}: {str(e)}")
        else:
            print(f"❌ Ошибка записи в файл {filepath}: {str(e)}")
        return False


def load_json(filepath: str, logger: Optional[logging.Logger] = None) -> Optional[Union[Dict, List]]:
    """
    Загружает JSON-данные из файла.

    Args:
        filepath (str): Путь к JSON-файлу.
        logger (Optional[logging.Logger]): Логгер для записи ошибок. Если None, ошибки не логируются.

    Returns:
        Optional[Union[Dict, List]]: Загруженные данные (словарь или список) или None в случае ошибки.
    """
    if not os.path.isfile(filepath):
        if logger:
            logger.error(f"❌ Файл не найден: {filepath}")
        else:
            print(f"❌ Файл не найден: {filepath}")
        return None
    try:
        with open(filepath, "r", encoding='utf-8') as fp:
            return json.load(fp)
    except json.JSONDecodeError as e:
        if logger:
            logger.error(f"❌ Ошибка декодирования JSON из файла {filepath}: {str(e)}")
        else:
            print(f"❌ Ошибка декодирования JSON из файла {filepath}: {str(e)}")
        return None
    except IOError as e:
        if logger:
            logger.error(f"❌ Ошибка чтения файла {filepath}: {str(e)}")
        else:
            print(f"❌ Ошибка чтения файла {filepath}: {str(e)}")
        return None


def load_yaml(file_path, logger: Optional[logging.Logger] = None):
    log = logger or logging.getLogger(__name__)
    with open(file_path, 'r', encoding='utf-8') as file:
        try:
            data = yaml.safe_load(file)
            return data
        except yaml.YAMLError as e:
            log.error(f"❌ Ошибка при загрузке YAML: {e}")
            return None


def validate_yaml_with_schema(data_file, schema_file, logger: Optional[logging.Logger] = None) -> bool:
    try:
        core = Core(source_file=data_file, schema_files=[schema_file])
        core.validate()
        if logger:
            logger.info("✅ YAML Schema валидна!")
        return True
    except SchemaError as e:
        if logger:
            logger.error("❌ Ошибка валидации по схеме:", e)
        return False


def clean_json_response(raw_response):
    cleaned = raw_response.strip()

    # Удаление обёртки ```json ... ```
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]

    # Удаление управляющих символов
    cleaned = ''.join(c for c in cleaned if ord(c) >= 32 or c in '\n\t\r')

    # Удаление комментариев типа "# ..." (в конце строки или отдельно)
    cleaned = re.sub(r'#.*', '', cleaned)
    # Удаление комментариев типа "// ..." (в конце строки или отдельно)
    cleaned = re.sub(r'//.*', '', cleaned)
    # Приведение Python-стилей к JSON
    cleaned = cleaned.replace('True', 'true').replace('False', 'false').replace('Null', 'null')
    # Удаляем висячие запятые перед закрывающими скобками
    cleaned = re.sub(r',\s*([\]}])', r'\1', cleaned)
    # 🩹 Исправляем забытые запятые между полями
    cleaned = re.sub(r'"\]\s*"\w', lambda m: '",\n"' + m.group(0).strip()[2:], cleaned)
    # Или (более общий):
    cleaned = re.sub(r'(\])\s*("type")', r'\1,\n\2', cleaned)

    # Финальная очистка
    cleaned = cleaned.strip()
    return cleaned


def validate_schema(data_result: Union[Dict, List[Dict], str],
                    schema: Dict,
                    logger: Optional[logging.Logger] = None) -> bool:
    """
    Валидирует данные на соответствие заданной JSON Schema. Предварительно проверяет корректность самой схемы.

    Args:
        data_result (Union[Dict, List[Dict], str]): Входные данные. Может быть словарем, списком словарей
            (JSON-структурой) или строкой с путем к JSON-файлу.
        schema (Dict): JSON Schema для валидации данных.
        logger (Optional[logging.Logger]): Логгер для записи сообщений. Если None, 
            используется базовый логгер с уровнем INFO.

    Returns:
        bool: True, если данные валидны, False в случае ошибки.
    """
    if logger is None:
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            logging.basicConfig(level=logging.INFO)

    # Проверка корректности схемы
    try:
        jsonschema.Draft7Validator.check_schema(schema)
        logger.debug("✅ JSON Schema валидна!")
    except jsonschema.exceptions.SchemaError as e:
        logger.error(f"❌ Некорректная JSON Schema: {e.message}")
        return False
    except ValueError as e:
        logger.error(f"❌ Ошибка в формате JSON Schema: {str(e)}")
        return False

    # Загружаем данные, если передан путь
    if isinstance(data_result, str):
        data = load_json(data_result, logger)
        if data is None:
            return False
    else:
        data = data_result

    # Проверяем, что данные — это либо словарь, либо список словарей
    if not isinstance(data, (dict, list)):
        logger.error("❌ Данные должны быть словарем или списком словарей")
        return False
    if isinstance(data, list) and not all(isinstance(item, dict) for item in data):
        logger.error("❌ Все элементы списка должны быть словарями")
        return False

    # Валидация данных по схеме
    try:
        jsonschema.validate(instance=data, schema=schema)
        logger.info("✅ JSON валиден и соответствует заданной SCHEMA")
        return True
    except jsonschema.exceptions.ValidationError as e:
        logger.error(f"❌ Ошибка валидации JSON with SCHEMA: {e.message}")
        return False
    except jsonschema.exceptions.SchemaError as e:
        logger.error(f"❌ Ошибка в схеме JSON with SCHEMA: {e.message}")
        return False


def merge_json(json1: Union[Dict, List[Dict], str],
               json2: Union[Dict, List[Dict], str],
               schema: Dict,
               logger: Optional[logging.Logger] = None) -> Optional[Union[Dict, List[Dict]]]:
    """
    Объединяет две JSON-структуры (словари или списки словарей), предварительно проверяя совместимость типов
    и валидируя их по схеме.

    Args:
        json1 (Union[Dict, List[Dict], str]): Первая JSON-структура или путь к файлу.
        json2 (Union[Dict, List[Dict], str]): Вторая JSON-структура или путь к файлу.
        schema (Dict): JSON Schema для валидации обеих структур.
        logger (Optional[logging.Logger]): Логгер для записи сообщений. Если None, 
            используется базовый логгер с уровнем INFO.

    Returns:
        Optional[Union[Dict, List[Dict]]]: Объединённая структура (словарь или список словарей) 
            или None в случае ошибки.

    Notes:
        - Если обе структуры — словари, выполняется глубокое слияние.
        - Если обе структуры — списки словарей, выполняется конкатенация.
        - Если типы структур не совпадают, возвращается None до валидации.
    """
    if logger is None:
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            logging.basicConfig(level=logging.INFO)

    # Проверяем совместимость типов на основе переданных аргументов
    type1 = 'str' if isinstance(json1, str) else 'dict' if isinstance(json1, dict) else 'list' if isinstance(json1,
                                                                                                             list) else None
    type2 = 'str' if isinstance(json2, str) else 'dict' if isinstance(json2, dict) else 'list' if isinstance(json2,
                                                                                                             list) else None

    # Если хотя бы один аргумент имеет неподдерживаемый тип
    if type1 is None or type2 is None:
        logger.error(f"❌ Неподдерживаемые типы данных: json1={type1}, json2={type2}")
        return None

    # Если оба аргумента — не строки, проверяем совместимость типов
    if type1 != 'str' and type2 != 'str':
        if type1 != type2:
            logger.error(f"❌ Несовместимые типы JSON-структур: json1={type1}, json2={type2}")
            return None

    # Загружаем данные из файлов, если переданы пути
    data1 = load_json(json1, logger) if isinstance(json1, str) else json1
    if data1 is None:
        return None
    data2 = load_json(json2, logger) if isinstance(json2, str) else json2
    if data2 is None:
        return None

    # Проверяем совместимость типов после загрузки
    if not isinstance(data1, type(data2)):
        logger.error(
            f"❌ Несовместимые типы загруженных JSON-структур: data1={type(data1).__name__}, data2={type(data2).__name__}")
        return None

    # Валидируем обе структуры
    if not validate_schema(data1, schema, logger):
        logger.error("❌ Первая JSON-структура не прошла валидацию")
        return None
    if not validate_schema(data2, schema, logger):
        logger.error("❌ Вторая JSON-структура не прошла валидацию")
        return None

    # Слияние структур
    if isinstance(data1, dict):
        # Глубокое слияние словарей
        result = deepcopy(data1)

        def merge_dict(target: Dict, source: Dict) -> None:
            for key, value in source.items():
                if key in target and isinstance(target[key], dict) and isinstance(value, dict):
                    merge_dict(target[key], value)
                else:
                    target[key] = value

        merge_dict(result, data2)
        logger.info("✅ Словари успешно объединены")
        return result

    elif isinstance(data1, list):
        # Конкатенация списков
        result = data1 + data2
        logger.info("✅ Списки успешно объединены")
        return result
    else:
        logger.error(f"❌ Неожиданный тип данных после загрузки: {type(data1).__name__}")
        return None


def find_intersection(values1: List[Union[int, float, str]],
                      values2: List[Union[int, float, str]],
                      interval: Literal['closed', 'right-open'] = "right-open") -> List[Any]:
    """
    Находит пересечение двух списков значений (категориальных или числовых).

    Для числовых диапазонов учитывает тип интервала:
    - closed interval: [min, max], включая оба конца (min ≤ x ≤ max)
    - right-open interval: [min, max), включая левый конец, исключая правый (min ≤ x < max)

    Аргументы:
        values1 (List[Union[int, float, str]]): Первый список значений или числовой диапазон.
        values2 (List[Union[int, float, str]]): Второй список значений или числовой диапазон.
        interval (Literal['closed', 'right-open']): Тип интервала для числовых диапазонов.
            'closed' — закрытый интервал;
            'right-open' — полуоткрытый справа интервал (по умолчанию).

    Возвращает:
        List[Any]: Пересечение двух списков или диапазонов.
                   Для чисел возвращается список [min, max], если пересечение существует.
                   Для категориальных значений — отсортированный список общих элементов.
                   Если пересечения нет, возвращает пустой список.

    Примеры:
        find_intersection([1, 5], [3, 7], 'closed') -> [3, 5]
        find_intersection([1, 5], [5, 10], 'right-open') -> []
        find_intersection(['a', 'b'], ['b', 'c']) -> ['b']

    Исключения:
        ValueError: Если типы данных (числовые или категориальные) у values1 и values2 не совпадают.
    """
    is_numeric1 = all(isinstance(v, (int, float)) for v in values1)
    is_numeric2 = all(isinstance(v, (int, float)) for v in values2)

    if is_numeric1 != is_numeric2:
        raise ValueError("Оба списка должны быть одного типа: либо числовые, либо категориальные.")

    if is_numeric1:
        min1, max1 = values1
        min2, max2 = values2
        intersect_min = max(min1, min2)
        intersect_max = min(max1, max2)

        result = [intersect_min, intersect_max] if intersect_min <= intersect_max else []

        # Обработка right-open интервала, если границы пересечения совпадают, пересечения нет
        if interval == "right-open" and intersect_min == intersect_max:
            return []
        return result
    else:
        # Пересечение категориальных значений
        return sorted(list(set(values1) & set(values2)))


def find_json_fields_levels(json_data: Union[Dict, List], fields: List[str]) -> Dict[str, List[int]]:
    """
    Функция ищет заданные поля в JSON-структуре и возвращает словарь,
    где ключами являются найденные поля, а значениями — списки уровней вложенности,
    на которых находятся данные поля.

    Уровень вложенности корневого элемента считается равным 1.

    Аргументы:
        json_data (Any): JSON-структура (обычно dict или list).
        fields (List[str]): Список названий полей для поиска.

    Возвращает:
        Dict[str, List[int]]: Словарь с найденными полями и уровнями их вложенности.

    Пример:
        json_data = {
            "source": "МКБ-10",
            "diagnosis": {
                "diagnosis_code": "A09",
                "details": {
                    "source": "Internal database"
                }
            }
        }

        fields = ["source", "diagnosis_code"]

        print(find_json_fields_levels(json_data, fields))
        # Вывод: {'source': [1, 3], 'diagnosis_code': [2]}
    """

    result = {}

    def search_fields(data: Any, level: int):
        if isinstance(data, dict):
            for key, value in data.items():
                if key in fields:
                    if key not in result:
                        result[key] = []
                    result[key].append(level)
                search_fields(value, level + 1)
        elif isinstance(data, list):
            for item in data:
                search_fields(item, level)

    search_fields(json_data, 1)

    return result


def translate(
        text: str,
        source_lang: str = "en",
        target_lang: str = "ru",
        host: str = "localhost",
        port: int = 8000,
        timeout: int = 30,
        logger: Optional[logging.Logger] = None) -> Dict:
    """
    Универсальная функция для перевода текста через API-сервер, запущенный с классом TranslatorApi.
    Использует формат запросов, аналогичный LM Studio, с полями payload для указания текста, исходного и целевого языков.

    Подробное описание работы с API:
    - Сервер должен быть запущен с классом TranslatorApi (например, на http://localhost:8000).
    - Формат запроса: POST /v1/chat/completions с JSON-телом, содержащим поле "payload".
    - Пример запроса через curl для перевода с английского на русский:
      ```bash
      curl -X POST "http://localhost:8000/v1/chat/completions" \
           -H "Content-Type: application/json" \
           -d '{"prompt": "Инфаркт миокарда — серьёзное состояние.", "source_lang": "ru", "target_lang": "en", "stream": false}'
    ```
    Ожидаемый ответ (JSON) для английского на русский:
    {
    "choices": [
        {
            "message": {
                "role": "assistant",
                "content": "Инфаркт миокарда — серьёзное состояние."
            }
        }
    ],
    "created": 0,
    "model": "medical-translator",
    "object": "chat.completion",
    "usage": {
        "prompt_tokens": 10,
        "completion_tokens": 10,
        "total_tokens": 20
            }
    }
    Пример использования через Python с этой функцией для перевода с английского на русский:
        result = translate("Myocardial infarction is a serious condition.", source_lang="en", target_lang="ru")
        print(result["choices"][0]["message"]["content"])  # Вывод: "Инфаркт миокарда — серьёзное состояние."

    Пример использования через Python для перевода с русского на английский:
        result = translate("Инфаркт миокарда — серьёзное состояние.", source_lang="ru", target_lang="en")
        print(result["choices"][0]["message"]["content"])  # Вывод: "Myocardial infarction is a serious condition."
    """

    if logger is None:
        logger = logging.getLogger(__name__)
        if not logger.handlers:
            logging.basicConfig(level=logging.INFO)

    try:
        # Формирование URL для запроса
        url = f"http://{host}:{port}/v1/chat/completions"

        # Формирование тела запроса в формате LM Studio
        payload = {
            "prompt": text,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "stream": False
        }
        headers = {"Content-Type": "application/json"}
        # Отправка POST-запроса
        response = requests.post(
            url,
            headers=headers,
            data=json.dumps(payload),
            timeout=timeout
        )
        # Проверка статуса ответа
        response.raise_for_status()
        # Парсинг JSON-ответа
        result = response.json()
        # Логирование успешного перевода
        # logger.info(f"Успешный перевод: {text} -> {result['choices'][0]['message']['content']}")

        return result

    except requests.exceptions.RequestException as e:
        logger.error(f"❌ Ошибка подключения к серверу: {str(e)}")
        raise requests.exceptions.RequestException(f"❌ Не удалось подключиться к серверу: {str(e)}")
    except ValueError as e:
        logger.error(f"❌ Ошибка обработки ответа сервера: {str(e)}")
        raise ValueError(f"❌ Ошибка сервера: {str(e)}")
    except Exception as e:
        logger.error(f"❌ Неизвестная ошибка: {str(e)}")
        raise Exception(f"❌ Неизвестная ошибка при переводе: {str(e)}")


def get_all_diagnosis_codes(diagnoses_dir: str = "./data/diagnoses",
                            topic_field: str = "diagnosis_code",
                            logger: Optional[logging.Logger] = None) -> List[str]:
    """
    Проходит по всем JSON-файлам в папке и возвращает список значений diagnosis_code.

    Args:
        diagnoses_dir (str): Путь к директории с JSON-файлами.
        topic_field (str): Имя уникального идентификатора
        logger (Optional[logging.Logger]): Логгер для записи ошибок (по желанию).

    Returns:
        List[str]: Список всех diagnosis_code из JSON-файлов.
    """
    diagnosis_codes = []
    for filename in os.listdir(diagnoses_dir):
        if filename.endswith(".json"):
            file_path = os.path.join(diagnoses_dir, filename)
            data = load_json(file_path, logger)
            if isinstance(data, dict):
                code = data.get(topic_field)
                if code:
                    diagnosis_codes.append(code)

    return diagnosis_codes


def find_json_fields(diagnoses_dir: str,
                     topic_field: Dict[str, Any],
                     fields_to_find: List[str],
                     logger: Optional[logging.Logger] = None) -> Dict[str, List[int]]:
    """
    Поочерёдно загружает JSON-файлы из указанной директории, проверяет заданное поле
    на соответствие значению из аргумента `topic_field`, и возвращает результат поиска
    полей с помощью функции `find_json_fields_levels`.

    Args:
        diagnoses_dir (str): Путь к папке с JSON-файлами.
        topic_field (Dict[str, Any]): Словарь с ключом-полем и значением, которые должны совпадать в JSON.
            Пример: {"diagnosis_code": "A09"}
        fields_to_find (List[str]): Список полей для поиска и анализа их уровня вложенности.
        logger (Optional[logging.Logger]): Логгер для записи ошибок или информационных сообщений.

    Returns:
        Dict[str, List[int]]: Словарь с именем файла как ключом и найденными полями как значениями,
                              либо пустой словарь, если поля не найдены.
    Пример:
        fields_to_find = ["estimated_incidence_per_million", "prevalence_rate", "category"]
        diagnosis_codes = get_all_diagnosis_codes(directory)
        found_diagnosis_codes = {k: v for code in diagnosis_codes for k, v in
                                 find_json_fields(directory, {"diagnosis_code": code}, fields_to_find, logger).items()}
    и если надо, только ключи:
        found_diagnosis_code_list = [k for k, v in found_diagnosis_codes.items() if v and len(v) == 3]

    или:
        found_diagnosis_codes = {}
        for diagnosis_code in diagnosis_codes:
            found_diagnosis_codes.update(
                find_json_fields(directory, {"diagnosis_code": diagnosis_code}, fields_to_find, logger)
            )
    """

    results = {}

    for filename in os.listdir(diagnoses_dir):
        if filename.lower().endswith('.json'):
            filepath = os.path.join(diagnoses_dir, filename)
            data = load_json(filepath, logger)

            if data and isinstance(data, dict):
                key, expected_value = next(iter(topic_field.items()))
                actual_value = data.get(key)

                if actual_value == expected_value:
                    fields_levels = find_json_fields_levels(data, fields_to_find)
                    results[filename.rsplit(".", 1)[0]] = fields_levels if fields_levels else {}

    return results


def update_diagnoses_data_with_fields(
        diagnoses_dir: str = "./data/diagnoses",
        reference_data: Dict[str, Any] = None,
        match_key: str = "diagnosis_code",
        reference_key: str = "code",
        fields_to_update: List[str] = None,
        insert_after_field: str = "diagnosis_description",
        is_update: bool = False,
        logger: Optional[logging.Logger] = None) -> Tuple[List[str], List[str]]:
    """
    Универсально обновляет JSON-файлы диагнозов в директории, вставляя указанные поля из reference_data
    по совпадающим кодам.

    :param diagnoses_dir: Путь к директории с диагнозами (.json)
    :param reference_data: Словарь с ключом 'diseases' или другим списком справочных данных
    :param match_key: Ключ в диагнозе для сопоставления (по умолчанию 'diagnosis_code')
    :param reference_key: Ключ в reference_data для сопоставления (по умолчанию 'code')
    :param fields_to_update: Список полей, которые нужно добавить/обновить
    :param insert_after_field: Название поля, после которого вставлять новые поля
    :param is_update: Если False, поля не обновляются, если они уже существуют
    :param logger: Опциональный логгер
    :return: Кортеж: (обновлённые коды, не обновлённые коды)
    """
    if fields_to_update is None:
        raise ValueError("Необходимо указать список полей для обновления")

    updated_codes = []
    not_updated_codes = []

    ref_map = {
        entry[reference_key]: entry for entry in reference_data.get("diseases", [])
    }

    for filename in os.listdir(diagnoses_dir):
        if not filename.endswith(".json"):
            continue

        filepath = os.path.join(diagnoses_dir, filename)
        diagnosis = load_json(filepath, logger)

        if not isinstance(diagnosis, dict):
            continue

        code = diagnosis.get(match_key)
        if code not in ref_map:
            not_updated_codes.append(code)
            continue

        reference_entry = ref_map[code]

        # Проверяем, нужно ли обновлять
        already_has_all = all(field in diagnosis for field in fields_to_update)
        if already_has_all and not is_update:
            not_updated_codes.append(code)
            continue

        # Обновляем и вставляем после указанного поля
        updated_diagnosis = {}
        for key, value in diagnosis.items():
            updated_diagnosis[key] = value
            if key == insert_after_field:
                for field in fields_to_update:
                    if field in reference_entry:
                        updated_diagnosis[field] = reference_entry[field]

        # Сохраняем
        save_json(updated_diagnosis, filepath, logger)
        updated_codes.append(code)

    if logger:
        if updated_codes:
            logger.info("✅ Обновленные коды диагнозов:")
            for code in updated_codes:
                logger.info(f"  - {code}")
        if not_updated_codes:
            logger.info("⚠️ Не обновленные коды диагнозов:")
            for code in not_updated_codes:
                logger.info(f"  - {code}")

    return updated_codes, not_updated_codes


def collect_diagnosis_results(diagnoses_dir: str = "./data/diagnoses",
                              diagnoses_data_file="./data/diagnoses_data.json",
                              logger: Optional[logging.Logger] = None):

    results = {"diagnoses": []}
    excluded_diagnoses = []

    for filename in os.listdir(diagnoses_dir):
        if filename.endswith(".json"):
            file_path = os.path.join(diagnoses_dir, filename)
            diagnosis_data = load_json(file_path, logger)
            if "error" not in diagnosis_data:
                results["diagnoses"].append(diagnosis_data)
            else:
                code = filename.replace(".json", "")
                excluded_diagnoses.append(code)

    save_json(results, diagnoses_data_file, logger)
    return {"results": results, "excluded_diagnoses": excluded_diagnoses}


def generate_unique_diagnosis_code(diagnosis_code: str, diagnoses_dir: str) -> str:
    """
    Генерирует уникальный код диагноза, проверяя существующие файлы в директории.

    Args:
        diagnosis_code (str): Исходный код диагноза.
        diagnoses_dir (str): Путь к директории с файлами диагнозов.

    Returns:
        str: Уникальный код диагноза с возможным суффиксом в формате (N).
    """

    # Извлекаем имена файлов без расширения
    existing_files = [
        os.path.splitext(f)[0] for f in os.listdir(diagnoses_dir)
        if f.startswith(diagnosis_code)
    ]

    if not existing_files:
        return diagnosis_code

    # Регулярное выражение учитывает возможное наличие (число) после diagnosis_code
    suffix_pattern = re.compile(re.escape(diagnosis_code) + r'(?:\((\d+)\))?$')

    max_suffix = 1
    for filename in existing_files:
        match = suffix_pattern.match(filename)
        if match:
            suffix_number = match.group(1)
            if suffix_number:
                max_suffix = max(max_suffix, int(suffix_number))
            else:
                max_suffix = max(max_suffix, 1)

    new_suffix = max_suffix + 1

    if diagnosis_code in existing_files and new_suffix == 2:
        return f"{diagnosis_code}(2)"

    return f"{diagnosis_code}({new_suffix})"


def extractICD10Code(filename: str) -> str:
    """
    Парсит имя файла или код с суффиксом и возвращает чистый код диагноза по системе
    ICD-10 (International Classification of Diseases, 10th Revision).

    Args:
        filename (str): Имя файла (например, "J01.0[OA].json").

    Returns:
        str: Чистый код диагноза (например, "J01.0").
    """
    # Извлекаем чистый код диагноза (всё до первой квадратной скобки '[')
    clean_code_match = re.match(r"^([^\[]+)", filename.replace(".json", ""))

    if clean_code_match:
        return clean_code_match.group(1).rstrip(".").strip()
    else:
        # Если не найдено специальных символов, возвращаем исходное имя без расширения
        return filename.rsplit('.', 1)[0].strip()


def translate_json(
        json_data: Union[Dict, List],
        translator_callback: Callable[[str], str],
        exclude_fields: List[str] = None,
        logger: Optional[logging.Logger] = None) -> Union[Dict, List]:
    """
    Рекурсивно переводит все строковые значения в JSON структуре с помощью callback функции,
    за исключением указанных полей, с опциональным логированием.

    Args:
        json_data: JSON структура (dict, list, str или другие примитивные типы)
        translator_callback: Функция, которая принимает строку и возвращает её перевод
        exclude_fields: Список имен полей, которые не нужно переводить (опционально)
        logger: Объект логгера для записи процесса перевода (опционально)

    Returns:
        Преобразованная JSON структура с переведёнными строками
    """
    # Если exclude_fields не указан, устанавливаем пустой список
    if exclude_fields is None:
        exclude_fields = []

    # Если данные - словарь
    if isinstance(json_data, dict):
        result = {}
        for key, value in json_data.items():
            if key in exclude_fields:
                result[key] = value
            else:
                result[key] = translate_json(value, translator_callback, exclude_fields, logger)
        return result

    # Если данные - список
    elif isinstance(json_data, list):
        return [
            translate_json(item, translator_callback, exclude_fields, logger)
            for item in json_data
        ]

    # Если данные - строка
    elif isinstance(json_data, str):
        translated = translator_callback(json_data)
        if logger:
            logger.info(f"Translated '{json_data}' to '{translated}'")
        return translated

    # Для всех остальных типов (числа, boolean, null) возвращаем как есть
    else:
        return json_data


def custom_print(title, data, width=120, is_line=True):
    print(title)
    pprint(data, width=width)
    if is_line:
        print("-"*width)


def pretty_print_json(json_sections):
    res = json.dumps(json_sections, ensure_ascii=False, indent=4)
    print(res)


def extract_icd10_codes(
    icd10_codes: Union[List[str], str],
    logger: Optional[logging.Logger] = None
) -> List[str]:
    """
    Извлекает список ICD-10 кодов из различных источников.

    Поддерживает:
    1. Прямой список кодов
    2. Путь к JSON-файлу, содержащему список
    3. Путь к Python-файлу, где определена переменная `icd10_codes`

    :param icd10_codes: список кодов ICD-10 или путь к файлу (json или py)
    :param logger: необязательный объект логгера
    :return: список ICD-10 кодов
    :raises ValueError: если формат входных данных не поддерживается или содержимое недействительно
    """
    log = logger or logging.getLogger(__name__)

    # 1. Если уже список — сразу возвращаем
    if isinstance(icd10_codes, list):
        if not all(isinstance(code, str) for code in icd10_codes):
            raise ValueError("Все элементы списка icd10_codes должны быть строками.")
        return icd10_codes

    # 2. Проверка на файл
    if not isinstance(icd10_codes, str):
        raise ValueError("icd10_codes должен быть либо списком, либо строкой (путь к файлу).")

    if not os.path.isfile(icd10_codes):
        raise FileNotFoundError(f"Файл '{icd10_codes}' не найден.")

    _, ext = os.path.splitext(icd10_codes)

    # 3. Обработка JSON-файла
    if ext == ".json":
        try:
            with open(icd10_codes, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list) or not all(isinstance(code, str) for code in data):
                raise ValueError("JSON-файл должен содержать список строк.")
            return data
        except Exception as e:
            log.error(f"Ошибка при чтении JSON-файла: {e}")
            raise

    # 4. Обработка Python-файла
    if ext == ".py":
        try:
            scope = {}
            with open(icd10_codes, "r", encoding="utf-8") as f:
                code = f.read()
                exec(code, {}, scope)

            if "icd10_codes" not in scope:
                raise ValueError("В Python-файле должна быть определена переменная 'icd10_codes'.")

            data = scope["icd10_codes"]
            if not isinstance(data, list) or not all(isinstance(code, str) for code in data):
                raise ValueError("Переменная 'icd10_codes' должна быть списком строк.")

            return data
        except Exception as e:
            log.error(f"Ошибка при выполнении Python-файла: {e}")
            raise

    # 5. Если расширение не поддерживается
    raise ValueError(f"Поддерживаются только список, .json и .py, но получено: {ext}")


def remove_dir(path: Union[str, Path], logger: Optional[logging.Logger] = None) -> None:
    """
    Удаляет указанную директорию со всем содержимым.

    :param path: Путь к директории (строка или Path)
    :param logger: Необязательный логгер для логирования действий
    """
    log = logger or logging.getLogger(__name__)
    path = Path(path)

    try:
        if path.exists() and path.is_dir():
            shutil.rmtree(path)
            log.info(f"Папка '{path}' успешно удалена.")
        else:
            log.warning(f"Папка '{path}' не найдена или не является директорией.")
    except Exception as e:
        log.error(f"Ошибка при удалении папки '{path}': {e}")
        raise


def int_to_hex_color(color: int) -> str:
    r = (color >> 16) & 255
    g = (color >> 8) & 255
    b = color & 255
    return f"#{r:02x}{g:02x}{b:02x}"


def approx_equal(a: float, b: float, rel_tol: float = 1e-9) -> bool:
    """
    Сравнивает два вещественных числа с учетом относительного отклонения.

    Args:
        a: Первое число
        b: Второе число
        rel_tol: Допустимое относительное отклонение (0 <= rel_tol <= 1)

    Returns:
        bool: True, если числа приблизительно равны, False в противном случае
    """
    if not 0 <= rel_tol <= 1:
        raise ValueError("Относительное отклонение должно быть от 0 до 1")

    if a == b:  # Обработка случая точного равенства
        return True

    # Вычисляем относительную разницу
    abs_diff = abs(a - b)
    max_val = max(abs(a), abs(b))

    # Проверяем, если одно из чисел равно 0
    if max_val == 0:
        return abs_diff <= rel_tol

    return abs_diff / max_val <= rel_tol


def page_generator(pdf_path: str, page_numbers: Optional[List[int]] = None) -> Generator[pymupdf.Page, None, None]:
    # Открываем PDF
    try:
        doc = fitz.open(pdf_path)
    except Exception as e:
        raise FileNotFoundError(f"Не удалось открыть PDF-файл: {e}")

    if not doc.page_count:
        doc.close()
        raise ValueError("PDF-файл пустой")
    total_pages = len(doc)

    page_numbers = page_numbers if page_numbers is not None else list(range(1, doc.page_count + 1))
    for page_num in page_numbers:
        page_index = page_num - 1
        if page_index < 0 or page_index >= total_pages:
            print(f"Warning: Page {page_num} is out of range (1-{total_pages}). Skipping.")
            continue
        yield page_num, doc[page_index]


def block_generator(page: pymupdf.Page) -> Generator[Dict, None, None]:
    text_dict = page.get_text("dict", sort=True)
    # Для сортировки блоков как они появляются на странице page.get_text("dict")
    sorted_dict_blocks = sorted(text_dict.get("blocks", []),
                                key=lambda block: (block["bbox"][1], block["bbox"][0]))
    for block in sorted_dict_blocks:
        yield block


def rgb_to_hex(color: Union[int, List[float], tuple, None], is_background: bool = False) -> str:
    """
    Convert RGB or CMYK color to HEX format (e.g., '#ffffff').

    Args:
        color: RGB/CMYK values as int (packed), list/tuple (0-255 or 0-1 range), or None.
        is_background (bool): If True, defaults to '#FFFFFF' (white) for invalid colors.

    Returns:
        str: HEX color string (e.g., '#000000' or '#FFFFFF' if conversion fails).
    """
    try:
        if color is None:
            return "#FFFFFF" if is_background else "#000000"
        if isinstance(color, int):  # Packed integer
            r = (color >> 16) & 255
            g = (color >> 8) & 255
            b = color & 255
            return f"#{r:02x}{g:02x}{b:02x}"
        if isinstance(color, (list, tuple)):
            if len(color) == 4 and max(color, default=0) <= 1.0:  # CMYK
                r, g, b = cmyk_to_rgb(*color)
                return f"#{r:02x}{g:02x}{b:02x}"
            if len(color) >= 3:
                if is_background and max(color[:3], default=0) <= 1.0:
                    r, g, b = [int(255 * c) for c in color[:3]]
                else:
                    r, g, b = [int(c) for c in color[:3]]
                return f"#{r:02x}{g:02x}{b:02x}"
        raise ValueError(f"Invalid color format: {color}")
    except (TypeError, ValueError):
        return "#FFFFFF" if is_background else "#000000"


def cmyk_to_rgb(c: float, m: float, y: float, k: float) -> List[int]:
    """
    Convert CMYK color values to RGB.

    Args:
        c (float): Cyan component (0.0 to 1.0).
        m (float): Magenta component (0.0 to 1.0).
        y (float): Yellow component (0.0 to 1.0).
        k (float): Black component (0.0 to 1.0).

    Returns:
        List[int]: RGB values as [R, G, B], each in range 0-255.
    """
    r = 255 * (1 - c) * (1 - k)
    g = 255 * (1 - m) * (1 - k)
    b = 255 * (1 - y) * (1 - k)
    return [int(r), int(g), int(b)]


def serialize_chunk(chunk):
    """
    Преобразует чанк или список чанков к JSON-сериализуемому виду.
    ObjectId -> str, datetime -> isoformat, рекурсивно для вложенных структур.
    """
    if isinstance(chunk, list):
        return [serialize_chunk(item) for item in chunk]
    elif isinstance(chunk, dict):
        new_chunk = {}
        for k, v in chunk.items():
            new_chunk[k] = serialize_chunk(v)
        return new_chunk
    elif isinstance(chunk, ObjectId):
        return str(chunk)
    elif isinstance(chunk, datetime):
        return chunk.isoformat()
    else:
        return chunk
