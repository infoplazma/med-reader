from typing import List, Dict, Any

from bson import ObjectId
from datetime import datetime


def serialize_chunk(chunk: Dict[str, Any]) -> Dict[str, Any]:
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


def filter_chunks_by_id(chunks: List[Dict[str, Any]], id_list: List[str]) -> List[Dict[str, Any]]:
    """
    Фильтрует список чанков, оставляя только те, у которых _id (или id) есть в id_list (строковом).

    :param chunks: Список чанков (dict, где есть ключ "_id" или "id")
    :param id_list: Список строковых id (str)
    :return: Список отфильтрованных чанков
    """
    id_set = set(str(_id) for _id in id_list)
    result = []
    for chunk in chunks:
        chunk_id = chunk.get("_id") or chunk.get("id")
        if chunk_id and str(chunk_id) in id_set:
            result.append(chunk)
    return result

