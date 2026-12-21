"""Архив распознанных документов на базе SQLite и полнотекстового поиска FTS5."""
import datetime
import logging
from pathlib import Path
import sqlite3
from typing import List, Tuple

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_PATH = BASE_DIR / "data" / "archive.db"

DocumentRow = Tuple[int, str, str, float, str]


def _connect() -> sqlite3.Connection:
    """Открывает новое соединение с БД и гарантирует наличие таблиц."""
    try:
        DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(DATABASE_PATH))
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                model TEXT NOT NULL,
                confidence REAL NOT NULL,
                text TEXT NOT NULL
            )
            """
        )
        try:
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts
                USING fts5(text, content='documents', content_rowid='id')
                """
            )
        except sqlite3.OperationalError as fts_err:
            logger.warning(f"Расширение FTS5 недоступно: {fts_err}")
        return conn
    except Exception as e:
        logger.error(f"Ошибка подключения к БД {DATABASE_PATH}: {e}")
        raise ConnectionError("Не удалось подключиться к базе данных.") from e


def save_document(file_name: str, model: str, confidence: float, text: str) -> int:
    """
    Сохраняет распознанный документ в базу данных.
    Возвращает ID сохраненной записи (-1 при ошибке).
    """
    timestamp = datetime.datetime.now().isoformat()
    try:
        with _connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO documents (file_name, timestamp, model, confidence, text) VALUES (?, ?, ?, ?, ?)",
                (file_name, timestamp, model, confidence, text),
            )
            document_id = int(cursor.lastrowid)
            try:
                cursor.execute(
                    "INSERT INTO documents_fts (rowid, text) VALUES (?, ?)",
                    (document_id, text),
                )
            except sqlite3.OperationalError:
                pass
            logger.info(f"Документ {file_name} успешно сохранен. ID: {document_id}")
            return document_id
    except Exception as e:
        logger.error(f"Ошибка при сохранении документа: {e}")
        return -1


def search(query: str, limit: int = 20) -> List[DocumentRow]:
    """
    Ищет документы по запросу с использованием FTS5 (через JOIN) или фолбэка LIKE.
    Возвращает список кортежей (id, file_name, model, confidence, text).
    """
    normalized_query = query.strip()
    if not normalized_query:
        return list_documents(limit=limit)

    try:
        with _connect() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute(
                    """
                    SELECT d.id, d.file_name, d.model, d.confidence, d.text
                    FROM documents_fts
                    JOIN documents d ON d.id = documents_fts.rowid
                    WHERE documents_fts MATCH ?
                    ORDER BY d.timestamp DESC
                    LIMIT ?
                    """,
                    (normalized_query, limit),
                )
                return cursor.fetchall()
            except sqlite3.OperationalError:
                logger.warning("Поиск FTS5 не сработал, используется поиск через LIKE.")
                search_term = f"%{normalized_query}%"
                cursor.execute(
                    """
                    SELECT id, file_name, model, confidence, text
                    FROM documents
                    WHERE text LIKE ?
                    ORDER BY timestamp DESC
                    LIMIT ?
                    """,
                    (search_term, limit),
                )
                return cursor.fetchall()
    except Exception as e:
        logger.error(f"Ошибка при поиске: {e}")
        return []


def list_documents(limit: int = 50) -> List[DocumentRow]:
    """
    Получает список документов в формате (id, file_name, model, confidence, text).
    """
    try:
        with _connect() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, file_name, model, confidence, text
                FROM documents
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                (limit,),
            )
            return cursor.fetchall()
    except Exception as e:
        logger.error(f"Ошибка получения списка документов: {e}")
        return []


def delete_document(doc_id: int) -> bool:
    """
    Удаляет документ по ID из основной таблицы и индекса FTS5.
    Возвращает True, если запись существовала и была удалена.
    """
    try:
        with _connect() as conn:
            cursor = conn.cursor()
            row = cursor.execute(
                "SELECT text FROM documents WHERE id = ?", (doc_id,)
            ).fetchone()
            if row is None:
                return False

            try:
                cursor.execute(
                    "INSERT INTO documents_fts(documents_fts, rowid, text) VALUES('delete', ?, ?)",
                    (doc_id, row[0]),
                )
            except sqlite3.OperationalError:
                try:
                    cursor.execute("DELETE FROM documents_fts WHERE rowid = ?", (doc_id,))
                except sqlite3.OperationalError:
                    pass

            cursor.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            deleted = cursor.rowcount > 0
            if deleted:
                logger.info(f"Документ ID {doc_id} успешно удален.")
            return deleted
    except Exception as e:
        logger.error(f"Ошибка при удалении документа ID {doc_id}: {e}")
        return False
