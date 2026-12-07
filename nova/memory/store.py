import sqlite3
from pathlib import Path

class MemoryStore:
    def __init__(self, path="nova_memory.db"):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id)")

    def _connect(self):
        return sqlite3.connect(self.path)

    def add(self, conversation_id, role, content):
        with self._connect() as db:
            db.execute("INSERT INTO messages(conversation_id, role, content) VALUES(?,?,?)",
                       (conversation_id, role, content))

    def recent(self, conversation_id, limit=20):
        with self._connect() as db:
            rows = db.execute("""SELECT role, content FROM messages
                WHERE conversation_id=? ORDER BY id DESC LIMIT ?""",
                (conversation_id, limit)).fetchall()
        return [{"role": r, "content": c} for r, c in reversed(rows)]
