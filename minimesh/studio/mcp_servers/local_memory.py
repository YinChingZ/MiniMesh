"""Coordinator-local, transactional project notes with optional FTS5 search."""
import os
import re
import socket
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .stdio import bounded, serve, tool

METADATA = "id, title, tags, created_at"


def text_value(value, name):
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text")
    return value.strip()


class Memory:
    def __init__(self, db):
        self.db = db
        db.row_factory = sqlite3.Row
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""CREATE TABLE IF NOT EXISTS notes (
                id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, content TEXT NOT NULL,
                tags TEXT NOT NULL, created_at TEXT NOT NULL)""")
            try:
                db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS note_search USING fts5(title, content, tags)")
                # IF NOT EXISTS can succeed on a database made by an FTS-capable
                # build even when this connection cannot open the virtual table.
                db.execute("SELECT rowid FROM note_search LIMIT 0")
            except sqlite3.OperationalError as exc:
                if "no such module: fts5" not in str(exc):
                    raise
                self.fts = False
            else:
                self.fts = True
                if db.execute("PRAGMA user_version").fetchone()[0] == 0:
                    db.execute("DELETE FROM note_search")
                    db.execute("INSERT INTO note_search(rowid,title,content,tags) SELECT id,title,content,tags FROM notes")
                    db.execute("PRAGMA user_version = 1")

    def remember_note(self, title, content, tags=""):
        title = text_value(title, "title")
        content = text_value(content, "content")[:8000]
        tags = ", ".join(t.strip() for t in text_value(tags, "tags").split(",") if t.strip())
        if not title or not content or len(title) > 256 or len(tags) > 512:
            raise ValueError("Provide a title (1–256 chars), nonempty content and tags up to 512 chars")
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.db:
            ident = self.db.execute("INSERT INTO notes(title,content,tags,created_at) VALUES(?,?,?,?)",
                                    (title, content, tags, created_at)).lastrowid
            if self.fts:
                self.db.execute("INSERT INTO note_search(rowid,title,content,tags) VALUES(?,?,?,?)",
                                (ident, title, content, tags))
            else:
                self.db.execute("PRAGMA user_version = 0")
        return dict(id=ident, title=title, tags=tags, created_at=created_at)

    def search_memory(self, query, tag="", limit=8):
        words = re.findall(r"\w+", text_value(query, "query"), re.UNICODE)
        if not words or len(words) > 64:
            raise ValueError("Provide 1–64 search terms")
        limit = bounded(limit, "limit", 1, 32)
        tag = text_value(tag, "tag")
        if self.fts:
            source = "notes JOIN note_search ON notes.id=note_search.rowid"
            condition = "note_search MATCH ?"
            params = [" AND ".join('"' + w + '"' for w in words)]
            order = "rank, notes.id DESC"
        else:
            source = "notes"
            condition = " AND ".join(["(title || ' ' || content || ' ' || tags) LIKE ? ESCAPE '!'"] * len(words))
            params = ["%" + w.replace("_", "!_") + "%" for w in words]
            order = "notes.id DESC"
        if tag:
            condition += " AND instr(',' || replace(lower(notes.tags), ', ', ',') || ',', ',' || lower(?) || ',') > 0"
            params.append(tag)
        sql = f"SELECT notes.* FROM {source} WHERE {condition} ORDER BY {order} LIMIT ?"
        return [dict(row) for row in self.db.execute(sql, (*params, limit))]

    def list_memory(self, limit=20):
        rows = self.db.execute(f"SELECT {METADATA} FROM notes ORDER BY id DESC LIMIT ?",
                               (bounded(limit, "limit", 1, 100),))
        return [dict(row) for row in rows]

    def delete_note(self, note_id):
        if type(note_id) is not int or note_id < 1:
            raise ValueError("note_id must be a positive integer")
        with self.db:
            deleted = self.db.execute("DELETE FROM notes WHERE id=?", (note_id,)).rowcount
            if deleted and self.fts:
                self.db.execute("DELETE FROM note_search WHERE rowid=?", (note_id,))
            elif deleted:
                self.db.execute("PRAGMA user_version = 0")
        return {"id": note_id, "deleted": bool(deleted)}


def main():
    if socket.gethostname().split(".")[0].lower() != "mini01":
        raise SystemExit("local_memory runs only on mini01")
    path = Path(os.environ.get("MINIMESH_MEMORY_DB", Path.home() / ".minimesh_studio/memory.db"))
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.umask(0o077)
    db = sqlite3.connect(path)
    try:
        memory = Memory(db)
        string = {"type": "string"}
        serve("local_memory", [
            tool(memory.remember_note, "Save a timestamped project note. Tags are comma-separated.", {
                "title": string, "content": string, "tags": string}, ["title", "content"]),
            tool(memory.search_memory, "Find project notes by search terms and optional exact tag.", {
                "query": string, "tag": string, "limit": {"type": "integer", "default": 8}}, ["query"]),
            tool(memory.list_memory, "List recent note IDs, titles, tags and timestamps.", {
                "limit": {"type": "integer", "default": 20}}),
            tool(memory.delete_note, "Delete a project note by its numeric ID.", {
                "note_id": {"type": "integer", "minimum": 1}}, ["note_id"])
        ])
    finally:
        db.close()


if __name__ == "__main__":
    main()
