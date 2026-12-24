
import sqlite3
from pathlib import Path
from datetime import datetime


# Database location
DB_PATH = Path("data/processed/drowsiness_history.db")


def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(DB_PATH)

def initialize_database():

    with get_connection() as conn:

        cursor = conn.cursor()

        # Table 1: Session summaries
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                start_time TEXT NOT NULL,
                end_time TEXT,
                duration_seconds REAL,
                blink_count INTEGER DEFAULT 0,
                warning_count INTEGER DEFAULT 0,
                average_ear REAL,
                personalized_threshold REAL
            )
        """)

        # Table 2: Detailed detection readings
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                ear REAL,
                status TEXT,
                threshold REAL,
                FOREIGN KEY (session_id)
                    REFERENCES sessions(id)
            )
        """)

        conn.commit()


def start_session():

    with get_connection() as conn:

        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO sessions (start_time)
            VALUES (?)
        """, (datetime.now().isoformat(timespec="seconds"),))

        return cursor.lastrowid


def save_reading(session_id, ear, status, threshold):

    with get_connection() as conn:

        conn.execute("""
            INSERT INTO readings (
                session_id, timestamp, ear, status, threshold
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            session_id,
            datetime.now().isoformat(timespec="seconds"),
            ear,
            status,
            threshold
        ))


def finish_session(session_id, blink_count, warning_count):

    with get_connection() as conn:

        cursor = conn.cursor()

        cursor.execute("""
            SELECT AVG(ear)
            FROM readings
            WHERE session_id = ? AND ear IS NOT NULL
        """, (session_id,))

        average_ear = cursor.fetchone()[0]

        cursor.execute("""
            SELECT MAX(threshold)
            FROM readings
            WHERE session_id = ?
        """, (session_id,))

        threshold = cursor.fetchone()[0]

        cursor.execute("""
            SELECT start_time
            FROM sessions
            WHERE id = ?
        """, (session_id,))

        start_time = datetime.fromisoformat(cursor.fetchone()[0])
        end_time = datetime.now()

        duration = (end_time - start_time).total_seconds()

        cursor.execute("""
            UPDATE sessions
            SET end_time = ?,
                duration_seconds = ?,
                blink_count = ?,
                warning_count = ?,
                average_ear = ?,
                personalized_threshold = ?
            WHERE id = ?
        """, (
            end_time.isoformat(timespec="seconds"),
            duration,
            blink_count,
            warning_count,
            average_ear,
            threshold,
            session_id
        ))

        conn.commit()
