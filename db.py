import sqlite3 as sq
import pandas as pd
import numpy as np
from datetime import datetime
from config import DB_PATH


def init_db():
  connect = sq.connect('faces.db')
  cur = connect.cursor()
  cur.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            embedding BLOB
        )
    """)

  cur.execute("""
        CREATE TABLE IF NOT EXISTS attendence (
            student_id INTEGER,
            date TEXT,
            Time TEXT,
            UNIQUE (student_id, date)
        )
    """)
  connect.commit()
  connect.close()


def add_student(name, emb):
  connect = sq.connect('faces.db')
  cur = connect.cursor()
  cur.execute(
      'INSERT INTO students (name, embedding) VALUES (?, ?)',
      (name, emb.astype(np.float32).tobytes()),
  )
  connect.commit()
  connect.close()


def load_all():
    con = sq.connect(DB_PATH)
    rows = con.execute("SELECT rowid, name, embedding FROM students").fetchall()
    con.close()
    ids = [r[0] for r in rows]
    names = [r[1] for r in rows]
    matrix = np.array([np.frombuffer(r[2], dtype=np.float32) for r in rows],
                      dtype=np.float32)
    return ids, names, matrix

def mark_present(student_id):
    now = datetime.now()
    con = sq.connect(DB_PATH)
    con.execute(
        "INSERT OR IGNORE INTO attendence(student_id, date, time) VALUES (?,?,?)",
        (student_id, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")))
    con.commit()
    con.close()

def get_attendance(date):
    con = sq.connect(DB_PATH)
    df = pd.read_sql(
        "SELECT s.name AS Name, a.date AS Date, a.time AS Time "
        "FROM attendence a JOIN students s ON s.rowid = a.student_id "
        "WHERE a.date = ? ORDER BY a.time", con, params=(date,))
    con.close()
    return df

def get_students():
    con = sq.connect(DB_PATH)
    df = pd.read_sql("SELECT rowid AS ID, name AS Name FROM students", con)
    con.close()
    return df

def delete_student(rowid):
    con = sq.connect(DB_PATH)
    con.execute("DELETE FROM attendence WHERE student_id = ?", (rowid,))
    con.execute("DELETE FROM students WHERE rowid = ?", (rowid,))
    con.commit()
    con.close()

def get_attendance_range(start, end):
    con = sq.connect(DB_PATH)
    df = pd.read_sql(
        "SELECT s.name AS Name, a.date AS Date, a.time AS Time "
        "FROM attendence a JOIN students s ON s.rowid = a.student_id "
        "WHERE a.date BETWEEN ? AND ? ORDER BY a.date, a.time",
        con, params=(start, end))
    con.close()
    return df