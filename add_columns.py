import sqlite3
import os

# Database path – your .env में DB_PATH=./power_crypto_bot.db है
DB_PATH = "./power_crypto_bot.db"

if not os.path.exists(DB_PATH):
    print(f"Database file not found: {DB_PATH}")
    exit(1)

conn = sqlite3.connect(DB_PATH)
c = conn.cursor()

try:
    c.execute("ALTER TABLE signals ADD COLUMN rsi_at_entry REAL")
    print("Column rsi_at_entry added.")
except sqlite3.OperationalError as e:
    print(f"Note: {e}")  # Column might already exist

try:
    c.execute("ALTER TABLE signals ADD COLUMN volume_ratio_at_entry REAL")
    print("Column volume_ratio_at_entry added.")
except sqlite3.OperationalError as e:
    print(f"Note: {e}")

try:
    c.execute("ALTER TABLE signals ADD COLUMN atr_pct_at_entry REAL")
    print("Column atr_pct_at_entry added.")
except sqlite3.OperationalError as e:
    print(f"Note: {e}")

conn.commit()
conn.close()
print("Done.")