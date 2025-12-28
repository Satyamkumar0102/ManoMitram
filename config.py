import os
from dotenv import load_dotenv
from sqlalchemy.engine import URL

load_dotenv()

# Prefer discrete vars (safer with special characters)
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME")

# Fallback: allow DATABASE_URL if you still want it
DATABASE_URL_RAW = os.getenv("DATABASE_URL")

if all([DB_USER, DB_PASSWORD, DB_HOST, DB_PORT, DB_NAME]):
    DATABASE_URL = URL.create(
        drivername="postgresql+psycopg2",
        username=DB_USER,
        password=DB_PASSWORD,  # URL.create handles encoding safely
        host=DB_HOST,
        port=DB_PORT,
        database=DB_NAME,
    )
elif DATABASE_URL_RAW:
    # If someone prefers a full URL, use it
    DATABASE_URL = DATABASE_URL_RAW
else:
    # Fallback to SQLite for local development
    DATABASE_URL = "sqlite:///manomitram.db"
