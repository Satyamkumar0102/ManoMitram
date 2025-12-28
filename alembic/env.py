# alembic/env.py
from __future__ import with_statement
import os
import sys
from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool, create_engine
from alembic import context

# Make project root importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

config = context.config

# Logging
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# ------------------------------------------------------------------------------
# 1. Load DATABASE_URL WITHOUT touching alembic.ini (important!)
# ------------------------------------------------------------------------------
db_url = None
try:
    from config import DATABASE_URL as cfg_db_url
    db_url = cfg_db_url
except Exception:
    db_url = os.environ.get("DATABASE_URL")

if not db_url:
    raise RuntimeError("DATABASE_URL not set in config.py or environment!")

# ------------------------------------------------------------------------------
# 2. Import SQLAlchemy Base metadata
# ------------------------------------------------------------------------------
try:
    from models_rag_enabled import Base
    target_metadata = Base.metadata
except Exception as e:
    print("ERROR: Could not import Base metadata:", e)
    target_metadata = None

# ------------------------------------------------------------------------------
# 3. Offline migration
# ------------------------------------------------------------------------------
def run_migrations_offline():
    context.configure(
        url=db_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()

# ------------------------------------------------------------------------------
# 4. Online migration
# ------------------------------------------------------------------------------
def run_migrations_online():
    connectable = create_engine(db_url)

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )

        with context.begin_transaction():
            context.run_migrations()

# ------------------------------------------------------------------------------
# 5. Run depending on mode
# ------------------------------------------------------------------------------
if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
