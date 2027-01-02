import asyncio
from logging.config import fileConfig

from sqlalchemy import pool, text
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from alembic import context
from app.core.settings import settings
from app.models import Base
from app.models.base import SCHEMA

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# DATABASE_URL from app.core.settings is the default. A caller running
# migrations programmatically (the test suite, against its own database)
# overrides it via config.attributes["configure_url"] instead of touching
# .env, so the two never fight over which URL wins.
db_url = config.attributes.get("configure_url") or settings.database_url
# A password with a % in it is valid in the URL but special to the config file format.
config.set_main_option("sqlalchemy.url", db_url.replace("%", "%%"))

target_metadata = Base.metadata


def include_name(name: str | None, type_: str, parent_names: dict) -> bool:
    """The database is shared with every other Introlee service (one cluster,
    one schema per service - see inroad-docs docs/decisions/0001-separate-services-own-schemas.md).
    Without this filter, `include_schemas=True` makes autogenerate reflect
    and diff every schema on the connection, including inroad-api's
    `public` tables, and offer to drop all of them. Sourcing's migrations
    may only ever see and touch its own schema."""
    if type_ == "schema":
        return name == SCHEMA
    if type_ == "table":
        return parent_names.get("schema_name") == SCHEMA
    return True


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        version_table_schema=SCHEMA,
        include_schemas=True,
        include_name=include_name,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    # Sourcing owns its own schema in the shared cluster; create it here so
    # a fresh database doesn't need a manual step before the first migration.
    # Committed on its own: context.begin_transaction() below opens its own
    # transaction for the actual migration, and this statement needs to be
    # durable before that starts, not rolled back with it if anything later
    # fails.
    connection.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{SCHEMA}"'))
    connection.commit()

    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        version_table_schema=SCHEMA,
        include_schemas=True,
        include_name=include_name,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
