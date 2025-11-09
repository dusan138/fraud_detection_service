from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy.engine import Engine, Result
from sqlalchemy import Text

from src.utils import log


class DatabaseHandler:
    """Async database handler for PostgreSQL operations.
    
    Provides a high-level interface for executing SQL queries asynchronously
    using SQLAlchemy's async engine. Handles connection pooling, session
    management, and error handling.
    """

    def __init__(self):
        """Initialize DatabaseHandler with default values.
        
        Note:
            Use DatabaseHandler.create() instead of direct instantiation
            to properly initialize the async engine.
        """
        self._engine: Engine | None = None
        self._async_session: AsyncSession | None = None

        self.pool_size: int = 10

    @classmethod
    async def create(cls, url: str, pool_size: int = 10) -> "DatabaseHandler":
        """Create and initialize a DatabaseHandler instance."""
        if not url:
            raise ValueError("Database URL not provided.")

        instance = cls()
        instance.pool_size = pool_size

        try:
            instance._engine = \
                create_async_engine(url=url, pool_size=pool_size)
            instance._async_session = sessionmaker(
                instance._engine, expire_on_commit=False, class_=AsyncSession
            )
            log("Database engine created.", "info")
        except Exception as e:
            log(f"Error creating the database engine: {e}", "exception")

        return instance

    async def dispose(self):
        """Properly dispose the database engine and close all connections."""
        if self._engine:
            await self._engine.dispose()
            self._engine = None
            log("Disposed of database enginge", "info")

    async def fetch(self, query: Text, params: dict = None) -> list[dict]:
        """Execute a SELEC query and return results.

        Args:
            query: SQL query to execute (should be SELECT statement).
            params: Dictionary of query parameters for parametrized queries.
        
        Returns:
            List fo dictionaries representing query results.
        """
        if not self._engine or not self._async_session:
            raise AttributeError("SQL Engine not initialized.")

        async with self._async_session() as session:
            try:
                result: Result = await session.execute(query, params)
                records = [dict(record) for record in result.mappings()]
                log(f"Read: {len(records)} rows of data", "info")
                return records
            except Exception as e:
                log(f"Read operation failed: {e}", "exception")
                raise

    async def execute(
            self, query: str, params: dict = None
    ) -> list[dict] | None:
        """Execute an INSERT, UPDATE, DELETE or other SQL statements.

        Automatically commits the transaction on success and rollbacks on
        fails.
        
        Args:
            query (str): _description_
            params (dict, optional): _description_. Defaults to None.

        Args:
            query: SQL query to execute (should be SELECT statement).
            params: Dictionary of query parameters for parametrized queries.
        
        Returns:
            For INSERT/UPDATE/DELETE: Number of affected rows
            For queries with RETURNED clause: List of returned records as
                dicts.
        """
        if not self._engine or not self._async_session:
            raise AttributeError("SQL Engine not initialized.")

        async with self._async_session() as session:
            try:
                result: Result = await session.execute(query, params)
                await session.commit()
                log("Write operation committed successfully", "info")

                if result.returns_rows:
                    return [dict(record) for record in result.mappings()]
                else:
                    return result.rowcount
            except Exception as e:
                await session.rollback()
                log(f"Write operation failed: {e}", "exception")
                raise
