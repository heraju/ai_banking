# Migration Guide

## Quick Start

### 1. Prerequisites

- PostgreSQL database running and accessible
- `.env` file configured with `DATABASE_URL`
- All dependencies installed (including `greenlet`)

### 2. Run Initial Migration

Since you already have a migration file (`1f0fd2551045_initial_migration.py`), you can apply it:

```bash
# Using uv (recommended if you're using uv)
uv run alembic upgrade head

# Or using conda/pip directly
alembic upgrade head
```

This will create:
- `users` table with unique constraint on `identifier`
- `conversations` table with foreign key to `users`

## Step-by-Step Instructions

### Step 1: Verify Database Connection

Make sure your `.env` file has the correct database URL:
```env
DATABASE_URL=postgresql+asyncpg://username:password@localhost:5432/database_name
```

### Step 2: Check Migration Status

```bash
uv run alembic current
```

If no migrations have been applied, this will show nothing or an error.

### Step 3: Apply Migrations

```bash
uv run alembic upgrade head
```

Expected output:
```
INFO  [alembic.runtime.migration] Context impl PostgresqlImpl.
INFO  [alembic.runtime.migration] Will assume transactional DDL.
INFO  [alembic.runtime.migration] Running upgrade  -> 1f0fd2551045, Initial migration
```

### Step 4: Verify Tables Created

You can verify the tables were created by connecting to your database:
```sql
\dt  -- List all tables (in psql)
```

Or check via the API:
```bash
curl http://localhost:8000/api/v1/index/users
```

## Common Commands

### View Migration History
```bash
uv run alembic history
```

### View Current Migration
```bash
uv run alembic current
```

### Create New Migration (after model changes)
```bash
uv run alembic revision --autogenerate -m "Add new field to users"
```

### Rollback Last Migration
```bash
uv run alembic downgrade -1
```

### Rollback to Specific Revision
```bash
uv run alembic downgrade <revision_id>
```

## Troubleshooting

### Error: "greenlet library is required"
**Solution:**
```bash
uv pip install greenlet
# or
pip install greenlet
```

### Error: "Could not connect to database"
**Solution:**
- Check your `.env` file has correct `DATABASE_URL`
- Verify PostgreSQL is running: `pg_isready` or `psql -U username -d database_name`
- Check network/firewall settings

### Error: "Target database is not up to date"
**Solution:**
- Check current migration: `uv run alembic current`
- Apply pending migrations: `uv run alembic upgrade head`

### Error: "Can't locate revision identified by..."
**Solution:**
- This usually means the migration file is missing or corrupted
- Check `migrations/versions/` directory for migration files
- If needed, regenerate: `uv run alembic revision --autogenerate -m "Initial migration"`

## Migration File Location

Migrations are stored in:
```
migrations/
├── env.py              # Alembic environment configuration
├── script.py.mako      # Migration template
└── versions/           # Migration files
    └── 1f0fd2551045_initial_migration.py
```

## After Running Migrations

Once migrations are applied, you can:
1. Start the FastAPI server: `uvicorn app.main:app --reload`
2. Test the API endpoints (see `CURL_EXAMPLES.md`)
3. Access API docs: http://localhost:8000/docs
