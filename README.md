# BudgetTracker
An AI-powered personal finance project

BudgetTracker explores how to build Python APIs and AI agents for personal finance. 
It uses Gemini to turn natural-language expense descriptions into structured transaction details, stores transactions and budgets in MySQL, and uses ChromaDB to find past expenses by meaning rather than exact keywords. 
It also includes tools for checking spending against category budgets.

## Initial MySQL setup

For a new development database, run [`database/setup.sql`](database/setup.sql)
from PowerShell at the project root:

```powershell
Get-Content .\database\setup.sql | mysql -u root -p
```

The script creates the `budget_tracker` schema and the `budgets` and
`transactions` tables, including `chroma_indexed`. The tables use
`CREATE TABLE IF NOT EXISTS`, so running the script does not change tables that
already exist. It will not add missing columns to an existing table.

While the API is running, it checks for transactions with
`chroma_indexed = FALSE` at startup and once per minute, then retries their
ChromaDB upserts using the saved transaction IDs and embeddings.
If immediate indexing fails, the request still reports the saved transaction
with `indexing_status` set to `pending`; do not submit the expense again while
the recovery loop retries it. If a pending row has no valid saved embedding,
the recovery loop regenerates and saves one before indexing it.
