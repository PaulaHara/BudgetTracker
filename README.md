# BudgetTracker
An AI-powered personal finance project

BudgetTracker explores how to build Python APIs and AI agents for personal finance. 
It uses Gemini to turn natural-language expense descriptions into structured transaction details, stores transactions and budgets in MySQL, and uses ChromaDB to find past expenses by meaning rather than exact keywords. 
It also includes tools for checking spending against category budgets.

## Architecture

```mermaid
flowchart LR
    User[User] --> Browser[Browser UI]

    subgraph Compose[Docker Compose]
        subgraph App[FastAPI app container]
            API["FastAPI routes<br/>/, /api/*, /metrics"]
            Agent["Budget agent<br/>model retry and fallback"]
            Extract["Expense extraction"]
            Tools["Budget tools"]
            Embed["Embedding helper"]
            Chroma[("ChromaDB<br/>persistent vector collection")]
            Recovery["Background index recovery"]
            Telemetry["Structured JSON logs<br/>in-memory metrics"]

            API -->|/api/agent/chat| Agent
            API -->|/api/extract-and-log| Extract
            API -->|budget routes| Tools
            API -->|GET /metrics| Telemetry
            Agent -->|chat request| Gemini
            Gemini -->|automatic tool calls| Tools
            Extract -->|structured extraction| Gemini
            Extract -->|save transaction| Tools
            Tools -->|SQL read and write| MySQL
            Tools -->|generate embeddings| Embed
            Embed -->|embedding API requests| Gemini
            Tools -->|upsert or query vectors| Chroma
            Chroma -->|matching transaction IDs| Tools
            Recovery -->|find pending rows| MySQL
            Recovery -->|retry indexing| Chroma
            Agent -.->|latency, tokens, fallbacks| Telemetry
            Tools -.->|latency and SQL outcomes| Telemetry
            Embed -.->|latency and token usage| Telemetry
        end

        subgraph Database[MySQL container]
            MySQL[(budget_tracker<br/>budgets and transactions)]
        end

        MysqlVolume[(mysql_data volume)] --- MySQL
        ChromaVolume[(chroma_data volume)] --- Chroma
    end

    Browser <-->|HTTP on port 8000| API
    DbClient[Local DB client] -->|localhost:3307 to container:3306| MySQL
    Gemini[Gemini API]
```

Solid arrows show request and data flow; dashed arrows show telemetry. The app
connects to MySQL over Docker's internal network. ChromaDB runs in the app
container and persists its data in the `chroma_data` volume.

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

## Run locally without Docker

Install Python 3.13 and MySQL Server, and make sure the MySQL service is
running. From PowerShell at the project root, create the database tables:

```powershell
Get-Content .\database\setup.sql | mysql -u root -p
```

Create a virtual environment, install the dependencies, and configure the
application:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env`: set `GEMINI_API_KEY` to your Gemini API key and `MYSQL_PASSWORD`
to the password for your local MySQL `root` user. The app defaults to MySQL at
`localhost:3306`, database `budget_tracker`, using the `root` user. If your
local MySQL setup uses different connection details, set `MYSQL_HOST`,
`MYSQL_PORT`, `MYSQL_USER`, and `MYSQL_DATABASE` in `.env` as well.

Start the API and frontend:

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open [http://localhost:8000](http://localhost:8000) or
[http://localhost:8000/docs](http://localhost:8000/docs). Stop the local
server with `Ctrl+C`. MySQL and ChromaDB data are stored on your computer;
running without Docker does not use the Docker `mysql_data` volume.

## Run with Docker

Install and start Docker Desktop, then open PowerShell in the project folder.
If you do not already have a `.env` file, create one and add:

 - GEMINI_API_KEY=replace_with_your_Gemini_API_key
 - MYSQL_PASSWORD=change_this_local_password

Set `GEMINI_API_KEY` to your Gemini API key and
`MYSQL_PASSWORD` to a local development password. 

If `.env` already exists, add or update those two values without overwriting your existing key.

Build and start the API and MySQL database:

```powershell
docker compose up --build
```

Open [http://localhost:8000](http://localhost:8000) for the app or
[http://localhost:8000/docs](http://localhost:8000/docs) for the API docs.
The first startup initializes the `budget_tracker` schema from
`database/setup.sql`. MySQL data and Chroma data are stored in Docker volumes
and survive container restarts.

Stop the containers with `Ctrl+C`, or run `docker compose down` in another
PowerShell window. This stops and removes the containers but preserves the
database and Chroma volumes.

## Observability

The app writes structured JSON events for model and tool-call latency, available
Gemini token usage, model fallback triggers, and SQL commit/rollback outcomes.
With Docker, view the events using:

```powershell
docker compose logs -f app
```

`GET /metrics` returns an aggregate JSON snapshot of counters, latency
summaries, and token totals. These metrics are held in process memory, so they
reset when the app restarts and are not shared across multiple app replicas.
The endpoint is intended for local development; restrict access or add
authentication before exposing it in a production deployment.
