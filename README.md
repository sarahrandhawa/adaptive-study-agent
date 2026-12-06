# Adaptive Study Agent

Adaptive Study Agent turns a student's PDF and TXT course materials into grounded answers and short-answer practice. Each private course has its own materials, question bank, and progress dashboard. Practice reuses saved questions or generates a new one based on the student's recorded performance.

## Run locally

Use Python 3.12 and a development Postgres database, Pinecone index, and OpenAI project.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
cp .env.example .env
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
```

Fill in the local configuration files. Apply [schema.sql](schema.sql) to a fresh database. For an existing database, follow the migration instructions below. Provision a 1536-dimensional cosine Pinecone index for the default embedding model, or enable index creation in the API settings.

Run each command in its own terminal with the virtual environment activated.

```sh
python -m uvicorn main:app --host 127.0.0.1 --port 8000
python -m streamlit run rag_ui.py
```

Open the UI at `http://localhost:8501`. Register `http://localhost:8501/oauth2callback` with the local Google OAuth client. The Streamlit UI uses Google OIDC even in local development. For direct local API calls, `ALLOW_DEV_USER=true` enables the fallback development identity.

### Configuration

| Setting | Used by | Purpose and defaults |
|---|---|---|
| `OPENAI_API_KEY` | API | OpenAI chat and embeddings |
| `CHAT_MODEL` | API | Q&A model, defaults to `gpt-5-mini`. Supported pricing entries are `gpt-5-mini` and `gpt-4o`. |
| `STUDY_MODEL` | API | Quiz generation and grading model, defaults to `gpt-4o-mini` |
| `DATABASE_URL` | API, purge script | PostgreSQL connection string |
| `PINECONE_API_KEY`, `PINECONE_INDEX_NAME` | API, purge script | Vector credentials and index name |
| `OPENAI_EMBEDDING_MODEL` | API | Defaults to `text-embedding-3-small`. Use a compatible index and re-embed documents before changing models. |
| `PINECONE_AUTO_CREATE_INDEX` | API | Defaults to false. Auto-creation uses a 1536-dimensional cosine index. |
| `PINECONE_CLOUD`, `PINECONE_REGION` | API | Auto-creation defaults to `aws` and `us-east-1` |
| `INGEST_CHUNK_SIZE`, `INGEST_CHUNK_OVERLAP` | API | Defaults to 800 and 100 characters |
| `API_SHARED_SECRET` | API, UI | Matching secret for Streamlit-to-API requests. Required in production. |
| `ALLOW_DEV_USER` | API | Defaults to false. Enable only for direct local API use. |
| `APP_ENV`, `RENDER` | API | `APP_ENV=production` or `RENDER=true` enables production startup checks |
| `RAG_API_URL` | UI | API base URL, defaults to `http://127.0.0.1:8000` |
| `[auth]` | UI | Streamlit secrets for Google OIDC. Configure the callback URI, cookie secret, client ID, client secret, and Google metadata URL. |
| `TEST_DATABASE_URL` | Tests | Optional connection string for a disposable local Postgres |

The API reads process settings and the local `.env` file. The UI reads API settings from its process environment or Streamlit secrets. See the [API example](.env.example) and [Streamlit example](.streamlit/secrets.toml.example).

## Architecture

| Responsibility | Modules |
|---|---|
| Google sign-in, PDF/TXT extraction, course and practice screens | `rag_ui.py`, `ui_views.py` |
| HTTP contracts, authentication, course ownership checks | `main.py`, `users.py`, `courses.py` |
| Document ingestion, retrieval, deletion and vector cleanup | `ingest.py`, `retrieve.py`, `sources.py`, `documents.py`, `vectorstore.py` |
| Grounded answers, quiz generation and grading | `rag.py`, `main.py`, `study.py` |
| Topics, adaptive selection, question bank and progress | `memory_store.py`, `adaptive.py`, `study.py`, `questions.py`, `progress.py` |
| PostgreSQL connection, schema and migrations | `db.py`, `schema.sql`, `migrations/` |

See [the architecture guide](docs/architecture.md) for retrieval, scoring, persistence, and source integrity details. The API reference is available at `/docs` on the running FastAPI service.

| Method and path | Purpose |
|---|---|
| `GET /health` | Liveness |
| `GET /courses`, `POST /courses`, `DELETE /courses/{course_id}` | List, create and archive courses |
| `POST /ingest`, `GET /documents`, `DELETE /documents/{document_id}` | Add, list and delete course materials |
| `POST /ask`, `POST /quiz`, `POST /grade` | Grounded Q&A, next question and answer submission |
| `GET /questions`, `GET /question-bank` | Course question history and revision bank |
| `GET /progress`, `GET /courses/{course_id}/progress` | Overall and per-course progress |

Application endpoints other than `/health` authenticate the caller. In production the API requires the shared key and a Google subject from the trusted Streamlit server.

## Testing

```sh
python -m pytest
python -m pytest --cov --cov-report=term-missing
```

The default suite disables dotenv loading and blocks external services. It exercises API contracts, authorization, retrieval, grading, duplicate submissions, progress, and Streamlit views using fakes. To run real-SQL tests, point `TEST_DATABASE_URL` at a disposable local PostgreSQL instance and run `python -m pytest -m postgres`. The fixture accepts loopback hosts and creates and drops temporary schemas.

[Historical testing reports](docs/testing-history.md) record earlier verification. [Study evaluation datasets](evals/golden/README.md) are retained for manual evaluation.

## Deployment

The existing layout uses a FastAPI service on Render, a separate Streamlit app with Google OIDC, Supabase PostgreSQL, and Pinecone. Install `requirements.txt` on both services. Start the API with `uvicorn main:app --host 0.0.0.0 --port "$PORT"` and configure `/health` for liveness. Use `rag_ui.py` as the Streamlit app entry point.

Set the UI's API URL to the HTTPS service address and configure its hosted `/oauth2callback` URI in Google. Set the same `API_SHARED_SECRET` on both services. Keep `ALLOW_DEV_USER` false and set `APP_ENV=production` if the hosting platform does not supply `RENDER=true`.

Apply forward migrations in order before deploying code that uses them. Fresh databases use `schema.sql`, which includes the current schema.

1. `001_attempts_submission_id.sql` adds the optional submission ID and unique per-user index.
2. `002_unique_course_names.sql` enforces normalized active course names per user. Check for existing duplicate names before applying it.
3. `003_document_vector_purge.sql` adds a purge timestamp and pending-purge index and backfills previously retired documents as purged.

Run `python scripts/purge_deleted_vectors.py` to list pending purges. Pass `--apply` to retry them using the configured database and Pinecone index. Keep the transaction-scoped advisory lock in the grading path so it works with transaction-mode PostgreSQL poolers.
