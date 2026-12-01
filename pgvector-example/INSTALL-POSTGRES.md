# Installing PostgreSQL + pgvector by hand (no Docker)

Use this guide if you can't or don't want to use Docker: lab machines without admin rights to Docker, a server you already run, or simply to see what the container does for you.

You need three things, in this order:

1. **PostgreSQL server** (16 or newer recommended; pgvector supports 13+).
2. **The pgvector extension files** installed into *that* server. pgvector is a compiled extension, so it must match the Postgres major version: `postgresql-18-pgvector` for Postgres 18, and so on.
3. **The extension enabled in your database** with `CREATE EXTENSION vector;`. This step needs a **superuser** (see step 3 below).

Then you create the example's user and database, apply `db/init.sql`, and point the Python code at it.

| Your system | Fastest route | Section |
|---|---|---|
| Ubuntu / Debian | PGDG apt repository: `postgresql-18` + `postgresql-18-pgvector` | [1.1](#11-ubuntu--debian) |
| Fedora / RHEL / Rocky / Alma | PGDG yum repository: `postgresql18-server` + `pgvector_18` | [1.2](#12-fedora--rhel--rocky--alma) |
| macOS | Postgres.app (pgvector included), or Homebrew `postgresql@18` + `pgvector` | [1.3](#13-macos) |
| Windows | EDB installer + build pgvector with Visual Studio `nmake`, or use WSL2 | [1.4](#14-windows) |
| Anything else | build pgvector from source against your `pg_config` | [1.5](#15-any-system-build-pgvector-from-source) |

---

## 1. Install PostgreSQL and pgvector

### 1.1 Ubuntu / Debian

The PostgreSQL Global Development Group (PGDG) repository has every current Postgres version, with pgvector packaged for each:

```bash
sudo apt install -y postgresql-common
sudo /usr/share/postgresql-common/pgdg/apt.postgresql.org.sh     # adds the PGDG repo, press Enter
sudo apt install -y postgresql-18 postgresql-18-pgvector
sudo systemctl enable --now postgresql                            # usually already running
```

**Shortcut without the PGDG repo:** Ubuntu 24.04's own repositories have Postgres 16 with pgvector 0.6:

```bash
sudo apt install -y postgresql postgresql-16-pgvector
```

This was tested with this example and everything in it works. The only features you lose are from newer pgvector releases that the README mentions as extras: `halfvec` (0.7+) and iterative index scans (0.8+).

### 1.2 Fedora / RHEL / Rocky / Alma

```bash
# RHEL/Rocky/Alma 9 (for Fedora, pick the matching repo RPM at https://www.postgresql.org/download/linux/redhat/)
sudo dnf install -y https://download.postgresql.org/pub/repos/yum/reporpms/EL-9-x86_64/pgdg-redhat-repo-latest.noarch.rpm
sudo dnf -qy module disable postgresql          # RHEL-family only: hide the distro's older Postgres
sudo dnf install -y postgresql18-server pgvector_18
sudo /usr/pgsql-18/bin/postgresql-18-setup initdb
sudo systemctl enable --now postgresql-18
```

> On RHEL-family systems the default `pg_hba.conf` uses `ident` for TCP connections from localhost, so password logins fail with *Ident authentication failed*. See [section 5](#5-troubleshooting).

### 1.3 macOS

**Option A: Postgres.app (easiest).** Download it from <https://postgresapp.com>, drag it to Applications, open it and press **Initialize**. pgvector is already included. Add its tools to your PATH as the site explains, for example:

```bash
sudo mkdir -p /etc/paths.d && echo /Applications/Postgres.app/Contents/Versions/latest/bin | sudo tee /etc/paths.d/postgresapp
```

Postgres.app creates a superuser named after your macOS account, with no password.

**Option B: Homebrew.**

```bash
brew install postgresql@18 pgvector       # pgvector is built for postgresql@17 and @18 only
brew services start postgresql@18
echo 'export PATH="$(brew --prefix)/opt/postgresql@18/bin:$PATH"' >> ~/.zshrc && exec zsh
psql --version                            # should say 18.x
```

Homebrew also creates a superuser named after your macOS account. If you install a different Postgres version, `brew install pgvector` won't match it: build from source (section 1.5) with that version's `pg_config` first on your PATH.

### 1.4 Windows

**Option A: native.**

1. Install PostgreSQL 18 with the EDB installer from <https://www.postgresql.org/download/windows/>. Remember the password you give the `postgres` superuser. Keep the default port 5432. Make sure **Command Line Tools** is selected.
2. Install **Visual Studio 2022 Build Tools** with the *Desktop development with C++* workload. pgvector is compiled on your machine.
3. Open **x64 Native Tools Command Prompt for VS 2022** *as Administrator* and run:

   ```bat
   set "PGROOT=C:\Program Files\PostgreSQL\18"
   cd %TEMP%
   git clone --branch v0.8.6 https://github.com/pgvector/pgvector.git
   cd pgvector
   nmake /F Makefile.win
   nmake /F Makefile.win install
   ```

   This copies `vector.dll` and the SQL files into the PostgreSQL folder. No restart is needed.
4. Add `C:\Program Files\PostgreSQL\18\bin` to your PATH so `psql` works in any terminal.

**Option B: WSL2.** Install Ubuntu in WSL2 (`wsl --install -d Ubuntu`) and follow section 1.1 inside it. Ports are forwarded, so Python on Windows can still reach `localhost:5432`.

### 1.5 Any system: build pgvector from source

You need a C compiler, `make`, `git` and the Postgres **server development headers** (`postgresql-server-dev-18` on Debian/Ubuntu, `postgresql18-devel` on RHEL).

```bash
cd /tmp
git clone --branch v0.8.6 https://github.com/pgvector/pgvector.git     # check GitHub for the latest tag
cd pgvector
make                                    # uses the first pg_config on your PATH
sudo make install
# With several Postgres versions, choose one explicitly:
#   make PG_CONFIG=/usr/lib/postgresql/18/bin/pg_config && sudo make install PG_CONFIG=/usr/lib/postgresql/18/bin/pg_config
```

---

## 2. Check that the server is running

```bash
# Linux (Debian/Ubuntu packages create the "postgres" OS user)
sudo -u postgres psql -c "SELECT version();"
# macOS (Postgres.app/Homebrew: you are the superuser)
psql -d postgres -c "SELECT version();"
# Windows (asks for the postgres password you chose in the installer)
psql -U postgres -c "SELECT version();"
```

Check that the extension files were found by **this** server:

```sql
SELECT name, default_version FROM pg_available_extensions WHERE name = 'vector';
--  name  | default_version
-- vector | 0.8.6                     <- if this returns 0 rows, pgvector went to a different Postgres
```

---

## 3. Create the example's user and database, and enable pgvector

The example expects user `rag`, password `rag` and database `rag`, just like the Docker setup. Open a **superuser** session as in section 2, then run:

```sql
CREATE ROLE rag WITH LOGIN PASSWORD 'rag';
CREATE DATABASE rag OWNER rag;
\c rag
CREATE EXTENSION IF NOT EXISTS vector;     -- needs a superuser
```

Or as one shell command on Linux:

```bash
sudo -u postgres psql -v ON_ERROR_STOP=1 <<'SQL'
CREATE ROLE rag WITH LOGIN PASSWORD 'rag';
CREATE DATABASE rag OWNER rag;
\c rag
CREATE EXTENSION IF NOT EXISTS vector;
SQL
```

**Why must the superuser enable the extension?** pgvector isn't marked as a *trusted* extension, so even the database owner gets `permission denied to create extension "vector"`. In Docker this never shows up, because `POSTGRES_USER` is created as a superuser there. Enabling it once per database is enough: after that, `rag` can use the `vector` type freely.

---

## 4. Create the table and indexes, then run the example

Apply the same schema Docker would apply, as user `rag`:

```bash
cd pgvector-example
psql "postgresql://rag:rag@localhost:5432/rag" -v ON_ERROR_STOP=1 -f db/init.sql
psql "postgresql://rag:rag@localhost:5432/rag" -c '\dx' -c '\d books'
```

You should see `vector` in the extension list, and a `books` table with an `embedding vector(384)` column and the indexes `books_embedding_hnsw` and `books_topics_gin`. The `NOTICE: extension "vector" already exists, skipping` message is expected.

From here on, everything is the same as with Docker. Continue with the Python setup in the main [README, section 2.2](README.md#22-hybrid-database-in-docker-python-on-your-machine): create a virtualenv, `pip install`, `python ingest.py`, then `python search.py "…"`. The default `DATABASE_URL` (`postgresql://rag:rag@localhost:5432/rag`) already matches this setup.

To browse the data, use `psql`, pgAdmin (bundled with the Windows installer), DBeaver or the VS Code PostgreSQL extension, connected to `localhost:5432` as `rag`/`rag`. Adminer is only part of the Docker setup.

**Starting over:** `sudo -u postgres dropdb rag`, then repeat section 3.

---

## 5. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `extension "vector" is not available` / `could not open extension control file …/vector.control` | pgvector isn't installed for *this* Postgres. Check `SELECT version();` and install the package for that exact major version, or rebuild with the matching `PG_CONFIG`. |
| `permission denied to create extension "vector"` | Run `CREATE EXTENSION vector;` as a superuser (`postgres` on Linux/Windows, your account on macOS), in the `rag` database. |
| `type "vector" does not exist` | The extension was enabled in another database (often `postgres`). Connect to `rag` (`\c rag`) and enable it there. |
| `password authentication failed for user "rag"` | Wrong password, or the role wasn't created. Recreate it: `ALTER ROLE rag WITH PASSWORD 'rag';` |
| `Ident authentication failed` / `Peer authentication failed` | `pg_hba.conf` doesn't allow passwords over TCP. Find it with `SHOW hba_file;`, change the `host … 127.0.0.1/32` and `::1/128` lines to `scram-sha-256`, then `sudo systemctl reload postgresql` (or `postgresql-18`). |
| `connection refused` on port 5432 | The server isn't running (`systemctl status postgresql`, `brew services list`, Windows *Services* app), or it listens on another port: check `SHOW port;` and adjust `DATABASE_URL`. |
| `port 5432 already in use` when you later try Docker | Your manual Postgres is still running. Stop it, or start Docker on another port: `POSTGRES_PORT=5433 docker compose up -d`, with `DATABASE_URL=postgresql://rag:rag@localhost:5433/rag`. |
| `nmake` not found (Windows) | You're in a normal terminal. Use *x64 Native Tools Command Prompt for VS* as Administrator. |
| `pg_config: command not found` / `postgres.h: No such file` | The server development headers are missing: install `postgresql-server-dev-18` (Debian/Ubuntu) or `postgresql18-devel` (RHEL), or add the Postgres `bin` directory to your PATH. |

References: pgvector installation notes <https://github.com/pgvector/pgvector#installation> · PostgreSQL downloads <https://www.postgresql.org/download/>
