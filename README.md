# Agentic AI System — SNA Cloud Assignment

A basic **Agentic AI application** deployed on a cloud Linux server
(Microsoft Azure VM, Ubuntu Server 24.04). The agent receives a user
instruction, decides which **tools** to use, runs them on the server,
and returns a final answer. Every request and answer is stored in
**PostgreSQL**.

## Architecture

```
User browser
    |  HTTP port 80 (public)
    v
Nginx (reverse proxy)
    |  127.0.0.1:8000 (private, localhost only)
    v
FastAPI app (app.py, run by systemd as non-root user "agentapp")
    |-- LLM API (OpenAI-compatible: OpenAI / Groq / Gemini / OpenRouter)
    |-- Tools executed locally on the VM:
    |     1. calculator       safe arithmetic (no eval of arbitrary code)
    |     2. current_datetime date/time in a timezone (default Asia/Karachi)
    |     3. weather          current weather via Open-Meteo (free, no key)
    |     4. system_info      CPU, memory, disk, uptime of this VM
    `-- PostgreSQL (localhost:5432, database "agentic_ai")
          table agent_history: id, user_request, agent_response,
                               tools_used, created_at
```

### How the agent loop works

1. The user sends an instruction (`POST /chat`).
2. The app sends it to the LLM together with the tool descriptions.
3. The LLM either answers directly, or asks for a tool call
   (tool name + arguments) — this is **tool calling / function calling**.
4. The app runs the tool on the VM and sends the result back to the LLM.
5. The LLM writes the final answer; the app stores the request, answer
   and tools used in `agent_history` and returns them as JSON.

Only ports **22 (SSH, restricted), 80 and 443** are public. The app
port (8000) and the database port (5432) listen on localhost only.

## Files

| File | Purpose |
|---|---|
| `app.py` | The whole application: agent loop, tools, API, web page |
| `requirements.txt` | Python packages (FastAPI, Uvicorn, OpenAI SDK, psycopg2, …) |
| `.env.example` | Example configuration — copy to `.env`, add your own key |
| `setup_db.sql` | Creates the database, least-privilege user and history table |
| `agentic-ai.service` | systemd unit (runs Uvicorn as non-root `agentapp`) |
| `nginx-agentic-ai.conf` | Nginx reverse proxy: port 80 → 127.0.0.1:8000 |
| `backup-db.sh` | Dated `pg_dump` backup of the database (7-day retention) |
| `.gitignore` | Keeps `.env`, `venv/` and `backups/` out of Git |

## Environment variables

All configuration and secrets come from environment variables (`.env`
file on the VM, `chmod 600`). **No API key or password is in the code.**

| Variable | Meaning | Example |
|---|---|---|
| `LLM_API_KEY` | Your own LLM API key | *(set on the VM only)* |
| `LLM_BASE_URL` | Provider API base URL | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| `LLM_MODEL` | Tool-capable model name | `gemini-3.5-flash-lite` |
| `DB_HOST` | PostgreSQL host | `localhost` |
| `DB_PORT` | PostgreSQL port | `5432` |
| `DB_NAME` | Database name | `agentic_ai` |
| `DB_USER` | Database user | `agent_user` |
| `DB_PASSWORD` | Database password | *(must match `setup_db.sql`)* |

Provider examples (change only these three values in `.env`):

- **Groq:** `LLM_BASE_URL=https://api.groq.com/openai/v1`,
  `LLM_MODEL=llama-3.3-70b-versatile`
- **OpenAI:** `LLM_BASE_URL=https://api.openai.com/v1`,
  `LLM_MODEL=gpt-4o-mini`
- **Gemini (used in this project):** `LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/`,
  `LLM_MODEL=gemini-3.5-flash-lite` (fallback: `gemini-3.8-flash`).
  Do not use `gemini-2.0-flash` or `gemini-2.5-flash` — both are discontinued.

The model **must support tool calling**. If it does not, the app replies
with a clear message asking for a tool-capable model instead of crashing.

## Run locally (for testing)

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then edit .env and add your own API key
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. If PostgreSQL is not running locally, the
app still starts; history is simply not stored until the database is up.

## Deploy on the Azure VM (Ubuntu 24.04)

Assumes Nginx is already installed and you are logged in over SSH.

```bash
# 1. Install Python venv support and PostgreSQL
sudo apt update
sudo apt install -y python3-venv python3-pip postgresql

# 2. Create a non-root user to run the app
sudo useradd --system --create-home --shell /usr/sbin/nologin agentapp

# 3. Copy the app to /opt and give ownership to agentapp
sudo mkdir -p /opt/agentic-ai-app
sudo cp -r app.py requirements.txt .env.example setup_db.sql \
           agentic-ai.service nginx-agentic-ai.conf backup-db.sh \
           /opt/agentic-ai-app/
sudo chown -R agentapp:agentapp /opt/agentic-ai-app

# 4. Create the virtual environment and install packages
sudo -u agentapp python3 -m venv /opt/agentic-ai-app/venv
sudo -u agentapp /opt/agentic-ai-app/venv/bin/pip install \
    -r /opt/agentic-ai-app/requirements.txt

# 5. Create the database (edit the password in setup_db.sql first!)
sudo nano /opt/agentic-ai-app/setup_db.sql   # change CHANGE_ME_STRONG_PASSWORD
sudo -u postgres psql -f /opt/agentic-ai-app/setup_db.sql

# 6. Create .env with your own API key and the same DB password
sudo -u agentapp cp /opt/agentic-ai-app/.env.example /opt/agentic-ai-app/.env
sudo nano /opt/agentic-ai-app/.env
sudo chmod 600 /opt/agentic-ai-app/.env
sudo chown agentapp:agentapp /opt/agentic-ai-app/.env

# 7. Install and start the systemd service
sudo cp /opt/agentic-ai-app/agentic-ai.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now agentic-ai
systemctl status agentic-ai
curl http://127.0.0.1:8000/health

# 8. Put Nginx in front of the app (public port 80)
sudo cp /opt/agentic-ai-app/nginx-agentic-ai.conf /etc/nginx/sites-available/agentic-ai
sudo ln -s /etc/nginx/sites-available/agentic-ai /etc/nginx/sites-enabled/
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl reload nginx
```

Then open `http://<VM-PUBLIC-IP>/` in a browser.

### Firewall (UFW)

```bash
sudo ufw allow OpenSSH
sudo ufw allow 'Nginx Full'
sudo ufw enable
sudo ufw status
```

Ports 8000 and 5432 are **not** opened: the app and database are only
reachable from the VM itself. In Azure, the NSG likewise allows only
22 (restricted to your IP), 80 and 443.

### Database backup and recovery

```bash
chmod +x /opt/agentic-ai-app/backup-db.sh
sudo -u agentapp /opt/agentic-ai-app/backup-db.sh
ls -l /opt/agentic-ai-app/backups/
```

Optional daily backup at 02:00 via cron (`sudo crontab -u agentapp -e`):

```
0 2 * * * /opt/agentic-ai-app/backup-db.sh
```

Restore a backup (as the PostgreSQL admin user):

```bash
sudo -u postgres psql -d agentic_ai \
  -f /opt/agentic-ai-app/backups/agentic_ai_YYYY-MM-DD_HHMMSS.sql
```

## API

| Endpoint | Description |
|---|---|
| `GET /` | Web interface (chat box, examples, recent history) |
| `GET /health` | `{"status": "ok", "model": ..., "database": "connected"}` |
| `POST /chat` | Body `{"message": "..."}` → `{"response": "...", "tools_used": [...]}` |
| `GET /history?limit=20` | Recent rows from `agent_history` |

## Example test prompts (one per tool)

- **Calculator:** `What is (125 * 8) + 340?`
- **Date/time:** `What is the current date and time in Pakistan?`
- **Weather:** `What is the weather in Hyderabad, Pakistan right now?`
- **System info:** `Show me the system information of this server: CPU, memory, disk and uptime.`
- **Two tools in one instruction:** `What is the weather in Karachi, and what is 15% of 2400?`

## Security notes

- Secrets live only in `.env` (mode `600`, owned by `agentapp`) and are
  excluded from Git by `.gitignore`. Never commit a real API key.
- The app runs as a non-root user under systemd with basic hardening
  (`NoNewPrivileges`, `ProtectHome`, `ProtectSystem=full`).
- SSH uses key-based authentication; the NSG restricts port 22 to the
  administrator's IP address.
- The database user `agent_user` has least privilege: connect to one
  database, `SELECT`/`INSERT` on `agent_history` only.
- The calculator tool parses arithmetic with Python's `ast` module and
  rejects everything except numbers and `+ - * / // % ** ( )` — it never
  evaluates arbitrary code.
- If the database is temporarily down, the app logs the error and keeps
  serving answers; history rows are stored again once it recovers.
