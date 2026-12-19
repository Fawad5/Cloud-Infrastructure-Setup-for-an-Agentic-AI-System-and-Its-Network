-- setup_db.sql
-- Creates the database and a least-privilege user for the Agentic AI app.
--
-- HOW TO RUN (on the VM, after installing PostgreSQL):
--   1. Edit the password below (CHANGE_ME_STRONG_PASSWORD) to your own
--      strong password. Use the SAME password as DB_PASSWORD in .env.
--   2. Run:  sudo -u postgres psql -f setup_db.sql
--
-- Least privilege: agent_user can only connect to this one database and
-- only SELECT / INSERT rows in agent_history. It cannot create, alter or
-- drop tables, and cannot delete history.

-- 1. Application database
CREATE DATABASE agentic_ai;

-- 2. Application user (CHANGE the password before running!)
CREATE USER agent_user WITH PASSWORD 'CHANGE_ME_STRONG_PASSWORD';

-- 3. Only agent_user may connect; the public has no access
REVOKE ALL ON DATABASE agentic_ai FROM PUBLIC;
GRANT CONNECT ON DATABASE agentic_ai TO agent_user;

-- 4. Switch into the new database for the table setup
\c agentic_ai

-- 5. Lock down the public schema, then allow agent_user to use it
REVOKE ALL ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA public TO agent_user;

-- 6. History table: every user request, agent answer and tools used
CREATE TABLE IF NOT EXISTS agent_history (
    id             SERIAL PRIMARY KEY,
    user_request   TEXT NOT NULL,
    agent_response TEXT NOT NULL,
    tools_used     TEXT NOT NULL DEFAULT '',
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 7. Least-privilege table access: read + insert only (no UPDATE/DELETE)
GRANT SELECT, INSERT ON TABLE agent_history TO agent_user;
GRANT USAGE, SELECT ON SEQUENCE agent_history_id_seq TO agent_user;
