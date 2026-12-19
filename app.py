"""
Agentic AI application for the SNA cloud assignment.

How it works (the short version):
1. The user sends an instruction from the web page (POST /chat).
2. The instruction goes to an LLM API together with a list of "tools"
   (calculator, date/time, weather, VM system info).
3. The LLM decides whether a tool is needed and, if so, which one and
   with what arguments. This is called tool calling / function calling.
4. This app runs the tool locally on the VM and sends the result back
   to the LLM, which then writes the final answer.
5. Every request, answer and the tools used are stored in PostgreSQL
   (table: agent_history) and can be seen on the /history endpoint.

All secrets (LLM API key, database password) come from environment
variables loaded from a .env file. No secret is written in this code.
"""

import ast
import json
import logging
import math
import operator
import os
import platform
import shutil
from contextlib import asynccontextmanager
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

# The OpenAI SDK is used as a generic client: OpenAI, Groq, Gemini
# (OpenAI-compatible endpoint) and OpenRouter all speak the same API,
# so only LLM_BASE_URL / LLM_API_KEY / LLM_MODEL in .env need to change.
try:
    from openai import OpenAI
except ImportError:  # app still starts; /chat explains what is missing
    OpenAI = None

# PostgreSQL driver. Optional at import time so a missing driver or a
# stopped database never stops the whole web app from starting.
try:
    import psycopg2
    from psycopg2.extras import RealDictCursor
except ImportError:
    psycopg2 = None
    RealDictCursor = None

load_dotenv()  # read .env into environment variables (local/VM file only)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("agentic-ai")

# ---------------------------------------------------------------------------
# Configuration from environment variables (see .env.example)
# ---------------------------------------------------------------------------
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("DB_NAME", "agentic_ai")
DB_USER = os.getenv("DB_USER", "agent_user")
DB_PASSWORD = os.getenv("DB_PASSWORD", "")

MAX_TOOL_ROUNDS = 5  # safety limit so the agent loop can never run forever


# ---------------------------------------------------------------------------
# Tools: small local functions the LLM is allowed to ask us to run.
# Each tool returns a plain dictionary that is sent back to the LLM.
# ---------------------------------------------------------------------------

# --- Tool 1: calculator (safe arithmetic, no eval of arbitrary code) -------
_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node):
    """Evaluate one node of a parsed arithmetic expression, safely."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 10:
            raise ValueError("Exponent is too large.")
        return _ALLOWED_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](_eval_node(node.operand))
    # Anything else (names, function calls, strings, ...) is rejected.
    raise ValueError("Only numbers and + - * / // % ** ( ) are allowed.")


def tool_calculator(expression: str) -> dict:
    """Calculate an arithmetic expression, e.g. '(25 * 4) + 10'."""
    if len(expression) > 200:
        return {"error": "Expression is too long."}
    try:
        result = _eval_node(ast.parse(expression, mode="eval"))
    except ZeroDivisionError:
        return {"error": "Division by zero is not possible."}
    except (ValueError, SyntaxError) as exc:
        return {"error": f"Could not calculate that: {exc}"}
    if isinstance(result, float) and not math.isfinite(result):
        return {"error": "Result is not a finite number."}
    return {"expression": expression, "result": result}


# --- Tool 2: current date and time -----------------------------------------
def tool_current_datetime(timezone: str = "Asia/Karachi") -> dict:
    """Return the current date/time in a timezone (default: Pakistan)."""
    try:
        tz = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError):
        return {"error": f"Unknown timezone: {timezone}"}
    now = datetime.now(tz)
    return {
        "timezone": timezone,
        "date": now.strftime("%Y-%m-%d"),
        "day": now.strftime("%A"),
        "time": now.strftime("%H:%M:%S"),
    }


# --- Tool 3: weather via Open-Meteo (free API, no key needed) --------------
_WEATHER_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Fog", 51: "Light drizzle", 53: "Drizzle",
    55: "Dense drizzle", 61: "Light rain", 63: "Rain", 65: "Heavy rain",
    71: "Light snow", 73: "Snow", 75: "Heavy snow", 80: "Rain showers",
    81: "Rain showers", 82: "Violent rain showers", 95: "Thunderstorm",
}


def tool_weather(city: str) -> dict:
    """Get the current weather for a city using the Open-Meteo API."""
    try:
        # Step 1: turn the city name into latitude/longitude.
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=10,
        )
        geo.raise_for_status()
        places = geo.json().get("results") or []
        if not places:
            return {"error": f"City not found: {city}"}
        place = places[0]

        # Step 2: ask for the current weather at those coordinates.
        forecast = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": place["latitude"],
                "longitude": place["longitude"],
                "current": "temperature_2m,relative_humidity_2m,weather_code,wind_speed_10m",
                "timezone": "auto",
            },
            timeout=10,
        )
        forecast.raise_for_status()
        current = forecast.json().get("current", {})
    except requests.RequestException as exc:
        return {"error": f"Weather service could not be reached: {exc}"}

    code = current.get("weather_code")
    return {
        "city": place.get("name"),
        "country": place.get("country"),
        "temperature_celsius": current.get("temperature_2m"),
        "humidity_percent": current.get("relative_humidity_2m"),
        "wind_speed_kmh": current.get("wind_speed_10m"),
        "condition": _WEATHER_CODES.get(code, f"Weather code {code}"),
        "observed_at": current.get("time"),
    }


# --- Tool 4: system information of this VM (sysadmin theme) ----------------
def tool_system_info() -> dict:
    """Report CPU, memory, disk and uptime of the server running this app."""
    info = {
        "hostname": platform.node(),
        "operating_system": f"{platform.system()} {platform.release()}",
        "cpu_cores": os.cpu_count(),
    }
    try:
        info["load_average_1min"] = round(os.getloadavg()[0], 2)
    except (OSError, AttributeError):
        pass

    # Memory figures come from /proc/meminfo on Linux.
    try:
        meminfo = {}
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                key, _, rest = line.partition(":")
                meminfo[key.strip()] = int(rest.split()[0])  # value in kB
        total_mb = meminfo["MemTotal"] // 1024
        available_mb = meminfo["MemAvailable"] // 1024
        info["memory_total_mb"] = total_mb
        info["memory_available_mb"] = available_mb
        info["memory_used_percent"] = round(100 * (1 - available_mb / total_mb), 1)
    except (OSError, KeyError, ValueError, IndexError):
        pass

    disk = shutil.disk_usage("/")
    info["disk_total_gb"] = round(disk.total / 1e9, 1)
    info["disk_free_gb"] = round(disk.free / 1e9, 1)
    info["disk_used_percent"] = round(100 * disk.used / disk.total, 1)

    try:
        with open("/proc/uptime", encoding="utf-8") as fh:
            uptime_seconds = float(fh.read().split()[0])
        info["uptime_hours"] = round(uptime_seconds / 3600, 2)
    except (OSError, ValueError, IndexError):
        pass

    return info


# Registry: tool name -> the Python function that runs it.
TOOL_FUNCTIONS = {
    "calculator": tool_calculator,
    "current_datetime": tool_current_datetime,
    "weather": tool_weather,
    "system_info": tool_system_info,
}

# Tool descriptions sent to the LLM. The LLM reads these to decide
# which tool fits the user's instruction and what arguments to pass.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Calculate an arithmetic expression with + - * / // % ** and parentheses.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The expression to calculate, e.g. '(25 * 4) + 10'",
                    }
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "current_datetime",
            "description": "Get the current date and time, optionally in a named timezone.",
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone": {
                        "type": "string",
                        "description": "IANA timezone name, e.g. 'Asia/Karachi' or 'Europe/London'",
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Get the current weather (temperature, humidity, wind, condition) for a city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. 'Hyderabad' or 'Karachi'"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "system_info",
            "description": "Get CPU, memory, disk and uptime information of the cloud server (VM) running this agent.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

SYSTEM_PROMPT = (
    "You are a helpful AI agent running on a cloud Linux server for a "
    "university Systems and Network Administration assignment. Use the "
    "provided tools whenever the user asks for a calculation, the current "
    "date/time, weather, or information about this server. Answer clearly "
    "and briefly, and mention the tool result you used."
)


# ---------------------------------------------------------------------------
# Database (PostgreSQL): store every request and answer in agent_history.
# All database work is wrapped so that a stopped database is logged but
# never crashes the web app.
# ---------------------------------------------------------------------------
def get_db_connection():
    """Open a new PostgreSQL connection using the DB_* environment vars."""
    if psycopg2 is None:
        raise RuntimeError("psycopg2 driver is not installed")
    return psycopg2.connect(
        host=DB_HOST,
        port=DB_PORT,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASSWORD,
        connect_timeout=3,
    )


def ensure_history_table() -> None:
    """Create agent_history if it does not exist yet (safe to re-run)."""
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT 1 FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_name = 'agent_history'"
                )
                if cur.fetchone() is None:
                    cur.execute(
                        """
                        CREATE TABLE agent_history (
                            id SERIAL PRIMARY KEY,
                            user_request TEXT NOT NULL,
                            agent_response TEXT NOT NULL,
                            tools_used TEXT NOT NULL DEFAULT '',
                            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
                        )
                        """
                    )
                    logger.info("Created table agent_history")
    except Exception as exc:  # DB down / no permission: log, do not crash
        logger.warning("Database check failed (app will still run): %s", exc)


def save_history(user_request: str, agent_response: str, tools_used: list) -> None:
    """Insert one row into agent_history; failures are only logged."""
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO agent_history (user_request, agent_response, tools_used) "
                    "VALUES (%s, %s, %s)",
                    (user_request, agent_response, ", ".join(tools_used)),
                )
    except Exception as exc:
        logger.warning("Could not save history row: %s", exc)


def fetch_history(limit: int = 20) -> list:
    """Return the most recent history rows (empty list if DB is down)."""
    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    "SELECT id, user_request, agent_response, tools_used, created_at "
                    "FROM agent_history ORDER BY id DESC LIMIT %s",
                    (limit,),
                )
                rows = cur.fetchall()
        for row in rows:  # make timestamps JSON-friendly
            if row.get("created_at") is not None:
                row["created_at"] = row["created_at"].isoformat()
        return rows
    except Exception as exc:
        logger.warning("Could not read history: %s", exc)
        return []


# ---------------------------------------------------------------------------
# The agent loop: LLM -> (optional tool calls -> run tools -> LLM) -> answer
# ---------------------------------------------------------------------------
def run_agent(user_message: str) -> tuple:
    """Run one instruction through the LLM + tools. Returns (answer, tools_used)."""
    if OpenAI is None:
        return ("The 'openai' Python package is not installed on the server. "
                "Install the requirements and restart the service."), []
    if not LLM_API_KEY or LLM_API_KEY == "put-your-key-here":
        return ("No LLM API key is configured. Set LLM_API_KEY (and LLM_BASE_URL / "
                "LLM_MODEL for your provider) in the .env file and restart the service."), []

    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    tools_used = []

    for _round in range(MAX_TOOL_ROUNDS):
        try:
            completion = client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
        except Exception as exc:
            text = str(exc).lower()
            if "tool" in text or "function" in text:
                # The chosen model/provider does not support tool calling.
                return (
                    f"The model '{LLM_MODEL}' does not seem to support tool calling, "
                    "which this agent needs. Choose a tool-capable model in .env "
                    "(for example llama-3.3-70b-versatile on Groq, or gpt-4o-mini "
                    "on OpenAI) and restart the service."
                ), tools_used
            logger.warning("LLM API error: %s", exc)
            return (f"The LLM API returned an error: {exc}. "
                    "Check LLM_BASE_URL, LLM_MODEL and that the API key in .env is valid."), tools_used

        message = completion.choices[0].message

        # No tool requested -> this is the final answer.
        if not message.tool_calls:
            return (message.content or "(The model returned an empty answer.)"), tools_used

        # The LLM asked for one or more tools: run each one locally and
        # send the results back so the LLM can write the final answer.
        messages.append(message.model_dump(exclude_none=True))
        for tool_call in message.tool_calls:
            name = tool_call.function.name
            try:
                arguments = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            function = TOOL_FUNCTIONS.get(name)
            if function is None:
                result = {"error": f"Unknown tool: {name}"}
            else:
                try:
                    result = function(**arguments)
                except TypeError as exc:  # wrong arguments from the model
                    result = {"error": f"Bad arguments for {name}: {exc}"}
                except Exception as exc:  # a tool must never crash the app
                    logger.warning("Tool %s failed: %s", name, exc)
                    result = {"error": f"Tool {name} failed: {exc}"}
            tools_used.append(name)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": json.dumps(result),
                }
            )
        # Loop again: the LLM now sees the tool results.

    return ("The agent needed too many tool steps and stopped. "
            "Please try a simpler instruction."), tools_used


# ---------------------------------------------------------------------------
# Web application (FastAPI): web page at /, API at /chat and /history
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_history_table()  # check/create the table once at startup
    yield


app = FastAPI(title="Agentic AI System", lifespan=lifespan)


class ChatRequest(BaseModel):
    message: str


@app.get("/health")
def health():
    """Simple health check: is the app up, and can it reach the database?"""
    database = "unavailable"
    try:
        with get_db_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        database = "connected"
    except Exception:
        pass
    return {"status": "ok", "model": LLM_MODEL, "database": database}


@app.post("/chat")
def chat(request: ChatRequest):
    """API endpoint: send an instruction, get the agent's answer."""
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message must not be empty.")
    answer, tools_used = run_agent(message)
    save_history(message, answer, tools_used)  # store request + result
    return {"response": answer, "tools_used": tools_used}


@app.get("/history")
def history(limit: int = 20):
    """Return recent agent history rows from PostgreSQL."""
    limit = max(1, min(limit, 100))
    return {"history": fetch_history(limit)}


# One simple page: chat box, example prompts, answer area, recent history.
# Plain HTML/CSS/JS - no build step, works behind the Nginx reverse proxy.
HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agentic AI System - SNA Assignment</title>
<style>
  body { font-family: Arial, sans-serif; margin: 0; background: #f4f6f8; color: #1c2733; }
  .wrap { max-width: 820px; margin: 0 auto; padding: 24px 16px 48px; }
  h1 { font-size: 24px; margin-bottom: 4px; }
  .sub { color: #5a6b7a; margin-top: 0; }
  .card { background: #fff; border: 1px solid #dbe2e8; border-radius: 10px;
          padding: 16px; margin-top: 16px; }
  textarea { width: 100%; box-sizing: border-box; min-height: 64px; padding: 10px;
             border: 1px solid #c4d0da; border-radius: 8px; font-size: 15px; }
  button { background: #1463b8; color: #fff; border: 0; border-radius: 8px;
           padding: 10px 18px; font-size: 15px; cursor: pointer; margin-top: 10px; }
  button:disabled { background: #8fb3d9; cursor: wait; }
  .examples button { background: #e8f0f8; color: #1463b8; margin: 6px 6px 0 0;
                     padding: 6px 10px; font-size: 13px; }
  #answer { white-space: pre-wrap; line-height: 1.5; }
  .tools { color: #1463b8; font-size: 13px; margin-top: 8px; }
  .hist-item { border-top: 1px solid #e3e9ef; padding: 10px 0; }
  .hist-item:first-child { border-top: 0; }
  .hist-q { font-weight: bold; }
  .hist-meta { color: #5a6b7a; font-size: 12px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>Agentic AI System</h1>
  <p class="sub">Systems and Network Administration assignment - AI agent with tools,
     running on a cloud Linux server. Ask it to calculate, tell the time, check
     weather, or report this server's system information.</p>

  <div class="card">
    <textarea id="message" placeholder="Type an instruction for the agent..."></textarea>
    <div class="examples">
      <button onclick="ask('What is (125 * 8) + 340?')">Calculator example</button>
      <button onclick="ask('What is the current date and time in Pakistan?')">Date/time example</button>
      <button onclick="ask('What is the weather in Hyderabad, Pakistan right now?')">Weather example</button>
      <button onclick="ask('Show me the system information of this server: CPU, memory, disk and uptime.')">System info example</button>
    </div>
    <button id="send" onclick="send()">Ask the agent</button>
  </div>

  <div class="card">
    <strong>Agent answer</strong>
    <p id="answer">No question asked yet.</p>
    <p class="tools" id="tools"></p>
  </div>

  <div class="card">
    <strong>Recent history (stored in PostgreSQL)</strong>
    <div id="history"><p class="hist-meta">Loading...</p></div>
  </div>
</div>

<script>
function ask(text) {
  document.getElementById('message').value = text;
  send();
}

async function send() {
  const box = document.getElementById('message');
  const answer = document.getElementById('answer');
  const tools = document.getElementById('tools');
  const button = document.getElementById('send');
  const message = box.value.trim();
  if (!message) { answer.textContent = 'Please type an instruction first.'; return; }
  button.disabled = true;
  answer.textContent = 'Agent is working...';
  tools.textContent = '';
  try {
    const res = await fetch('/chat', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({message: message})
    });
    const data = await res.json();
    answer.textContent = data.response || data.detail || 'No answer returned.';
    if (data.tools_used && data.tools_used.length) {
      tools.textContent = 'Tools used: ' + data.tools_used.join(', ');
    }
  } catch (err) {
    answer.textContent = 'Could not reach the agent API: ' + err;
  }
  button.disabled = false;
  loadHistory();
}

async function loadHistory() {
  const el = document.getElementById('history');
  try {
    const res = await fetch('/history?limit=10');
    const data = await res.json();
    if (!data.history || !data.history.length) {
      el.innerHTML = '<p class="hist-meta">No history yet (or database is unavailable).</p>';
      return;
    }
    el.innerHTML = data.history.map(function (row) {
      const div = document.createElement('div');
      div.className = 'hist-item';
      const q = document.createElement('div'); q.className = 'hist-q';
      q.textContent = row.user_request;
      const a = document.createElement('div'); a.textContent = row.agent_response;
      const m = document.createElement('div'); m.className = 'hist-meta';
      m.textContent = (row.created_at || '') +
        (row.tools_used ? ' | tools: ' + row.tools_used : '');
      div.appendChild(q); div.appendChild(a); div.appendChild(m);
      return div.outerHTML;
    }).join('');
  } catch (err) {
    el.innerHTML = '<p class="hist-meta">History could not be loaded.</p>';
  }
}

loadHistory();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def home():
    """Serve the one-page web interface."""
    return HTML_PAGE


if __name__ == "__main__":
    # Local testing only. On the VM, systemd runs uvicorn (see README).
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
