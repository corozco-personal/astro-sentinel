"""
Safe logger for concurrent environments, IntelliJ IDEA console, and background processes.
Emits timestamped INFO logs with thread names and prevents closed-stdout errors.
"""
from collections import deque
from datetime import datetime
import logging
import sys
import threading
from pathlib import Path

LOG_FILE = Path(__file__).resolve().parent.parent / "outputs" / "scanner.log"
LOG_FILE.parent.mkdir(exist_ok=True)
_LOG_BUFFER: deque[str] = deque(maxlen=400)
_LOG_LOCK = threading.Lock()


def get_recent_logs(limit: int = 200) -> list[str]:
    """Return the most recent in-memory log lines for the live web terminal."""
    with _LOG_LOCK:
        items = list(_LOG_BUFFER)
    return items[-limit:]


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging in INFO mode with timestamps and thread names."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] [%(threadName)s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    logging.getLogger("werkzeug").setLevel(logging.WARNING)


def safe_print(*args, **kwargs):
    raw_text = " ".join(str(a) for a in args)
    timestamp = datetime.now().strftime("%H:%M:%S")
    thread_name = threading.current_thread().name
    line = f"{timestamp} [INFO] [{thread_name}] {raw_text}"
    with _LOG_LOCK:
        _LOG_BUFFER.append(line)
    try:
        if sys.stdout and not sys.stdout.closed:
            print(line, flush=True)
            return
    except Exception:
        pass

    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass
