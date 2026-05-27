"""
Structured logging utility using loguru.
Provides per-component loggers with file and console output.

Design note:
    loguru's `logger` is a module-level singleton. Calling logger.remove()
    inside setup_logger() would remove ALL handlers — including those
    registered by previously initialised components. To avoid this in
    simulation mode (server + 3 clients in one process) we track each
    handler ID and only remove handlers that belong to THIS component
    when called again. A bound logger is returned so every log line is
    automatically stamped with the component name.
"""

import sys
from pathlib import Path
from typing import Dict, List

from loguru import logger

# Module-level registry: component_name -> list of handler IDs
_handler_ids: Dict[str, List[int]] = {}

# Remove loguru's default stderr handler exactly once at import time
try:
    logger.remove(0)
except ValueError:
    pass  # Already removed


def setup_logger(
    component_name: str,
    log_dir: str = "logs/",
    level: str = "INFO"
) -> "logger":
    """
    Configure and return a bound logger for a specific component.

    Each call registers a console handler and a rotating file handler
    for the given component. If called again for the same component
    (e.g., in tests), the old handlers are cleaned up first.

    Args:
        component_name: Identifier for the logging component
                        (e.g., 'server', 'bank1', 'bank2').
        log_dir:        Directory where log files are written.
        level:          Logging level (DEBUG, INFO, WARNING, ERROR).

    Returns:
        loguru logger bound to this component — thread/process-safe
        in single-process simulation mode.
    """
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_file = Path(log_dir) / f"{component_name}.log"

    # Remove any previous handlers registered for this component only
    for hid in _handler_ids.get(component_name, []):
        try:
            logger.remove(hid)
        except ValueError:
            pass
    _handler_ids[component_name] = []

    fmt_console = (
        "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
        "<level>{level: <8}</level> | "
        f"<cyan>{component_name}</cyan> | "
        "<level>{message}</level>"
    )
    fmt_file = (
        "{time:YYYY-MM-DD HH:mm:ss} | "
        "{level: <8} | "
        f"{component_name} | "
        "{message}"
    )

    # Console handler — colored output
    hid_console = logger.add(
        sys.stdout,
        level=level,
        format=fmt_console,
        colorize=True,
    )

    # File handler — rotating plain text
    hid_file = logger.add(
        str(log_file),
        level=level,
        format=fmt_file,
        rotation="10 MB",
        retention="30 days",
        compression="zip",
    )

    _handler_ids[component_name] = [hid_console, hid_file]

    # Return a bound logger so the component name is always in context
    return logger.bind(component=component_name)