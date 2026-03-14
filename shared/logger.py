"""Logging configuration module for agent applications.

This module provides utilities for setting up both standard and thread-safe logging
with support for console and file output. It uses a queue-based approach for
thread-safe logging in multi-threaded environments.
"""

import logging
import os
from datetime import datetime
from logging.handlers import QueueHandler, QueueListener
from queue import Queue


def get_handlers() -> list:
    """Create and return a list of configured logging handlers.

    Returns:
        list: List containing console (StreamHandler) and file (FileHandler) handlers
              configured with appropriate formatters and log levels.
    """
    handlers = []

    # Console handler: display INFO level and above to stdout
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    console_handler.setFormatter(console_formatter)
    handlers.append(console_handler)

    # File handler: capture DEBUG level and above to timestamped log file
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)

    # Generate timestamped log filename to avoid overwrites
    log_file = os.path.join(
        log_dir, f"agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    # File handler includes filename and line number for debugging
    file_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler.setFormatter(file_formatter)
    handlers.append(file_handler)

    return handlers


# Global variables for managing queue-based logging state
# These track initialization state to ensure setup_queue_logging() is idempotent
_logging_initialized = False
_log_queue = None
_queue_handler = None
_listener = None


def setup_queue_logging() -> QueueListener:
    """Configure thread-safe logging with QueueHandler and QueueListener.

    Implements a queue-based logging approach where:
    - Multiple threads submit log records to a queue via QueueHandler
    - A QueueListener in a background thread processes records to handlers
    - This prevents thread contention on file/console I/O

    This function is idempotent - it only initializes once per process,
    returning the same listener on subsequent calls.

    Returns:
        QueueListener: The listener that should be started and stopped by the caller.
    """
    global _logging_initialized, _log_queue, _queue_handler, _listener

    # Skip reinitialization if already set up
    if _logging_initialized:
        return _listener

    # Create a queue for thread-safe log record buffering
    _log_queue = Queue()

    # Create QueueHandler to enqueue log records from any thread
    _queue_handler = QueueHandler(_log_queue)

    # Get root logger and clean up any existing QueueHandlers
    root_logger = logging.getLogger()

    # Remove any existing QueueHandlers to prevent duplicates on repeated calls
    for handler in root_logger.handlers[:]:
        if isinstance(handler, QueueHandler):
            root_logger.removeHandler(handler)

    # Add the queue handler to root logger
    root_logger.addHandler(_queue_handler)
    root_logger.setLevel(logging.DEBUG)

    # Create QueueListener with configured handlers (console and file)
    # The listener dequeues records and distributes them to handlers
    _listener = QueueListener(_log_queue, *get_handlers(), respect_handler_level=True)

    _logging_initialized = True
    return _listener
