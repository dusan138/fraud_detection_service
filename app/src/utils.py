import logging

from datetime import datetime


def log(message: str, level: str) -> None:
    """Log the message with the given logging level."""
    date = datetime.now().strftime("%Y-%m-%d %H:%M:S")

    if level == "info":
        logging.info(f"[{date}] {message}.")
    if level == "warning":
        logging.warning(f"[{date}] {message}")
    if level in ["error", "exception"]:
        logging.exception(f"[{date}] {message}")
