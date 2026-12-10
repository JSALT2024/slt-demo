"""
handle_logging.py
Progress log lines of the translation pipeline, printed to the console and streamed to the page.
Origin: slt-demo only.
"""

import time


def elapsed_label(start_time: float = None) -> str:
    """Time since start_time, e.g. '[  1.23 s since start]' ('' without a start time)."""
    if start_time is None:
        return ""
    return f"[{time.time() - start_time:6.2f} s since start]"


def format_log(text: str, time_label: str, message_width: int = 72) -> str:
    """
    Console line: the message padded with spaces, then its time label. The time label is indented
    as much as the message, so the time column keeps the same hierarchy as the messages
    (steps 0-4, sub-steps [1a]-[1e] by 2 spaces, progress lines by 6 spaces).
    Spaces instead of tabulators: tab width differs between consoles (e.g. the Hugging Face log viewer),
    so tabs only line up in some of them. message_width fits the longest message, the [1d] line.
    """
    message = text.lstrip(" ")
    indent = text[:len(text) - len(message)]
    return f"{indent}{message.ljust(message_width)}{indent}{time_label}"


def make_emitter(start_time=None, log_callback=None):
    """
    Returns emit(text, progress=None), which prints a log line to the console and passes the message,
    its time label and the progress value (0-1) to the optional log_callback (which streams it to the page).
    """
    def emit(text, progress=None):
        time_label = elapsed_label(start_time)
        print(format_log(text, time_label))
        if log_callback is not None:
            log_callback(text, time_label, progress)
    return emit
