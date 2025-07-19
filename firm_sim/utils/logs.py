import logging
from datetime import datetime
from pathlib import Path

def get_week_label():
    now = datetime.now()
    year = now.year
    month = now.strftime('%B')  # e.g., May
    day = now.day

    # Calculate which ISO week this day is in
    first_day_of_month = datetime(year, now.month, 1)
    iso_week_now = now.isocalendar()[1]
    iso_week_start = first_day_of_month.isocalendar()[1]

    # In rare cases (e.g. Jan 1 in week 52), iso_week_start > iso_week_now — handle that
    week_number = max(1, iso_week_now - iso_week_start + 1)

    # Convert to suffix
    suffix = {1: '1st', 2: '2nd', 3: '3rd'}.get(week_number, f"{week_number}th")

    return f"{year}-{month}{suffix}week"

def get_weekly_log_path():
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    label = get_week_label()
    return log_dir / f"{label}.log"

def configure_logger(name: str = "pipeline_logger"):
    logger = logging.getLogger(name)
    if logger.handlers:  # Avoid adding multiple handlers
        return logger

    logger.setLevel(logging.DEBUG)

    log_file = get_weekly_log_path()
    file_handler = logging.FileHandler(log_file)
    formatter = logging.Formatter(
        fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
