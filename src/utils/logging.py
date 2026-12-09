"""Explicit application logging without modifying the root logger."""
import logging
from pathlib import Path


def configure_logging(path: str | Path, name: str = 'fts') -> logging.Logger:
    """Write UTF-8 logs; repeated setup replaces handlers rather than duplicating them."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    handler = logging.FileHandler(path, encoding='utf-8')
    handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
