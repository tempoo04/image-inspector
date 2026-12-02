"""Shared logging setup.

Call :func:`get_logger` anywhere to obtain a module logger. The first call
configures a single stream handler on the package root logger; repeat calls are
cheap and never add duplicate handlers.
"""

from __future__ import annotations

import logging

_ROOT_NAME = "vision_explorer"


def _configure_root(level: int) -> None:
    root = logging.getLogger(_ROOT_NAME)
    # Presence of our handler is the state; avoids a module-level flag and is
    # idempotent across repeat calls (no duplicate handlers).
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s  %(levelname)-7s  %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        root.addHandler(handler)
        root.propagate = False
    root.setLevel(level)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a child logger under the package root, configuring output once.

    *name* is typically ``__name__``; the package prefix is stripped/normalized
    so loggers nest under ``vision_explorer``.
    """
    _configure_root(level)
    short = name.split(".")[-1] if name else "app"
    return logging.getLogger(f"{_ROOT_NAME}.{short}")
