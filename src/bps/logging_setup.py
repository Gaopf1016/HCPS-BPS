from __future__ import annotations
import atexit
import logging
import logging.handlers
import os
import sys
import threading
ROOT_LOGGER_NAME = 'eaai'
LOG_FORMAT = '%(asctime)s [%(levelname)s] %(name)s | %(message)s'
CONSOLE_FORMAT = '%(asctime)s [%(levelname)s] %(message)s'
LOG_DATEFMT = '%Y-%m-%d %H:%M:%S'
MAIN_LOG_NAME = 'run.log'
ERR_LOG_NAME = 'run.err.log'
_lock = threading.RLock()
_console_handler = None
_file_handler = None
_err_handler = None
_queue_listener = None

def _ensure_console_handler() -> logging.Handler:
    global _console_handler
    if _console_handler is None:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(CONSOLE_FORMAT, LOG_DATEFMT))
        handler.setLevel(logging.INFO)
        _console_handler = handler
        root = logging.getLogger(ROOT_LOGGER_NAME)
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
    return _console_handler

def _repoint(handler, path: str, level: int):
    if handler is None:
        new_handler = logging.FileHandler(path, encoding='utf-8')
        new_handler.setFormatter(logging.Formatter(LOG_FORMAT, LOG_DATEFMT))
        new_handler.setLevel(level)
        logging.getLogger(ROOT_LOGGER_NAME).addHandler(new_handler)
        return new_handler
    handler.acquire()
    try:
        handler.close()
        handler.baseFilename = os.path.abspath(path)
        handler.stream = open(handler.baseFilename, 'a', encoding='utf-8')
    finally:
        handler.release()
    handler.setLevel(level)
    return handler

def set_console_format(fmt: str=None):
    handler = _ensure_console_handler()
    handler.setFormatter(logging.Formatter(fmt or CONSOLE_FORMAT, LOG_DATEFMT if fmt is None else None))

def get_logger(name: str=None) -> logging.Logger:
    _ensure_console_handler()
    root = logging.getLogger(ROOT_LOGGER_NAME)
    if not name:
        return root
    if name == ROOT_LOGGER_NAME or name.startswith(ROOT_LOGGER_NAME + '.'):
        return logging.getLogger(name)
    return logging.getLogger(f'{ROOT_LOGGER_NAME}.{name}')

def setup_logger(log_dir: str, tag: str=None, level: int=logging.INFO):
    global _file_handler, _err_handler
    with _lock:
        root = get_logger()
        root.setLevel(level)
        _ensure_console_handler().setLevel(logging.INFO)
        base = os.path.join(log_dir, tag) if tag else log_dir
        os.makedirs(base, exist_ok=True)
        _file_handler = _repoint(_file_handler, os.path.join(base, MAIN_LOG_NAME), level)
        _err_handler = _repoint(_err_handler, os.path.join(base, ERR_LOG_NAME), logging.WARNING)
        _file_handler and root.info(f'--- 日志文件: {os.path.join(base, MAIN_LOG_NAME)} ---')

def current_file_handlers():
    handlers = []
    for h in get_logger().handlers:
        if isinstance(h, logging.FileHandler):
            handlers.append(h)
    return handlers

def start_queue_listener(queue) -> logging.handlers.QueueListener:
    global _queue_listener
    stop_queue_listener()
    handlers = current_file_handlers()
    console = _ensure_console_handler()
    if console is not None:
        handlers.append(console)
    if not handlers:
        return None
    _queue_listener = logging.handlers.QueueListener(queue, *handlers, respect_handler_level=True)
    _queue_listener.start()
    return _queue_listener

def stop_queue_listener():
    global _queue_listener
    if _queue_listener is not None:
        try:
            _queue_listener.stop()
        except Exception:
            pass
        _queue_listener = None

def setup_worker_logger(queue):
    root = logging.getLogger(ROOT_LOGGER_NAME)
    for h in list(root.handlers):
        root.removeHandler(h)
        try:
            h.close()
        except Exception:
            pass
    root.addHandler(logging.handlers.QueueHandler(queue))
    root.setLevel(logging.INFO)
    root.propagate = False
atexit.register(stop_queue_listener)
