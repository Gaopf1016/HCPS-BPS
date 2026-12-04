"""
logging_setup.py
EAAI 项目的统一日志设施。

设计目标
--------
1. **控制台与文件同时输出**
   控制台保留原有的进度输出（加上时间戳与级别），
   同时把同样的内容写进日志文件，方便事后回溯与多轮实验对比。

2. **日志目录与其它产物同构**
   日志落在 ``{output_dir}/logs/{tag}/``，与 ``curves/{tag}/``、
   ``checkpoints/{tag}/`` 保持一致的「按规模隔离」方式：

   .. code-block:: text

       {output_dir}/logs/
           run.log          # 进程级：配置横幅、各规模开始/结束、最终汇总
           run.err.log      # 进程级：仅 WARNING / ERROR
           ANTI_700/        # tag = {front_window_num}_{task_num}
               run.log      # 该规模的详细训练日志
               run.err.log

3. **进程安全**
   并行 worker 的日志通过 ``multiprocessing.Queue`` 汇总到主进程，
   由主进程统一写文件。绝不让多个进程直接写同一个文件 ——
   Linux 的 ``fork`` 会让子进程继承 handler（行错乱），
   Windows 的 ``spawn`` 会让每个 worker 各建一份 handler（更乱）。

4. **零依赖**
   只用标准库 ``logging``，不引入第三方包。

用法
----
主进程::

    from logging_setup import get_logger, setup_logger

    logger = get_logger(__name__)
    setup_logger(log_dir, tag='ANTI_700')   # 落盘
    logger.info('hello')

worker 进程（见 entity_parallel.py）::

    from logging_setup import setup_worker_logger
    setup_worker_logger(log_queue)          # 记录回传主进程统一写
"""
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
    """保证根 logger 上有一个控制台 handler。

    幂等。**任何脚本即使不调用** :func:`setup_logger`，通过
    :func:`get_logger` 拿到的 logger 也会正常往控制台输出 ——
    这保证不经过 :func:`setup_logger` 的入口脚本（比如独立副本）
    不会「静默丢日志」。
    """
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
    """把已有的 FileHandler 改指向新文件。

    为什么要「改指向」而不是「删了重建」：``QueueListener`` 持有 handler
    的引用，如果每次切规模都换 handler 对象，监听器就写不到新文件了。
    原地重开 stream 能让监听器继续正常工作。
    """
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
    """调整控制台输出格式。

    默认 ``CONSOLE_FORMAT``（带时间戳与级别）。
    传 ``"%(message)s"`` 则只输出正文 —— 适合**表格型报告**
    （``src/analysis/*.py``），它们的内容本身就是给人看的报告，
    每一行加时间戳反而碍眼；此时落盘日志仍用完整格式。

    参数
    ----
    fmt : str, optional
        ``logging`` 的格式串；``None`` 表示恢复默认。
    """
    handler = _ensure_console_handler()
    handler.setFormatter(logging.Formatter(fmt or CONSOLE_FORMAT, LOG_DATEFMT if fmt is None else None))

def get_logger(name: str=None) -> logging.Logger:
    """取得 logger。

    参数
    ----
    name : str, optional
        模块名（通常直接传 ``__name__``）。会挂在 ``eaai`` 命名空间下。

    返回
    ----
    logging.Logger
    """
    _ensure_console_handler()
    root = logging.getLogger(ROOT_LOGGER_NAME)
    if not name:
        return root
    if name == ROOT_LOGGER_NAME or name.startswith(ROOT_LOGGER_NAME + '.'):
        return logging.getLogger(name)
    return logging.getLogger(f'{ROOT_LOGGER_NAME}.{name}')

def setup_logger(log_dir: str, tag: str=None, level: int=logging.INFO):
    """配置落盘日志。

    参数
    ----
    log_dir : str
        日志根目录（一般是 ``{output_dir}/logs``）。
    tag : str, optional
        规模标签。给定则落到 ``{log_dir}/{tag}/``，否则落到 ``{log_dir}/``。
        一次运行串行跑多个规模时，每个规模各自一个子目录，互不覆盖。
    level : int
        记录级别，默认 INFO。
    """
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
    """当前生效的落盘 handler 列表（供 QueueListener 使用）。"""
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
    """停止 QueueListener（幂等）。"""
    global _queue_listener
    if _queue_listener is not None:
        try:
            _queue_listener.stop()
        except Exception:
            pass
        _queue_listener = None

def setup_worker_logger(queue):
    """worker 进程内调用：把日志记录交给主进程写。

    做两件事：
      1. 清掉继承/自建的所有 handler（fork 会继承父进程的、
         spawn 会自建默认的）—— 否则 worker 会直接写主进程的日志文件，
         多进程并发写同一个文件会导致行错乱；
      2. 挂一个 ``QueueHandler``，记录经队列回传主进程统一写。
    """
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
