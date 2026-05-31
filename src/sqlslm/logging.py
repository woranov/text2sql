import logging
from collections.abc import Callable, Coroutine
from typing import Any

from tqdm.contrib.logging import logging_redirect_tqdm


def configure_logging(level: int = logging.INFO, format_string: str | None = None) -> None:
    if format_string is None:
        format_string = "%(asctime)s %(name)s %(levelname)s: %(message)s"

    logging.basicConfig(
        level=logging.WARNING,
        format=format_string,
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    project_logger = logging.getLogger("sqlslm")
    project_logger.setLevel(level)

    logging.getLogger("__main__").setLevel(level)


def redirect_logging_to_tqdm[**P, R](fun: Callable[P, R]) -> Callable[P, R]:
    def inner(*args: P.args, **kwargs: P.kwargs) -> R:
        with logging_redirect_tqdm():
            return fun(*args, **kwargs)

    return inner


def redirect_logging_to_tqdm_async[**P, R](
    fun: Callable[P, Coroutine[Any, Any, R]],
) -> Callable[P, Coroutine[Any, Any, R]]:
    async def inner(*args: P.args, **kwargs: P.kwargs) -> R:
        with logging_redirect_tqdm():
            return await fun(*args, **kwargs)

    return inner
