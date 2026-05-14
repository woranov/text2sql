import logging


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
