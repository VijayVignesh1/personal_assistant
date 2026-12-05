import logging


def setup_logger() -> logging.Logger:
    logging.basicConfig(
        filename="personal_assistant.log",
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        force=True
    )

    return logging.getLogger("personal_assistant")