import os
import logging

def setup_logger(name: str) -> logging.Logger:
    logs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", 'logs')
    os.makedirs(logs_dir, exist_ok=True)
    log_file_path = os.path.join(logs_dir, 'agent.log')

    log_level_str = os.getenv("LOG_LEVEL", "DEBUG")
    log_level = getattr(logging, log_level_str.upper(), logging.DEBUG)

    # Only configure once (first time)
    if not logging.getLogger().handlers:
        logging.basicConfig(
            filename=log_file_path,
            level=log_level,
            format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
        )

    return logging.getLogger(name)
