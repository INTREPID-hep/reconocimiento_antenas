import logging
import os

from dotenv import load_dotenv
load_dotenv()

# ---------------------------------------------------------------------------
# Performance logging setup
# ---------------------------------------------------------------------------
# Set PERF_LOG_LEVEL=DEBUG for very verbose per-batch logs.
# Default INFO shows periodic summaries + slow-frame warnings.
_perf_level = os.getenv("PERF_LOG_LEVEL", "INFO").upper()
_perf_logger = logging.getLogger("perf")
_perf_logger.setLevel(getattr(logging, _perf_level, logging.INFO))
if not _perf_logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(name)s] %(levelname)s  %(message)s",
                          datefmt="%H:%M:%S")
    )
    _perf_logger.addHandler(_handler)

from services.web import app


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("APP_HOST", "0.0.0.0")
    port = int(os.getenv("APP_PORT", "8003"))
    uvicorn.run("main:app", host=host, port=port, reload=False)
