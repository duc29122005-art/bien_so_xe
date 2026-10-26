import logging
from urllib.parse import urlsplit, urlunsplit


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(name)s %(message)s", force=True)


def safe_source(source: str) -> str:
    """Remove RTSP credentials before logging."""
    try:
        parsed = urlsplit(source)
        host = parsed.hostname or ""
        if parsed.port:
            host += f":{parsed.port}"
        return urlunsplit((parsed.scheme, host, parsed.path, parsed.query, parsed.fragment))
    except ValueError:
        return "<invalid-source>"

