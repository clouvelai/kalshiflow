#!/usr/bin/env python3
"""V3 Trader entry point."""

if __name__ == "__main__":
    import uvicorn
    import logging
    from dotenv import load_dotenv
    from .config.config import Config

    logger = logging.getLogger("kalshiflow_rl.traderv3")

    load_dotenv()
    try:
        config = Config.from_env()
        port = config.port
        host = config.host
    except Exception as e:
        logger.warning(f"Could not load config: {e}, using defaults")
        port = 8005
        host = "0.0.0.0"

    logger.info(f"Starting V3 Trader on {host}:{port}")

    uvicorn.run(
        "kalshiflow_rl.traderv3.app:app",
        host=host,
        port=port,
        log_level="info",
        reload=False,
    )
