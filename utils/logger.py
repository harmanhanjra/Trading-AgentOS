"""
Logger module for the Trading Agent.
Provides structured logging to console and file.
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from config import Config


def setup_logger(config: Config) -> logging.Logger:
    """Set up and return the main logger."""
    logger = logging.getLogger("TradingAgent")
    logger.setLevel(getattr(logging, config.log_level.upper(), logging.INFO))
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Formatter
    fmt = logging.Formatter(
        "[%(asctime)s] %(levelname)-8s | %(name)-15s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    
    # Console handler
    if config.get("logging.console_output", True):
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(getattr(logging, config.log_level.upper(), logging.INFO))
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    
    # File handler
    log_dir = Path(config.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    fh = logging.FileHandler(log_dir / config.get("logging.file", "trading_agent.log"))
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    
    # Trade log (separate file for trades only)
    trade_logger = logging.getLogger("TradingAgent.Trades")
    trade_fh = logging.FileHandler(log_dir / config.get("logging.trade_log", "trades.log"))
    trade_fh.setLevel(logging.INFO)
    trade_fh.setFormatter(fmt)
    trade_logger.addHandler(trade_fh)
    trade_logger.addHandler(ch)  # also output to console
    
    # Performance log
    perf_logger = logging.getLogger("TradingAgent.Performance")
    perf_fh = logging.FileHandler(log_dir / config.get("logging.performance_log", "performance.log"))
    perf_fh.setLevel(logging.INFO)
    perf_fh.setFormatter(fmt)
    perf_logger.addHandler(perf_fh)
    
    return logger


def get_logger(name: str = None) -> logging.Logger:
    """Get a child logger."""
    base = "TradingAgent"
    if name:
        return logging.getLogger(f"{base}.{name}")
    return logging.getLogger(base)
