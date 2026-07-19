"""
Central configuration module for the Trading Agent.
Loads settings from config.yaml and .env files.
"""

import os
import yaml
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base directory
BASE_DIR = Path(__file__).parent


def load_config(config_path: str = None) -> dict:
    """Load configuration from YAML file."""
    if config_path is None:
        config_path = BASE_DIR / "config.yaml"
    
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class Config:
    """Main configuration class."""
    
    def __init__(self, config_path: str = None):
        self._config = load_config(config_path)
        self._setup_paths()
    
    def _setup_paths(self):
        """Create necessary directories."""
        dirs = [
            self.get("logging.dir", "./logs"),
            self.get("data.dir", "./data"),
            self.get("data.models_dir", "./models"),
        ]
        for d in dirs:
            Path(d).mkdir(parents=True, exist_ok=True)
    
    def get(self, key: str, default=None):
        """Get a configuration value by dot-notation key."""
        keys = key.split(".")
        value = self._config
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        return value
    
    # === Trading Mode ===
    @property
    def trading_mode(self) -> str:
        return self.get("trading.mode", "paper")
    
    @property
    def is_paper(self) -> bool:
        return self.trading_mode == "paper"
    
    @property
    def is_live(self) -> bool:
        return self.trading_mode == "live"
    
    # === Market Settings ===
    @property
    def crypto_symbols(self) -> list:
        return self.get("markets.crypto.symbols", ["BTC/USDT", "ETH/USDT"])
    
    @property
    def forex_symbols(self) -> list:
        return self.get("markets.forex.symbols", ["EURUSD", "GBPUSD"])
    
    @property
    def timeframe(self) -> str:
        return self.get("trading.timeframe", "1h")
    
    # === API Keys ===
    @property
    def binance_api_key(self) -> str:
        return os.getenv("BINANCE_API_KEY", "")
    
    @property
    def binance_secret_key(self) -> str:
        return os.getenv("BINANCE_SECRET_KEY", "")
    
    @property
    def mt5_login(self) -> int:
        return int(os.getenv("MT5_LOGIN", "0"))
    
    @property
    def mt5_password(self) -> str:
        return os.getenv("MT5_PASSWORD", "")
    
    @property
    def mt5_server(self) -> str:
        return os.getenv("MT5_SERVER", "")
    
    # === Risk Management ===
    @property
    def max_risk_per_trade(self) -> float:
        return self.get("risk.max_risk_per_trade", 0.02)
    
    @property
    def max_daily_loss(self) -> float:
        return self.get("risk.max_daily_loss", 0.05)
    
    @property
    def max_open_positions(self) -> int:
        return self.get("risk.max_open_positions", 5)
    
    @property
    def max_leverage(self) -> float:
        return self.get("risk.max_leverage", 10.0)
    
    @property
    def default_stop_loss_pct(self) -> float:
        return self.get("risk.default_stop_loss_pct", 0.02)
    
    @property
    def default_take_profit_pct(self) -> float:
        return self.get("risk.default_take_profit_pct", 0.04)
    
    # === Strategy ===
    @property
    def active_strategy(self) -> str:
        return self.get("strategy.active", "hybrid")
    
    @property
    def rsi_oversold(self) -> float:
        return self.get("strategy.technical.rsi_oversold", 30)
    
    @property
    def rsi_overbought(self) -> float:
        return self.get("strategy.technical.rsi_overbought", 70)
    
    @property
    def macd_fast(self) -> int:
        return self.get("strategy.technical.macd_fast", 12)
    
    @property
    def macd_slow(self) -> int:
        return self.get("strategy.technical.macd_slow", 26)
    
    @property
    def macd_signal(self) -> int:
        return self.get("strategy.technical.macd_signal", 9)
    
    @property
    def bb_period(self) -> int:
        return self.get("strategy.technical.bb_period", 20)
    
    @property
    def bb_std(self) -> float:
        return self.get("strategy.technical.bb_std", 2.0)
    
    # === Logging ===
    @property
    def log_level(self) -> str:
        return self.get("logging.level", "INFO")
    
    @property
    def log_dir(self) -> str:
        return self.get("logging.dir", "./logs")
    
    # === Portfolio ===
    @property
    def initial_capital(self) -> float:
        return self.get("portfolio.initial_capital", 10000.0)
    
    @property
    def currency(self) -> str:
        return self.get("portfolio.currency", "USD")
