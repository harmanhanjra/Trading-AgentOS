"""
Data fetcher module - handles market data from multiple sources.
"""

import time
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, List
from utils.logger import get_logger

logger = get_logger("DataFetcher")


class DataFetcher:
    """Fetches and manages market data from crypto and forex markets."""
    
    def __init__(self, config):
        self.config = config
        self.crypto_client = None
        self.mt5_connected = False
        self._cache = {}
        self._cache_ttl = config.get("data.cache_ttl", 300)
        
        # Initialize crypto exchange
        if config.get("markets.crypto.enabled", True):
            self._init_crypto()
        
        # Initialize forex connection
        if config.get("markets.forex.enabled", True):
            self._init_forex()
    
    def _init_crypto(self):
        """Initialize crypto exchange connection via ccxt."""
        try:
            import ccxt
            self.crypto_client = ccxt.binance({
                "apiKey": self.config.binance_api_key,
                "secret": self.config.binance_secret_key,
                "enableRateLimit": True,
                "options": {"defaultType": "spot"}
            })
            if self.config.is_live:
                self.crypto_client.load_markets()
            logger.info("Crypto exchange (Binance) initialized successfully")
        except Exception as e:
            logger.warning(f"Crypto exchange init warning: {e}. Using simulated data.")
            self.crypto_client = None
    
    def _init_forex(self):
        """Initialize MetaTrader 5 connection."""
        try:
            import MetaTrader5 as mt5
            if mt5.initialize():
                self.mt5_connected = True
                logger.info("MetaTrader 5 connected successfully")
            else:
                logger.warning(f"MT5 initialization failed: {mt5.last_error()}")
        except ImportError:
            logger.warning("MetaTrader5 not installed. Using simulated forex data.")
        except Exception as e:
            logger.warning(f"MT5 connection warning: {e}. Using simulated data.")
    
    def get_crypto_ohlcv(self, symbol: str, timeframe: str = "1h", 
                          limit: int = 500) -> pd.DataFrame:
        """Fetch crypto OHLCV data."""
        cache_key = f"crypto_{symbol}_{timeframe}"
        
        # Check cache
        if cache_key in self._cache:
            cached_data, cached_time = self._cache[cache_key]
            if (time.time() - cached_time) < self._cache_ttl:
                return cached_data
        
        try:
            if self.crypto_client:
                ohlcv = self.crypto_client.fetch_ohlcv(symbol, timeframe, limit=limit)
                df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
                df.set_index("timestamp", inplace=True)
            else:
                # Generate simulated data for paper trading / testing
                df = self._generate_simulated_data(symbol, timeframe, limit)
            
            self._cache[cache_key] = (df.copy(), time.time())
            return df
            
        except Exception as e:
            logger.error(f"Error fetching crypto data for {symbol}: {e}")
            if cache_key in self._cache:
                return self._cache[cache_key][0]
            return self._generate_simulated_data(symbol, timeframe, limit)
    
    def get_forex_ohlcv(self, symbol: str, timeframe: str = "H1",
                         limit: int = 500) -> pd.DataFrame:
        """Fetch forex OHLCV data from MT5."""
        cache_key = f"forex_{symbol}_{timeframe}"
        
        # Check cache
        if cache_key in self._cache:
            cached_data, cached_time = self._cache[cache_key]
            if (time.time() - cached_time) < self._cache_ttl:
                return cached_data
        
        try:
            if self.mt5_connected:
                import MetaTrader5 as mt5
                tf_map = {
                    "M1": mt5.TIMEFRAME_M1, "M5": mt5.TIMEFRAME_M5,
                    "M15": mt5.TIMEFRAME_M15, "M30": mt5.TIMEFRAME_M30,
                    "H1": mt5.TIMEFRAME_H1, "H4": mt5.TIMEFRAME_H4,
                    "D1": mt5.TIMEFRAME_D1, "W1": mt5.TIMEFRAME_W1,
                }
                tf = tf_map.get(timeframe, mt5.TIMEFRAME_H1)
                
                rates = mt5.copy_rates_from_pos(symbol, tf, 0, limit)
                if rates is not None and len(rates) > 0:
                    df = pd.DataFrame(rates)
                    df["timestamp"] = pd.to_datetime(df["time"], unit="s")
                    df.set_index("timestamp", inplace=True)
                    df = df[["open", "high", "low", "close", "tick_volume"]]
                    df.rename(columns={"tick_volume": "volume"}, inplace=True)
                    self._cache[cache_key] = (df.copy(), time.time())
                    return df
            else:
                df = self._generate_simulated_forex_data(symbol, timeframe, limit)
                self._cache[cache_key] = (df.copy(), time.time())
                return df
                
        except Exception as e:
            logger.error(f"Error fetching forex data for {symbol}: {e}")
            if cache_key in self._cache:
                return self._cache[cache_key][0]
            return self._generate_simulated_forex_data(symbol, timeframe, limit)
    
    def get_current_price(self, symbol: str, market_type: str = "crypto") -> float:
        """Get the current price for a symbol."""
        try:
            if market_type == "crypto" and self.crypto_client:
                ticker = self.crypto_client.fetch_ticker(symbol)
                return float(ticker["last"])
            elif market_type == "forex" and self.mt5_connected:
                import MetaTrader5 as mt5
                tick = mt5.symbol_info_tick(symbol)
                if tick:
                    return float(tick.ask)  # Use ask price for buying
            
            # Fallback: get from latest OHLCV
            if market_type == "crypto":
                df = self.get_crypto_ohlcv(symbol, limit=5)
            else:
                df = self.get_forex_ohlcv(symbol, limit=5)
            
            if len(df) > 0:
                return float(df.iloc[-1]["close"])
            
        except Exception as e:
            logger.error(f"Error getting price for {symbol}: {e}")
        
        return 0.0
    
    def get_orderbook(self, symbol: str, limit: int = 20) -> Dict:
        """Get order book for a symbol (crypto only)."""
        try:
            if self.crypto_client:
                ob = self.crypto_client.fetch_order_book(symbol, limit=limit)
                return {"bids": ob["bids"], "asks": ob["asks"]}
        except Exception as e:
            logger.error(f"Error fetching orderbook for {symbol}: {e}")
        return {"bids": [], "asks": []}
    
    def _generate_simulated_data(self, symbol: str, timeframe: str, 
                                  limit: int) -> pd.DataFrame:
        """Generate realistic simulated crypto OHLCV data."""
        # Base prices for common symbols
        base_prices = {
            "BTC/USDT": 67500.0, "ETH/USDT": 3450.0,
            "SOL/USDT": 175.0, "BNB/USDT": 605.0,
            "ADA/USDT": 0.45, "XRP/USDT": 0.58,
        }
        base_price = base_prices.get(symbol, 100.0)
        
        # Timeframe to seconds
        tf_seconds = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, 
                      "4h": 14400, "1d": 86400}
        interval = tf_seconds.get(timeframe, 3600)
        
        now = datetime.now()
        timestamps = [now - timedelta(seconds=interval * (limit - i)) 
                      for i in range(limit)]
        
        # Deterministic seed based on symbol name
        np.random.seed(sum(ord(c) for c in symbol) % (2**31))
        
        # Generate realistic price movement using geometric Brownian motion
        returns = np.random.normal(0.0001, 0.02, limit)
        prices = base_price * np.exp(np.cumsum(returns))
        
        data = []
        for i in range(limit):
            close = prices[i]
            volatility = close * 0.01 * np.random.uniform(0.5, 2.0)
            high = close + abs(np.random.normal(0, volatility))
            low = close - abs(np.random.normal(0, volatility))
            open_price = close + np.random.normal(0, volatility * 0.5)
            volume = np.random.uniform(100, 10000) * base_price
            
            data.append({
                "open": max(open_price, low),
                "high": max(high, open_price, close),
                "low": min(low, open_price, close),
                "close": close,
                "volume": volume
            })
        
        df = pd.DataFrame(data, index=pd.DatetimeIndex(timestamps, name="timestamp"))
        return df
    
    def _generate_simulated_forex_data(self, symbol: str, timeframe: str,
                                        limit: int) -> pd.DataFrame:
        """Generate realistic simulated forex OHLCV data."""
        base_prices = {
            "EURUSD": 1.0850, "GBPUSD": 1.2650, "USDJPY": 154.50,
            "XAUUSD": 2350.0, "USDCHF": 0.8950, "AUDUSD": 0.6650,
        }
        base_price = base_prices.get(symbol, 1.0)
        
        tf_seconds = {"M1": 60, "M5": 300, "M15": 900, "M30": 1800,
                      "H1": 3600, "H4": 14400, "D1": 86400}
        interval = tf_seconds.get(timeframe, 3600)
        
        now = datetime.now()
        timestamps = [now - timedelta(seconds=interval * (limit - i))
                      for i in range(limit)]
        
        # Deterministic seed based on symbol name
        np.random.seed(sum(ord(c) for c in symbol) % (2**31))
        
        # Forex is less volatile than crypto
        volatility = 0.005 if "JPY" not in symbol else 0.003
        returns = np.random.normal(0, volatility, limit)
        prices = base_price * np.exp(np.cumsum(returns))
        
        data = []
        for i in range(limit):
            close = prices[i]
            vol = close * 0.001 * np.random.uniform(0.5, 1.5)
            high = close + abs(np.random.normal(0, vol))
            low = close - abs(np.random.normal(0, vol))
            open_price = close + np.random.normal(0, vol * 0.3)
            
            data.append({
                "open": max(open_price, low),
                "high": max(high, open_price, close),
                "low": min(low, open_price, close),
                "close": close,
                "volume": np.random.uniform(1000, 50000)
            })
        
        df = pd.DataFrame(data, index=pd.DatetimeIndex(timestamps, name="timestamp"))
        return df
    
    def close(self):
        """Clean up connections."""
        if self.mt5_connected:
            try:
                import MetaTrader5 as mt5
                mt5.shutdown()
            except:
                pass
        self._cache.clear()
        logger.info("DataFetcher closed")
