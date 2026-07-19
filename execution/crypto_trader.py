"""
Live Crypto Trading Execution Module (Binance).
Executes real trades on Binance exchange.
"""

import time
from datetime import datetime
from typing import Dict, List, Optional
from utils.logger import get_logger

logger = get_logger("Execution.Crypto")


class CryptoTrader:
    """Live trading on Binance via ccxt."""
    
    def __init__(self, config):
        self.config = config
        self.client = None
        self.positions = []
        self.trade_history = []
        self._init_client()
    
    def _init_client(self):
        """Initialize Binance client."""
        try:
            import ccxt
            self.client = ccxt.binance({
                "apiKey": self.config.binance_api_key,
                "secret": self.config.binance_secret_key,
                "enableRateLimit": True,
                "options": {
                    "defaultType": "spot",
                    "adjustForTimeDifference": True,
                }
            })
            self.client.load_markets()
            logger.info("Binance client initialized for live trading")
        except Exception as e:
            logger.error(f"Failed to initialize Binance client: {e}")
            self.client = None
    
    def open_position(self, symbol: str, direction: str, entry_price: float,
                      size: float, stop_loss: float, take_profit: float,
                      **kwargs) -> Dict:
        """Open a live position on Binance."""
        if not self.client:
            logger.error("Binance client not initialized")
            return {}
        
        try:
            # Determine order side
            side = "buy" if direction == "BUY" else "sell"
            
            # Place market order
            order = self.client.create_order(
                symbol=symbol,
                type="market",
                side=side,
                amount=size
            )
            
            filled_price = float(order.get("average", entry_price))
            filled_size = float(order.get("filled", size))
            
            position = {
                "id": order["id"],
                "symbol": symbol,
                "direction": direction,
                "entry_price": filled_price,
                "size": filled_size,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "open_time": datetime.now().isoformat(),
                "order_id": order["id"],
                "status": "open",
            }
            
            self.positions.append(position)
            
            # Place stop loss order
            if stop_loss > 0:
                self._place_stop_loss(symbol, direction, filled_size, stop_loss)
            
            # Place take profit order
            if take_profit > 0:
                self._place_take_profit(symbol, direction, filled_size, take_profit)
            
            logger.info(
                f"🔴 LIVE BUY {symbol} | Size: {filled_size:.6f} | "
                f"Price: {filled_price:.4f} | SL: {stop_loss:.4f} | TP: {take_profit:.4f}"
            )
            
            return position
            
        except Exception as e:
            logger.error(f"Error opening position for {symbol}: {e}")
            return {}
    
    def close_position(self, position: Dict, reason: str = "manual") -> Dict:
        """Close a live position on Binance."""
        if not self.client:
            logger.error("Binance client not initialized")
            return {}
        
        try:
            symbol = position["symbol"]
            side = "sell" if position["direction"] == "BUY" else "buy"
            
            # Cancel existing SL/TP orders
            self._cancel_orders(symbol)
            
            # Close with market order
            order = self.client.create_order(
                symbol=symbol,
                type="market",
                side=side,
                amount=position["size"]
            )
            
            exit_price = float(order.get("average", 0))
            
            if position["direction"] == "BUY":
                pnl = (exit_price - position["entry_price"]) * position["size"]
            else:
                pnl = (position["entry_price"] - exit_price) * position["size"]
            
            result = {
                **position,
                "exit_price": exit_price,
                "pnl": pnl,
                "close_time": datetime.now().isoformat(),
                "close_reason": reason,
                "status": "closed",
            }
            
            # Remove from open positions
            self.positions = [p for p in self.positions if p["id"] != position["id"]]
            self.trade_history.append(result)
            
            emoji = "✅" if pnl > 0 else "❌"
            logger.info(
                f"{emoji} LIVE CLOSED {position['direction']} {symbol} | "
                f"P&L: ${pnl:+.2f} | Reason: {reason}"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"Error closing position: {e}")
            return {}
    
    def _place_stop_loss(self, symbol: str, direction: str, size: float, 
                         stop_price: float):
        """Place a stop loss order."""
        try:
            side = "sell" if direction == "BUY" else "buy"
            self.client.create_order(
                symbol=symbol,
                type="stop_market",
                side=side,
                amount=size,
                params={"stopPrice": stop_price}
            )
        except Exception as e:
            logger.warning(f"Could not place SL order for {symbol}: {e}")
    
    def _place_take_profit(self, symbol: str, direction: str, size: float,
                           take_price: float):
        """Place a take profit order."""
        try:
            side = "sell" if direction == "BUY" else "buy"
            self.client.create_order(
                symbol=symbol,
                type="take_profit_market",
                side=side,
                amount=size,
                params={"stopPrice": take_price}
            )
        except Exception as e:
            logger.warning(f"Could not place TP order for {symbol}: {e}")
    
    def _cancel_orders(self, symbol: str):
        """Cancel all open orders for a symbol."""
        try:
            open_orders = self.client.fetch_open_orders(symbol)
            for order in open_orders:
                self.client.cancel_order(order["id"], symbol)
        except Exception as e:
            logger.warning(f"Error cancelling orders for {symbol}: {e}")
    
    def get_balance(self) -> Dict:
        """Get account balance."""
        if not self.client:
            return {}
        try:
            balance = self.client.fetch_balance()
            return {
                "total": balance.get("total", {}),
                "free": balance.get("free", {}),
                "used": balance.get("used", {}),
            }
        except Exception as e:
            logger.error(f"Error fetching balance: {e}")
            return {}
