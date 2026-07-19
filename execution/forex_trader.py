"""
Live Forex Trading Execution Module (MetaTrader 5).
Executes real trades via MT5 terminal.
"""

import time
from datetime import datetime
from typing import Dict, List, Optional
from utils.logger import get_logger

logger = get_logger("Execution.Forex")


class ForexTrader:
    """Live trading via MetaTrader 5."""
    
    def __init__(self, config):
        self.config = config
        self.mt5 = None
        self.positions = []
        self.trade_history = []
        self._init_mt5()
    
    def _init_mt5(self):
        """Initialize MetaTrader 5 connection."""
        try:
            import MetaTrader5 as mt5
            self.mt5 = mt5
            
            if not mt5.initialize(
                login=self.config.mt5_login,
                password=self.config.mt5_password,
                server=self.config.mt5_server
            ):
                logger.error(f"MT5 initialization failed: {mt5.last_error()}")
                self.mt5 = None
                return
            
            logger.info("MetaTrader 5 connected for live trading")
            
        except ImportError:
            logger.error("MetaTrader5 package not installed")
            self.mt5 = None
        except Exception as e:
            logger.error(f"MT5 connection error: {e}")
            self.mt5 = None
    
    def open_position(self, symbol: str, direction: str, entry_price: float,
                      size: float, stop_loss: float, take_profit: float,
                      **kwargs) -> Dict:
        """Open a live forex position via MT5."""
        if not self.mt5:
            logger.error("MT5 not initialized")
            return {}
        
        try:
            # Ensure symbol is available
            symbol_info = self.mt5.symbol_info(symbol)
            if symbol_info is None:
                logger.error(f"Symbol {symbol} not found in MT5")
                return {}
            
            if not symbol_info.visible:
                if not self.mt5.symbol_select(symbol, True):
                    logger.error(f"Cannot select symbol {symbol}")
                    return {}
            
            # Get current price
            tick = self.mt5.symbol_info_tick(symbol)
            if tick is None:
                logger.error(f"Cannot get tick for {symbol}")
                return {}
            
            # Determine order type
            order_type = self.mt5.ORDER_TYPE_BUY if direction == "BUY" else self.mt5.ORDER_TYPE_SELL
            price = tick.ask if direction == "BUY" else tick.bid
            
            # Get lot size info
            lot_step = symbol_info.volume_step
            min_lot = symbol_info.volume_min
            max_lot = symbol_info.volume_max
            
            # Adjust size to lot step
            size = max(min_lot, min(max_lot, round(size / lot_step) * lot_step))
            
            # Point value for SL/TP calculation
            point = symbol_info.point
            
            # Create order request
            request = {
                "action": self.mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": size,
                "type": order_type,
                "price": price,
                "sl": stop_loss,
                "tp": take_profit,
                "deviation": 20,  # Max price deviation in points
                "magic": 123456,  # Expert advisor magic number
                "comment": "TradingAgent",
                "type_time": self.mt5.ORDER_TIME_GTC,
                "type_filling": self.mt5.ORDER_FILLING_IOC,
            }
            
            # Send order
            result = self.mt5.order_send(request)
            
            if result is None:
                logger.error(f"Order send returned None for {symbol}")
                return {}
            
            if result.retcode != self.mt5.TRADE_RETCODE_DONE:
                logger.error(f"Order failed for {symbol}: {result.comment} (code: {result.retcode})")
                return {}
            
            position = {
                "id": result.order,
                "ticket": result.order,
                "symbol": symbol,
                "direction": direction,
                "entry_price": result.price,
                "size": size,
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "open_time": datetime.now().isoformat(),
                "status": "open",
            }
            
            self.positions.append(position)
            
            logger.info(
                f"🔴 LIVE FOREX {direction} {symbol} | Lot: {size:.2f} | "
                f"Price: {result.price:.5f} | SL: {stop_loss:.5f} | TP: {take_profit:.5f}"
            )
            
            return position
            
        except Exception as e:
            logger.error(f"Error opening forex position for {symbol}: {e}")
            return {}
    
    def close_position(self, position: Dict, reason: str = "manual") -> Dict:
        """Close a live forex position via MT5."""
        if not self.mt5:
            logger.error("MT5 not initialized")
            return {}
        
        try:
            symbol = position["symbol"]
            ticket = position.get("ticket", position["id"])
            
            # Get current price
            tick = self.mt5.symbol_info_tick(symbol)
            if tick is None:
                logger.error(f"Cannot get tick for {symbol}")
                return {}
            
            # Determine close order type (opposite of open)
            close_type = self.mt5.ORDER_TYPE_SELL if position["direction"] == "BUY" else self.mt5.ORDER_TYPE_BUY
            close_price = tick.bid if position["direction"] == "BUY" else tick.ask
            
            # Close request
            request = {
                "action": self.mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": position["size"],
                "type": close_type,
                "position": ticket,
                "price": close_price,
                "deviation": 20,
                "magic": 123456,
                "comment": f"TradingAgent_Close_{reason}",
                "type_time": self.mt5.ORDER_TIME_GTC,
                "type_filling": self.mt5.ORDER_FILLING_IOC,
            }
            
            result = self.mt5.order_send(request)
            
            if result is None or result.retcode != self.mt5.TRADE_RETCODE_DONE:
                error_msg = result.comment if result else "None result"
                logger.error(f"Error closing position {ticket}: {error_msg}")
                return {}
            
            exit_price = result.price
            
            if position["direction"] == "BUY":
                pnl = (exit_price - position["entry_price"]) * position["size"]
            else:
                pnl = (position["entry_price"] - exit_price) * position["size"]
            
            result_dict = {
                **position,
                "exit_price": exit_price,
                "pnl": pnl,
                "close_time": datetime.now().isoformat(),
                "close_reason": reason,
                "status": "closed",
            }
            
            self.positions = [p for p in self.positions if p["id"] != position["id"]]
            self.trade_history.append(result_dict)
            
            emoji = "✅" if pnl > 0 else "❌"
            logger.info(
                f"{emoji} FOREX CLOSED {position['direction']} {symbol} | "
                f"P&L: ${pnl:+.2f} | Reason: {reason}"
            )
            
            return result_dict
            
        except Exception as e:
            logger.error(f"Error closing forex position: {e}")
            return {}
    
    def modify_position(self, position: Dict, stop_loss: float = None,
                        take_profit: float = None) -> bool:
        """Modify SL/TP for an open position."""
        if not self.mt5:
            return False
        
        try:
            ticket = position.get("ticket", position["id"])
            symbol = position["symbol"]
            
            request = {
                "action": self.mt5.TRADE_ACTION_SLTP,
                "symbol": symbol,
                "position": ticket,
                "sl": stop_loss if stop_loss else position["stop_loss"],
                "tp": take_profit if take_profit else position["take_profit"],
            }
            
            result = self.mt5.order_send(request)
            
            if result and result.retcode == self.mt5.TRADE_RETCODE_DONE:
                if stop_loss:
                    position["stop_loss"] = stop_loss
                if take_profit:
                    position["take_profit"] = take_profit
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Error modifying position: {e}")
            return False
    
    def get_balance(self) -> Dict:
        """Get account balance info."""
        if not self.mt5:
            return {}
        try:
            account = self.mt5.account_info()
            if account:
                return {
                    "balance": account.balance,
                    "equity": account.equity,
                    "margin": account.margin,
                    "free_margin": account.margin_free,
                    "profit": account.profit,
                    "leverage": account.leverage,
                }
        except Exception as e:
            logger.error(f"Error getting MT5 balance: {e}")
        return {}
    
    def close(self):
        """Shutdown MT5 connection."""
        if self.mt5:
            self.mt5.shutdown()
            logger.info("MT5 connection closed")
