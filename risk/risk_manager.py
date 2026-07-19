"""
Risk Management Module.
Enforces risk rules, position sizing, stop loss, take profit, trailing stops,
daily/weekly loss limits, and correlation checks.
"""

import time
import numpy as np
from typing import Dict, List, Optional, Tuple
from datetime import datetime, timedelta
from utils.logger import get_logger

logger = get_logger("Risk")


class RiskManager:
    """Comprehensive risk management for the trading agent."""
    
    def __init__(self, config):
        self.config = config
        self.max_risk_per_trade = config.max_risk_per_trade
        self.max_daily_loss = config.max_daily_loss
        self.max_weekly_loss = config.get("risk.max_weekly_loss", 0.10)
        self.max_open_positions = config.max_open_positions
        self.max_leverage = config.max_leverage
        self.max_correlated = config.get("risk.max_correlated_positions", 2)
        self.default_sl_pct = config.default_stop_loss_pct
        self.default_tp_pct = config.default_take_profit_pct
        self.trailing_stop_enabled = config.get("risk.trailing_stop_enabled", True)
        self.trailing_stop_pct = config.get("risk.trailing_stop_pct", 0.015)
        self.break_even_enabled = config.get("risk.break_even_enabled", True)
        self.position_sizing = config.get("risk.position_sizing", "kelly")
        
        # Track daily/weekly P&L
        self.daily_pnl = 0.0
        self.weekly_pnl = 0.0
        self.last_daily_reset = datetime.now().date()
        self.last_weekly_reset = datetime.now().isocalendar()[1]
        self.peak_equity = 0.0
        self.max_drawdown = 0.0
    
    def _reset_checks(self):
        """Reset daily/weekly counters if needed."""
        today = datetime.now().date()
        if today > self.last_daily_reset:
            logger.info(f"Daily P&L reset. Previous day P&L: ${self.daily_pnl:.2f}")
            self.daily_pnl = 0.0
            self.last_daily_reset = today
        
        current_week = datetime.now().isocalendar()[1]
        if current_week > self.last_weekly_reset:
            logger.info(f"Weekly P&L reset. Previous week P&L: ${self.weekly_pnl:.2f}")
            self.weekly_pnl = 0.0
            self.last_weekly_reset = current_week
    
    def can_trade(self, portfolio_value: float, open_positions: int, 
                  positions: List[Dict] = None) -> Tuple[bool, str]:
        """Check if trading is allowed based on risk rules."""
        self._reset_checks()
        
        # Check max open positions
        if open_positions >= self.max_open_positions:
            return False, f"Max open positions reached ({self.max_open_positions})"
        
        # Check daily loss limit
        if self.daily_pnl < -(portfolio_value * self.max_daily_loss):
            return False, f"Daily loss limit hit (${self.daily_pnl:.2f})"
        
        # Check weekly loss limit
        if self.weekly_pnl < -(portfolio_value * self.max_weekly_loss):
            return False, f"Weekly loss limit hit (${self.weekly_pnl:.2f})"
        
        # Check max drawdown
        if self.peak_equity > 0:
            drawdown = (self.peak_equity - portfolio_value) / self.peak_equity
            if drawdown > 0.20:  # 20% max drawdown kill switch
                return False, f"Max drawdown exceeded ({drawdown:.1%})"
        
        # Check correlated positions
        if positions and len(positions) > 0:
            correlation_check = self._check_correlation(positions)
            if not correlation_check[0]:
                return False, correlation_check[1]
        
        return True, "OK"
    
    def _check_correlation(self, positions: List[Dict]) -> Tuple[bool, str]:
        """Check if we have too many correlated positions."""
        # Simple correlation groups
        crypto_group = ["BTC", "ETH", "SOL", "BNB", "ADA", "XRP", "DOGE"]
        forex_major = ["EUR", "GBP", "CHF", "AUD", "NZD"]
        
        current_symbols = [p.get("symbol", "") for p in positions]
        
        # Count crypto positions
        crypto_count = sum(1 for s in current_symbols if any(c in s for c in crypto_group))
        if crypto_count >= self.max_correlated:
            return False, f"Max correlated crypto positions ({self.max_correlated})"
        
        # Count forex major positions
        forex_count = sum(1 for s in current_symbols if any(c in s for c in forex_major))
        if forex_count >= self.max_correlated:
            return False, f"Max correlated forex positions ({self.max_correlated})"
        
        return True, "OK"
    
    def calculate_position_size(self, portfolio_value: float, entry_price: float,
                                 stop_loss: float, confidence: float = 1.0,
                                 atr: float = 0.0) -> float:
        """
        Calculate position size based on the selected method.
        Returns the position size in base currency units.
        """
        if entry_price <= 0 or stop_loss <= 0:
            return 0.0
        
        risk_amount = portfolio_value * self.max_risk_per_trade * confidence
        
        if self.position_sizing == "fixed":
            # Fixed dollar amount per trade
            position_size = risk_amount / abs(entry_price - stop_loss)
            
        elif self.position_sizing == "percent_risk":
            # Risk a fixed percentage of portfolio
            risk_per_unit = abs(entry_price - stop_loss) / entry_price
            position_size = risk_amount / (risk_per_unit * entry_price) if risk_per_unit > 0 else 0
            
        elif self.position_sizing == "kelly":
            # Kelly criterion (simplified)
            # Assume win rate ~60%, avg win/loss ratio ~1.5
            win_rate = 0.55 + (confidence * 0.1)  # Higher confidence -> higher estimated win rate
            avg_win_loss = 1.5
            kelly_fraction = max(0, (win_rate * avg_win_loss - (1 - win_rate)) / avg_win_loss)
            kelly_fraction = min(kelly_fraction, 0.25)  # Cap at quarter Kelly
            kelly_risk = portfolio_value * kelly_fraction
            position_size = kelly_risk / abs(entry_price - stop_loss) if abs(entry_price - stop_loss) > 0 else 0
            
        elif self.position_sizing == "atr":
            # ATR-based position sizing (risk based on volatility)
            if atr > 0:
                risk_per_unit = atr * 2  # Risk 2x ATR
                position_size = risk_amount / risk_per_unit
            else:
                position_size = risk_amount / abs(entry_price - stop_loss)
        else:
            position_size = risk_amount / abs(entry_price - stop_loss)
        
        # Apply leverage limit
        max_position_value = portfolio_value * self.max_leverage
        max_position_size = max_position_value / entry_price if entry_price > 0 else 0
        position_size = min(position_size, max_position_size)
        
        # Ensure minimum position size
        position_size = max(position_size, 0)
        
        return position_size
    
    def calculate_stop_loss(self, entry_price: float, direction: str,
                            atr: float = 0.0) -> float:
        """Calculate stop loss price."""
        if direction == "BUY":
            if atr > 0:
                # ATR-based SL: 1.5x ATR below entry
                sl = entry_price - (atr * 1.5)
            else:
                sl = entry_price * (1 - self.default_sl_pct)
        else:  # SELL
            if atr > 0:
                sl = entry_price + (atr * 1.5)
            else:
                sl = entry_price * (1 + self.default_sl_pct)
        
        return round(sl, 8)
    
    def calculate_take_profit(self, entry_price: float, direction: str,
                               atr: float = 0.0) -> float:
        """Calculate take profit price (default 2:1 R:R ratio)."""
        if direction == "BUY":
            if atr > 0:
                tp = entry_price + (atr * 3.0)  # 2:1 R:R with ATR
            else:
                tp = entry_price * (1 + self.default_tp_pct)
        else:  # SELL
            if atr > 0:
                tp = entry_price - (atr * 3.0)
            else:
                tp = entry_price * (1 - self.default_tp_pct)
        
        return round(tp, 8)
    
    def update_trailing_stop(self, position: Dict, current_price: float) -> Optional[float]:
        """Update trailing stop loss for a position. Returns new SL or None."""
        if not self.trailing_stop_enabled:
            return None
        
        entry = position["entry_price"]
        direction = position["direction"]
        current_sl = position.get("stop_loss", 0)
        
        if direction == "BUY":
            # Trail stop below current price
            new_sl = current_price * (1 - self.trailing_stop_pct)
            if new_sl > current_sl:
                # Check break-even
                if self.break_even_enabled and current_price >= entry * 1.01:
                    new_sl = max(new_sl, entry * 1.001)  # At least break even
                return round(new_sl, 8)
        
        elif direction == "SELL":
            # Trail stop above current price
            new_sl = current_price * (1 + self.trailing_stop_pct)
            if new_sl < current_sl or current_sl == 0:
                if self.break_even_enabled and current_price <= entry * 0.99:
                    new_sl = min(new_sl, entry * 0.999)
                return round(new_sl, 8)
        
        return None
    
    def update_equity(self, portfolio_value: float):
        """Update peak equity and max drawdown tracking."""
        if portfolio_value > self.peak_equity:
            self.peak_equity = portfolio_value
        
        if self.peak_equity > 0:
            current_drawdown = (self.peak_equity - portfolio_value) / self.peak_equity
            self.max_drawdown = max(self.max_drawdown, current_drawdown)
    
    def record_pnl(self, pnl: float):
        """Record realized P&L."""
        self.daily_pnl += pnl
        self.weekly_pnl += pnl
    
    def get_risk_report(self, portfolio_value: float) -> Dict:
        """Get current risk status."""
        self._reset_checks()
        return {
            "daily_pnl": self.daily_pnl,
            "weekly_pnl": self.weekly_pnl,
            "daily_loss_limit": portfolio_value * self.max_daily_loss,
            "weekly_loss_limit": portfolio_value * self.max_weekly_loss,
            "daily_loss_remaining": max(0, portfolio_value * self.max_daily_loss + self.daily_pnl),
            "max_drawdown": self.max_drawdown,
            "peak_equity": self.peak_equity,
            "current_equity": portfolio_value,
            "drawdown_pct": (self.peak_equity - portfolio_value) / self.peak_equity if self.peak_equity > 0 else 0,
        }
