"""
Paper Trading Execution Module.
Simulates trades without using real money. Tracks virtual positions and P&L.
"""

import json
import time
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path
from utils.logger import get_logger

logger = get_logger("Execution.Paper")


class PaperTrader:
    """Simulated trading engine for paper trading."""
    
    def __init__(self, config):
        self.config = config
        self.initial_capital = config.initial_capital
        self.balance = self.initial_capital
        self.positions = []  # Open positions
        self.closed_trades = []  # Trade history
        self.trade_id_counter = 0
        
        # Stats
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_profit = 0.0
        self.total_loss = 0.0
        
        # Persistence
        self.data_dir = Path(config.get("data.dir", "./data"))
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.state_file = self.data_dir / "paper_trader_state.json"
        
        # Load previous state if exists
        self._load_state()
    
    def open_position(self, symbol: str, direction: str, entry_price: float,
                      size: float, stop_loss: float, take_profit: float,
                      market_type: str = "crypto", **kwargs) -> Dict:
        """Open a new paper position."""
        self.trade_id_counter += 1
        
        # Calculate margin (position value)
        position_value = size * entry_price
        
        # Check if we have enough balance
        if position_value > self.balance:
            # Adjust size to fit balance
            size = self.balance / entry_price * 0.95  # Leave 5% buffer
            position_value = size * entry_price
        
        position = {
            "id": self.trade_id_counter,
            "symbol": symbol,
            "direction": direction,  # "BUY" or "SELL"
            "entry_price": entry_price,
            "size": size,
            "position_value": position_value,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "market_type": market_type,
            "open_time": datetime.now().isoformat(),
            "fees": position_value * 0.001,  # 0.1% fee
            "pnl": 0.0,
            "status": "open",
            "trailing_stop": kwargs.get("trailing_stop", None),
        }
        
        self.balance -= (position_value + position["fees"])  # Deduct position cost + fee
        self.positions.append(position)
        
        trade_log = trade_logger = logger
        trade_log.info(
            f"📈 PAPER {direction} {symbol} | Size: {size:.6f} | "
            f"Entry: {entry_price:.4f} | SL: {stop_loss:.4f} | TP: {take_profit:.4f} | "
            f"Value: ${position_value:.2f}"
        )
        
        self._save_state()
        return position
    
    def close_position(self, position_id: int, exit_price: float, 
                       reason: str = "manual") -> Dict:
        """Close a paper position."""
        position = None
        for p in self.positions:
            if p["id"] == position_id:
                position = p
                break
        
        if not position:
            logger.error(f"Position {position_id} not found")
            return {}
        
        # Calculate P&L
        if position["direction"] == "BUY":
            pnl = (exit_price - position["entry_price"]) * position["size"]
        else:  # SELL
            pnl = (position["entry_price"] - exit_price) * position["size"]
        
        pnl -= position["fees"]  # Subtract fees
        
        # Update stats
        self.total_trades += 1
        if pnl > 0:
            self.winning_trades += 1
            self.total_profit += pnl
        else:
            self.losing_trades += 1
            self.total_loss += abs(pnl)
        
        self.balance += position["position_value"] + pnl
        
        # Close position
        position["status"] = "closed"
        position["exit_price"] = exit_price
        position["pnl"] = pnl
        position["close_time"] = datetime.now().isoformat()
        position["close_reason"] = reason
        
        self.closed_trades.append(position)
        self.positions.remove(position)
        
        emoji = "✅" if pnl > 0 else "❌"
        logger.info(
            f"{emoji} PAPER CLOSED {position['direction']} {position['symbol']} | "
            f"Entry: {position['entry_price']:.4f} -> Exit: {exit_price:.4f} | "
            f"P&L: ${pnl:+.2f} | Reason: {reason} | "
            f"Balance: ${self.balance:.2f}"
        )
        
        self._save_state()
        return position
    
    def check_positions(self, get_price_func) -> List[Dict]:
        """Check all open positions for SL/TP hits."""
        closed = []
        
        for position in self.positions[:]:  # Copy list since we modify it
            symbol = position["symbol"]
            market_type = position["market_type"]
            
            try:
                current_price = get_price_func(symbol, market_type)
            except Exception as e:
                logger.error(f"Error getting price for {symbol}: {e}")
                continue
            
            if current_price <= 0:
                continue
            
            should_close = False
            reason = ""
            
            # Check stop loss
            if position["direction"] == "BUY" and current_price <= position["stop_loss"]:
                should_close = True
                reason = "stop_loss"
            elif position["direction"] == "SELL" and current_price >= position["stop_loss"]:
                should_close = True
                reason = "stop_loss"
            
            # Check take profit
            elif position["direction"] == "BUY" and current_price >= position["take_profit"]:
                should_close = True
                reason = "take_profit"
            elif position["direction"] == "SELL" and current_price <= position["take_profit"]:
                should_close = True
                reason = "take_profit"
            
            # Update unrealized P&L
            if position["direction"] == "BUY":
                position["pnl"] = (current_price - position["entry_price"]) * position["size"]
            else:
                position["pnl"] = (position["entry_price"] - current_price) * position["size"]
            
            if should_close:
                closed_pos = self.close_position(position["id"], current_price, reason)
                closed.append(closed_pos)
        
        return closed
    
    def get_portfolio_value(self, get_price_func) -> float:
        """Calculate total portfolio value (balance + unrealized P&L)."""
        unrealized_pnl = 0.0
        
        for position in self.positions:
            try:
                current_price = get_price_func(position["symbol"], position["market_type"])
                if position["direction"] == "BUY":
                    unrealized_pnl += (current_price - position["entry_price"]) * position["size"]
                else:
                    unrealized_pnl += (position["entry_price"] - current_price) * position["size"]
            except:
                pass
        
        return self.balance + sum(p["position_value"] for p in self.positions) + unrealized_pnl
    
    def get_stats(self) -> Dict:
        """Get trading statistics."""
        win_rate = (self.winning_trades / self.total_trades * 100) if self.total_trades > 0 else 0
        profit_factor = (self.total_profit / self.total_loss) if self.total_loss > 0 else 0
        avg_win = (self.total_profit / self.winning_trades) if self.winning_trades > 0 else 0
        avg_loss = (self.total_loss / self.losing_trades) if self.losing_trades > 0 else 0
        net_pnl = self.total_profit - self.total_loss
        return_pct = ((self.balance - self.initial_capital) / self.initial_capital * 100) if self.initial_capital > 0 else 0
        
        return {
            "initial_capital": self.initial_capital,
            "current_balance": self.balance,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "win_rate": win_rate,
            "total_profit": self.total_profit,
            "total_loss": self.total_loss,
            "net_pnl": net_pnl,
            "return_pct": return_pct,
            "profit_factor": profit_factor,
            "avg_win": avg_win,
            "avg_loss": avg_loss,
            "open_positions": len(self.positions),
            "unrealized_pnl": sum(p.get("pnl", 0) for p in self.positions),
        }
    
    def _save_state(self):
        """Save paper trader state to disk."""
        state = {
            "balance": self.balance,
            "positions": self.positions,
            "closed_trades": self.closed_trades[-100:],  # Keep last 100
            "trade_id_counter": self.trade_id_counter,
            "total_trades": self.total_trades,
            "winning_trades": self.winning_trades,
            "losing_trades": self.losing_trades,
            "total_profit": self.total_profit,
            "total_loss": self.total_loss,
        }
        with open(self.state_file, "w") as f:
            json.dump(state, f, indent=2, default=str)
    
    def _load_state(self):
        """Load paper trader state from disk."""
        if self.state_file.exists():
            try:
                with open(self.state_file, "r") as f:
                    state = json.load(f)
                self.balance = state.get("balance", self.initial_capital)
                self.positions = state.get("positions", [])
                self.closed_trades = state.get("closed_trades", [])
                self.trade_id_counter = state.get("trade_id_counter", 0)
                self.total_trades = state.get("total_trades", 0)
                self.winning_trades = state.get("winning_trades", 0)
                self.losing_trades = state.get("losing_trades", 0)
                self.total_profit = state.get("total_profit", 0)
                self.total_loss = state.get("total_loss", 0)
                logger.info(f"Paper trader state loaded. Balance: ${self.balance:.2f}, "
                          f"Open positions: {len(self.positions)}")
            except Exception as e:
                logger.error(f"Error loading paper trader state: {e}")
