"""
Portfolio Manager Module.
Tracks positions, P&L, performance metrics, and portfolio allocation.
"""

import json
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from pathlib import Path
from utils.logger import get_logger

logger = get_logger("Portfolio")


class PortfolioManager:
    """Manages portfolio tracking, performance, and reporting."""
    
    def __init__(self, config):
        self.config = config
        self.initial_capital = config.initial_capital
        self.equity_history = []
        self.daily_snapshots = []
        
        # Performance tracking
        self.returns_history = []
        
        # Persistence
        self.data_dir = Path(config.get("data.dir", "./data"))
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.perf_file = self.data_dir / "portfolio_performance.json"
        
        self._load_history()
    
    def record_equity(self, timestamp: str, equity: float):
        """Record equity at a point in time."""
        self.equity_history.append({
            "timestamp": timestamp,
            "equity": equity
        })
        
        # Calculate return
        if len(self.equity_history) > 1:
            prev_equity = self.equity_history[-2]["equity"]
            if prev_equity > 0:
                ret = (equity - prev_equity) / prev_equity
                self.returns_history.append(ret)
        
        # Keep only last 10000 entries
        if len(self.equity_history) > 10000:
            self.equity_history = self.equity_history[-10000:]
    
    def record_daily_snapshot(self, equity: float, stats: Dict):
        """Record end-of-day portfolio snapshot."""
        today = datetime.now().date().isoformat()
        
        # Check if we already recorded today
        if self.daily_snapshots and self.daily_snapshots[-1]["date"] == today:
            self.daily_snapshots[-1] = {
                "date": today,
                "equity": equity,
                "stats": stats,
            }
        else:
            self.daily_snapshots.append({
                "date": today,
                "equity": equity,
                "stats": stats,
            })
        
        # Keep last 365 days
        if len(self.daily_snapshots) > 365:
            self.daily_snapshots = self.daily_snapshots[-365:]
        
        self._save_history()
    
    def get_performance_metrics(self, current_equity: float) -> Dict:
        """Calculate comprehensive performance metrics."""
        if not self.equity_history:
            return {}
        
        equities = [e["equity"] for e in self.equity_history]
        
        # Basic metrics
        total_return = (current_equity - self.initial_capital) / self.initial_capital
        total_pnl = current_equity - self.initial_capital
        
        # Returns-based metrics
        if len(self.returns_history) > 1:
            returns = np.array(self.returns_history)
            avg_return = np.mean(returns)
            std_return = np.std(returns)
            
            # Sharpe ratio (annualized, assuming hourly data -> ~8760 periods)
            periods_per_year = 365 * 24  # hourly
            sharpe = (avg_return / std_return * np.sqrt(periods_per_year)) if std_return > 0 else 0
            
            # Sortino ratio (only downside deviation)
            downside = returns[returns < 0]
            downside_std = np.std(downside) if len(downside) > 0 else 0
            sortino = (avg_return / downside_std * np.sqrt(periods_per_year)) if downside_std > 0 else 0
            
            # Max drawdown
            peak = equities[0]
            max_dd = 0
            for eq in equities:
                if eq > peak:
                    peak = eq
                dd = (peak - eq) / peak if peak > 0 else 0
                max_dd = max(max_dd, dd)
            
            # Calmar ratio
            calmar = (total_return / max_dd) if max_dd > 0 else 0
            
            # Win streak / Loss streak
            win_streak = 0
            loss_streak = 0
            current_streak = 0
            for r in returns:
                if r > 0:
                    if current_streak >= 0:
                        current_streak += 1
                    else:
                        current_streak = 1
                    win_streak = max(win_streak, current_streak)
                else:
                    if current_streak <= 0:
                        current_streak -= 1
                    else:
                        current_streak = -1
                    loss_streak = max(loss_streak, abs(current_streak))
            
        else:
            avg_return = 0
            std_return = 0
            sharpe = 0
            sortino = 0
            max_dd = 0
            calmar = 0
            win_streak = 0
            loss_streak = 0
        
        metrics = {
            "initial_capital": self.initial_capital,
            "current_equity": current_equity,
            "total_return": total_return,
            "total_return_pct": total_return * 100,
            "total_pnl": total_pnl,
            "avg_return": avg_return,
            "std_return": std_return,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": max_dd,
            "max_drawdown_pct": max_dd * 100,
            "calmar_ratio": calmar,
            "win_streak": win_streak,
            "loss_streak": loss_streak,
            "data_points": len(self.equity_history),
        }
        
        return metrics
    
    def generate_report(self, current_equity: float, trade_stats: Dict,
                       risk_report: Dict) -> str:
        """Generate a human-readable performance report."""
        metrics = self.get_performance_metrics(current_equity)
        
        report = f"""
{'='*60}
📊 TRADING AGENT PERFORMANCE REPORT
{'='*60}

💰 PORTFOLIO SUMMARY
  Initial Capital:    ${self.initial_capital:,.2f}
  Current Equity:     ${current_equity:,.2f}
  Total P&L:          ${metrics.get('total_pnl', 0):+,.2f}
  Total Return:       {metrics.get('total_return_pct', 0):+.2f}%

📈 RISK METRICS
  Sharpe Ratio:       {metrics.get('sharpe_ratio', 0):.3f}
  Sortino Ratio:      {metrics.get('sortino_ratio', 0):.3f}
  Max Drawdown:       {metrics.get('max_drawdown_pct', 0):.2f}%
  Calmar Ratio:       {metrics.get('calmar_ratio', 0):.3f}

🔄 TRADING STATS
  Total Trades:       {trade_stats.get('total_trades', 0)}
  Win Rate:           {trade_stats.get('win_rate', 0):.1f}%
  Profit Factor:      {trade_stats.get('profit_factor', 0):.2f}
  Avg Win:            ${trade_stats.get('avg_win', 0):,.2f}
  Avg Loss:           ${trade_stats.get('avg_loss', 0):,.2f}
  Open Positions:     {trade_stats.get('open_positions', 0)}

🛡️ RISK STATUS
  Daily P&L:          ${risk_report.get('daily_pnl', 0):+,.2f}
  Weekly P&L:         ${risk_report.get('weekly_pnl', 0):+,.2f}
  Daily Loss Left:    ${risk_report.get('daily_loss_remaining', 0):,.2f}
  Current Drawdown:   {risk_report.get('drawdown_pct', 0)*100:.2f}%

{'='*60}
"""
        return report
    
    def _save_history(self):
        """Save performance history to disk."""
        data = {
            "equity_history": self.equity_history[-1000:],
            "daily_snapshots": self.daily_snapshots,
        }
        with open(self.perf_file, "w") as f:
            json.dump(data, f, indent=2, default=str)
    
    def _load_history(self):
        """Load performance history from disk."""
        if self.perf_file.exists():
            try:
                with open(self.perf_file, "r") as f:
                    data = json.load(f)
                self.equity_history = data.get("equity_history", [])
                self.daily_snapshots = data.get("daily_snapshots", [])
                logger.info(f"Portfolio history loaded: {len(self.equity_history)} data points")
            except Exception as e:
                logger.error(f"Error loading portfolio history: {e}")
