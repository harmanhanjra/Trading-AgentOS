"""
Main Trading Engine.
Orchestrates data fetching, strategy analysis, risk management,
and trade execution across all markets.
"""

import time
import signal
import sys
from datetime import datetime
from typing import Dict, List, Optional
from config import Config
from data.data_fetcher import DataFetcher
from strategies.technical import TechnicalStrategy
from strategies.ml_strategy import MLStrategy
from strategies.hybrid import HybridStrategy
from execution.paper_trader import PaperTrader
from execution.crypto_trader import CryptoTrader
from execution.forex_trader import ForexTrader
from risk.risk_manager import RiskManager
from portfolio import PortfolioManager
from utils.logger import setup_logger, get_logger


class TradingEngine:
    """
    Main trading engine that coordinates all components.
    
    Architecture:
    ┌─────────────┐     ┌──────────────┐     ┌─────────────────┐
    │ Data Fetcher│────▶│  Strategies  │────▶│ Risk Management │
    └─────────────┘     └──────────────┘     └─────────────────┘
                                                        │
    ┌─────────────┐     ┌──────────────┐               │
    │  Portfolio  │◀────│  Execution   │◀──────────────┘
    │   Manager   │     │  (Paper/Live)│
    └─────────────┘     └──────────────┘
    """
    
    def __init__(self, config_path: str = None):
        # Load configuration
        self.config = Config(config_path)
        
        # Setup logging
        self.logger = setup_logger(self.config)
        self.logger = get_logger("Engine")
        
        self.logger.info("=" * 60)
        self.logger.info("🤖 TRADING AGENT INITIALIZING")
        self.logger.info(f"  Mode: {self.config.trading_mode.upper()}")
        self.logger.info(f"  Strategy: {self.config.active_strategy.upper()}")
        self.logger.info(f"  Timeframe: {self.config.timeframe}")
        self.logger.info("=" * 60)
        
        # Initialize components
        self.data_fetcher = DataFetcher(self.config)
        self.risk_manager = RiskManager(self.config)
        self.portfolio = PortfolioManager(self.config)
        
        # Initialize strategy
        self.strategy = self._init_strategy()
        
        # Initialize execution
        self.executor = self._init_executor()
        
        # ML model tracking
        self.ml_last_train = {}
        
        # Running state
        self.running = False
        self.loop_count = 0
        self.start_time = None
        
        # Signal handling for graceful shutdown
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _init_strategy(self):
        """Initialize the active trading strategy."""
        strategy_name = self.config.active_strategy
        
        if strategy_name == "technical":
            self.logger.info("Strategy: Technical Analysis")
            return TechnicalStrategy(self.config)
        elif strategy_name == "ml":
            self.logger.info("Strategy: Machine Learning")
            strategy = MLStrategy(self.config)
            return strategy
        elif strategy_name == "hybrid":
            self.logger.info("Strategy: Hybrid (TA + ML + Sentiment)")
            return HybridStrategy(self.config)
        else:
            self.logger.warning(f"Unknown strategy '{strategy_name}', defaulting to hybrid")
            return HybridStrategy(self.config)
    
    def _init_executor(self):
        """Initialize the trade executor based on mode."""
        if self.config.is_paper:
            self.logger.info("Executor: Paper Trading (Simulated)")
            return PaperTrader(self.config)
        else:
            self.logger.info("Executor: Live Trading")
            return {
                "crypto": CryptoTrader(self.config),
                "forex": ForexTrader(self.config),
            }
    
    def start(self):
        """Start the trading engine main loop."""
        self.running = True
        self.start_time = datetime.now()
        loop_interval = self.config.get("trading.loop_interval", 60)
        
        self.logger.info(f"\n🚀 Trading Engine STARTED at {self.start_time}")
        self.logger.info(f"   Loop interval: {loop_interval}s")
        self.logger.info(f"   Crypto symbols: {self.config.crypto_symbols}")
        self.logger.info(f"   Forex symbols: {self.config.forex_symbols}")
        
        # Train ML models if needed
        if isinstance(self.strategy, (MLStrategy, HybridStrategy)):
            self._train_all_models()
        
        try:
            while self.running:
                self.loop_count += 1
                self._trading_loop()
                
                # Periodic reporting
                if self.loop_count % 60 == 0:  # Every ~60 loops
                    self._print_status()
                
                # Periodic model retraining
                if self.loop_count % 360 == 0:  # Every ~6 hours
                    self._check_retrain_models()
                
                # Sleep until next iteration
                time.sleep(loop_interval)
                
        except KeyboardInterrupt:
            self.logger.info("\n⚠️ Keyboard interrupt received")
        except Exception as e:
            self.logger.error(f"Engine error: {e}", exc_info=True)
        finally:
            self.stop()
    
    def stop(self):
        """Stop the trading engine gracefully."""
        self.running = False
        self.logger.info("\n🛑 Trading Engine STOPPING...")
        
        # Print final report
        self._print_final_report()
        
        # Clean up
        self.data_fetcher.close()
        
        if isinstance(self.executor, dict):
            if hasattr(self.executor.get("forex"), "close"):
                self.executor["forex"].close()
        
        self.logger.info("Trading Engine shutdown complete")
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        self.logger.info(f"\n⚠️ Signal {signum} received. Shutting down...")
        self.running = False
    
    def _trading_loop(self):
        """Single iteration of the main trading loop."""
        try:
            # 1. Check and manage existing positions (SL/TP/trailing)
            self._manage_positions()
            
            # 2. Scan crypto markets
            if self.config.get("markets.crypto.enabled", True):
                self._scan_market("crypto")
            
            # 3. Scan forex markets
            if self.config.get("markets.forex.enabled", True):
                self._scan_market("forex")
            
            # 4. Record equity
            self._record_equity()
            
            # 5. Update risk metrics
            self._update_risk()
            
        except Exception as e:
            self.logger.error(f"Trading loop error: {e}", exc_info=True)
    
    def _scan_market(self, market_type: str):
        """Scan a market for trading opportunities."""
        symbols = (self.config.crypto_symbols if market_type == "crypto" 
                   else self.config.forex_symbols)
        timeframe = self.config.timeframe
        
        for symbol in symbols:
            try:
                # Fetch data
                if market_type == "crypto":
                    df = self.data_fetcher.get_crypto_ohlcv(symbol, timeframe)
                else:
                    df = self.data_fetcher.get_forex_ohlcv(symbol, timeframe)
                
                if df is None or len(df) < 50:
                    continue
                
                # Check if already have a position in this symbol
                if self._has_position(symbol):
                    continue
                
                # Get strategy signal
                analysis = self.strategy.analyze(df, symbol)
                
                if analysis["signal"] == "HOLD":
                    continue
                
                # Check risk limits
                portfolio_value = self._get_portfolio_value()
                open_count = self._get_open_position_count()
                
                can_trade, reason = self.risk_manager.can_trade(
                    portfolio_value, open_count, 
                    self._get_all_positions()
                )
                
                if not can_trade:
                    self.logger.debug(f"Cannot trade {symbol}: {reason}")
                    continue
                
                # Calculate position details
                current_price = self.data_fetcher.get_current_price(symbol, market_type)
                if current_price <= 0:
                    continue
                
                atr = analysis.get("atr", 0)
                direction = analysis["signal"]
                confidence = analysis["confidence"]
                
                # Calculate SL/TP
                stop_loss = self.risk_manager.calculate_stop_loss(
                    current_price, direction, atr
                )
                take_profit = self.risk_manager.calculate_take_profit(
                    current_price, direction, atr
                )
                
                # Calculate position size
                position_size = self.risk_manager.calculate_position_size(
                    portfolio_value, current_price, stop_loss, confidence, atr
                )
                
                if position_size <= 0:
                    continue
                
                # Execute trade
                self._execute_trade(
                    symbol=symbol,
                    direction=direction,
                    entry_price=current_price,
                    size=position_size,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    market_type=market_type,
                    confidence=confidence,
                    reason=analysis.get("reason", ""),
                )
                
            except Exception as e:
                self.logger.error(f"Error scanning {symbol}: {e}")
    
    def _manage_positions(self):
        """Manage open positions: check SL/TP, trailing stops."""
        if self.config.is_paper:
            # Paper trader handles this internally
            closed = self.executor.check_positions(
                lambda sym, mt: self.data_fetcher.get_current_price(sym, mt)
            )
            for pos in closed:
                self.risk_manager.record_pnl(pos.get("pnl", 0))
        else:
            # Check live positions (iterate over copy since closing modifies list)
            for position in list(self._get_all_positions()):
                symbol = position["symbol"]
                market_type = position.get("market_type", "crypto")
                
                try:
                    current_price = self.data_fetcher.get_current_price(symbol, market_type)
                    if current_price <= 0:
                        continue
                    
                    # Check SL/TP
                    should_close = False
                    reason = ""
                    
                    if position["direction"] == "BUY":
                        if current_price <= position["stop_loss"]:
                            should_close = True
                            reason = "stop_loss"
                        elif current_price >= position["take_profit"]:
                            should_close = True
                            reason = "take_profit"
                    else:  # SELL
                        if current_price >= position["stop_loss"]:
                            should_close = True
                            reason = "stop_loss"
                        elif current_price <= position["take_profit"]:
                            should_close = True
                            reason = "take_profit"
                    
                    # Update trailing stop
                    new_sl = self.risk_manager.update_trailing_stop(position, current_price)
                    if new_sl and not should_close:
                        position["stop_loss"] = new_sl
                        # Modify order on exchange
                        if market_type == "crypto":
                            pass  # TODO: modify order on Binance
                        else:
                            self.executor["forex"].modify_position(position, stop_loss=new_sl)
                    
                    if should_close:
                        if market_type == "crypto":
                            result = self.executor["crypto"].close_position(position, reason)
                        else:
                            result = self.executor["forex"].close_position(position, reason)
                        
                        if result:
                            self.risk_manager.record_pnl(result.get("pnl", 0))
                
                except Exception as e:
                    self.logger.error(f"Error managing position {symbol}: {e}")
    
    def _execute_trade(self, symbol: str, direction: str, entry_price: float,
                       size: float, stop_loss: float, take_profit: float,
                       market_type: str, confidence: float, reason: str):
        """Execute a trade."""
        self.logger.info(
            f"\n{'='*50}\n"
            f"📊 TRADE SIGNAL: {direction} {symbol}\n"
            f"  Confidence: {confidence:.2%}\n"
            f"  Entry: {entry_price:.6f}\n"
            f"  Size: {size:.6f}\n"
            f"  Stop Loss: {stop_loss:.6f}\n"
            f"  Take Profit: {take_profit:.6f}\n"
            f"  Reason: {reason}\n"
            f"{'='*50}"
        )
        
        if self.config.is_paper:
            result = self.executor.open_position(
                symbol=symbol,
                direction=direction,
                entry_price=entry_price,
                size=size,
                stop_loss=stop_loss,
                take_profit=take_profit,
                market_type=market_type,
            )
        else:
            executor = self.executor.get(market_type)
            if executor:
                result = executor.open_position(
                    symbol=symbol,
                    direction=direction,
                    entry_price=entry_price,
                    size=size,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                )
            else:
                self.logger.error(f"No executor for market type: {market_type}")
                return
        
        if result:
            self.logger.info(f"✅ Trade executed: {direction} {symbol}")
    
    def _train_all_models(self):
        """Train ML models for all symbols."""
        if not hasattr(self.strategy, "train_model"):
            # For hybrid strategy, access the ML component
            if hasattr(self.strategy, "ml"):
                ml_strategy = self.strategy.ml
            else:
                return
        else:
            ml_strategy = self.strategy
        
        all_symbols = self.config.crypto_symbols + self.config.forex_symbols
        
        for symbol in all_symbols:
            try:
                # Determine market type
                if symbol in self.config.crypto_symbols:
                    df = self.data_fetcher.get_crypto_ohlcv(symbol, "1h", limit=1000)
                else:
                    df = self.data_fetcher.get_forex_ohlcv(symbol, "H1", limit=1000)
                
                if df is not None and len(df) > 100:
                    ml_strategy.train_model(df, symbol)
            except Exception as e:
                self.logger.error(f"Error training model for {symbol}: {e}")
    
    def _check_retrain_models(self):
        """Check if any ML models need retraining."""
        if not hasattr(self.strategy, "ml"):
            if hasattr(self.strategy, "train_model"):
                ml_strategy = self.strategy
            else:
                return
        else:
            ml_strategy = self.strategy.ml
        
        if not hasattr(ml_strategy, "should_retrain"):
            return
        
        all_symbols = self.config.crypto_symbols + self.config.forex_symbols
        
        for symbol in all_symbols:
            if ml_strategy.should_retrain(symbol):
                try:
                    if symbol in self.config.crypto_symbols:
                        df = self.data_fetcher.get_crypto_ohlcv(symbol, "1h", limit=1000)
                    else:
                        df = self.data_fetcher.get_forex_ohlcv(symbol, "H1", limit=1000)
                    
                    if df is not None and len(df) > 100:
                        ml_strategy.train_model(df, symbol)
                except Exception as e:
                    self.logger.error(f"Error retraining model for {symbol}: {e}")
    
    def _has_position(self, symbol: str) -> bool:
        """Check if we already have an open position in a symbol."""
        positions = self._get_all_positions()
        return any(p.get("symbol") == symbol for p in positions)
    
    def _get_all_positions(self) -> List[Dict]:
        """Get all open positions."""
        if self.config.is_paper:
            return self.executor.positions
        else:
            positions = []
            if "crypto" in self.executor:
                positions.extend(self.executor["crypto"].positions)
            if "forex" in self.executor:
                positions.extend(self.executor["forex"].positions)
            return positions
    
    def _get_open_position_count(self) -> int:
        """Get count of open positions."""
        return len(self._get_all_positions())
    
    def _get_portfolio_value(self) -> float:
        """Get current portfolio value."""
        if self.config.is_paper:
            return self.executor.get_portfolio_value(
                lambda sym, mt: self.data_fetcher.get_current_price(sym, mt)
            )
        else:
            # For live, get from exchange
            total = self.config.initial_capital
            if "crypto" in self.executor:
                balance = self.executor["crypto"].get_balance()
                if balance and "total" in balance:
                    usdt = balance["total"].get("USDT", 0)
                    total = float(usdt) if usdt else total
            if "forex" in self.executor:
                balance = self.executor["forex"].get_balance()
                if balance:
                    total = float(balance.get("equity", total))
            return total
    
    def _record_equity(self):
        """Record current equity for performance tracking."""
        equity = self._get_portfolio_value()
        timestamp = datetime.now().isoformat()
        self.portfolio.record_equity(timestamp, equity)
        self.risk_manager.update_equity(equity)
    
    def _update_risk(self):
        """Update risk metrics."""
        equity = self._get_portfolio_value()
        self.risk_manager.update_equity(equity)
    
    def _print_status(self):
        """Print periodic status update."""
        equity = self._get_portfolio_value()
        pnl = equity - self.config.initial_capital
        pnl_pct = (pnl / self.config.initial_capital) * 100
        
        stats = self.executor.get_stats() if self.config.is_paper else {}
        
        self.logger.info(
            f"\n📊 STATUS UPDATE | Loop #{self.loop_count} | "
            f"Equity: ${equity:,.2f} ({pnl_pct:+.2f}%) | "
            f"Open: {self._get_open_position_count()} | "
            f"Trades: {stats.get('total_trades', 'N/A')} | "
            f"Win Rate: {stats.get('win_rate', 'N/A')}%"
        )
    
    def _print_final_report(self):
        """Print final performance report when stopping."""
        try:
            equity = self._get_portfolio_value()
            
            if self.config.is_paper:
                stats = self.executor.get_stats()
            else:
                stats = {"total_trades": 0, "win_rate": 0}
            
            risk_report = self.risk_manager.get_risk_report(equity)
            report = self.portfolio.generate_report(equity, stats, risk_report)
            self.logger.info(report)
            
        except Exception as e:
            self.logger.error(f"Error generating final report: {e}")
