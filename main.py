#!/usr/bin/env python3
"""
Trading Agent - Main Entry Point
=================================
An intelligent multi-strategy trading agent for Forex and Crypto markets.

Usage:
    python main.py                    # Run with default config (paper trading)
    python main.py --mode live        # Run in live trading mode
    python main.py --mode paper       # Run in paper trading mode
    python main.py --strategy technical  # Use technical analysis only
    python main.py --strategy ml      # Use ML strategy only
    python main.py --strategy hybrid  # Use hybrid strategy (default)
    python main.py --config my.yaml   # Use custom config file
    python main.py --report           # Show performance report and exit
    python main.py --train            # Train ML models only
"""

import argparse
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import Config
from engine import TradingEngine
from utils.logger import get_logger


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="🤖 Trading Agent - Intelligent Multi-Strategy Trading System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                           # Start paper trading with hybrid strategy
  python main.py --mode live --strategy ml # Live trading with ML strategy
  python main.py --report                  # Show performance report
  python main.py --train                   # Train ML models only
        """
    )
    
    parser.add_argument(
        "--mode", "-m",
        choices=["paper", "live"],
        default=None,
        help="Trading mode: 'paper' (simulated) or 'live' (real money)"
    )
    
    parser.add_argument(
        "--strategy", "-s",
        choices=["technical", "ml", "hybrid"],
        default=None,
        help="Trading strategy to use"
    )
    
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="Path to config YAML file"
    )
    
    parser.add_argument(
        "--report", "-r",
        action="store_true",
        help="Show performance report and exit"
    )
    
    parser.add_argument(
        "--train", "-t",
        action="store_true",
        help="Train ML models only and exit"
    )
    
    parser.add_argument(
        "--symbols",
        type=str,
        default=None,
        help="Comma-separated list of symbols to trade (overrides config)"
    )
    
    parser.add_argument(
        "--timeframe",
        type=str,
        default=None,
        help="Trading timeframe (e.g., 5m, 15m, 1h, 4h, 1d)"
    )
    
    return parser.parse_args()


def show_report(config_path=None):
    """Show current performance report."""
    from portfolio import PortfolioManager
    from execution.paper_trader import PaperTrader
    
    config = Config(config_path)
    portfolio = PortfolioManager(config)
    paper = PaperTrader(config)
    
    stats = paper.get_stats()
    equity = paper.balance + sum(p.get("pnl", 0) for p in paper.positions)
    
    risk_report = {
        "daily_pnl": 0,
        "weekly_pnl": 0,
        "daily_loss_remaining": 0,
        "drawdown_pct": 0,
    }
    
    report = portfolio.generate_report(equity, stats, risk_report)
    print(report)


def train_models(config_path=None):
    """Train ML models for all configured symbols."""
    config = Config(config_path)
    logger = get_logger("Train")
    
    from data.data_fetcher import DataFetcher
    from strategies.ml_strategy import MLStrategy
    
    data_fetcher = DataFetcher(config)
    ml_strategy = MLStrategy(config)
    
    all_symbols = config.crypto_symbols + config.forex_symbols
    
    logger.info(f"Training ML models for {len(all_symbols)} symbols...")
    
    for symbol in all_symbols:
        logger.info(f"Training {symbol}...")
        try:
            if symbol in config.crypto_symbols:
                df = data_fetcher.get_crypto_ohlcv(symbol, "1h", limit=1000)
            else:
                df = data_fetcher.get_forex_ohlcv(symbol, "H1", limit=1000)
            
            if df is not None and len(df) > 100:
                success = ml_strategy.train_model(df, symbol)
                if success:
                    logger.info(f"✅ Model trained for {symbol}")
                else:
                    logger.warning(f"⚠️ Model training failed for {symbol}")
            else:
                logger.warning(f"Not enough data for {symbol}")
        except Exception as e:
            logger.error(f"Error training {symbol}: {e}")
    
    data_fetcher.close()
    logger.info("Training complete!")


def main():
    """Main entry point."""
    args = parse_args()
    
    # Handle special modes
    if args.report:
        show_report(args.config)
        return
    
    if args.train:
        train_models(args.config)
        return
    
    # Print startup banner
    print("""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║   🤖  TRADING AGENT  -  Intelligent Multi-Strategy Bot     ║
║                                                              ║
║   Markets: Crypto (Binance) + Forex (MetaTrader 5)          ║
║   Strategies: Technical Analysis | ML | Hybrid              ║
║   Modes: Paper Trading | Live Trading                       ║
║                                                              ║
║   ⚠️  Trading involves risk. Past performance ≠ results.    ║
║   ⚠️  Always test with paper trading first!                 ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Start trading engine
    config_path = args.config
    
    # Override config with command line args
    engine = TradingEngine(config_path)
    
    if args.mode:
        engine.config._config["trading"]["mode"] = args.mode
        engine.executor = engine._init_executor()
    
    if args.strategy:
        engine.config._config["strategy"]["active"] = args.strategy
        engine.strategy = engine._init_strategy()
    
    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",")]
        engine.config._config["markets"]["crypto"]["symbols"] = symbols
    
    if args.timeframe:
        engine.config._config["trading"]["timeframe"] = args.timeframe
    
    # Warn if live trading
    if engine.config.is_live:
        print("\n" + "=" * 60)
        print("⚠️  WARNING: LIVE TRADING MODE ENABLED")
        print("⚠️  Real money will be used!")
        print("⚠️  Make sure you understand the risks.")
        print("=" * 60)
        response = input("\nType 'YES' to confirm live trading: ")
        if response != "YES":
            print("Live trading cancelled. Switching to paper mode.")
            engine.config._config["trading"]["mode"] = "paper"
            engine.executor = engine._init_executor()
    
    # Start the engine
    engine.start()


if __name__ == "__main__":
    main()
