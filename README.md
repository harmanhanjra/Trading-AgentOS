# 🤖 Trading Agent - Intelligent Multi-Strategy Trading System

> A professional-grade, modular trading bot supporting **Forex** and **Crypto** markets with **Technical Analysis**, **Machine Learning**, and **Hybrid** strategies.

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                     TRADING ENGINE                            │
│  ┌────────────┐   ┌──────────────┐   ┌──────────────────┐   │
│  │ Data Fetcher│──▶│  Strategies  │──▶│ Risk Management  │   │
│  │ (Crypto/   │   │ • Technical  │   │ • Position Size  │   │
│  │  Forex)    │   │ • ML         │   │ • Stop Loss      │   │
│  └────────────┘   │ • Hybrid     │   │ • Take Profit    │   │
│                    └──────────────┘   │ • Trailing Stop  │   │
│                                       │ • Drawdown Limit │   │
│                    ┌──────────────┐   └──────────────────┘   │
│  ┌────────────┐   │  Execution   │           │               │
│  │  Portfolio  │◀──│  • Paper     │◀──────────┘               │
│  │  Manager   │   │  • Binance   │                            │
│  │  • Stats   │   │  • MT5 Forex │                            │
│  │  • Reports │   └──────────────┘                            │
│  └────────────┘                                                │
└──────────────────────────────────────────────────────────────┘
```

---

## ⚡ Quick Start

### 1. Install Dependencies

```bash
cd trading_agent
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
# Edit .env with your credentials
```

### 3. Run Paper Trading (Simulated - No Real Money)

```bash
python main.py
```

### 4. Run Live Trading (Real Money!)

```bash
python main.py --mode live
```

---

## 📋 Features

### 🎯 Trading Modes
- **Paper Trading**: Full simulation with realistic market data. Perfect for testing strategies.
- **Live Trading**: Real trades on Binance (crypto) and MetaTrader 5 (forex).
- **Seamless switching**: Move from paper to live with a single flag.

### 📊 Strategies

| Strategy | Description | Best For |
|----------|-------------|----------|
| **Technical** | RSI, MACD, Bollinger Bands, EMA, Stochastic, ADX, Volume | All markets, reliable signals |
| **Machine Learning** | Random Forest / Gradient Boosting on 30+ features | Pattern recognition |
| **Hybrid** | Combines TA + ML + Sentiment with weighted voting | Most robust |

### 🛡️ Risk Management
- ✅ Max risk per trade (configurable %)
- ✅ Daily & weekly loss limits
- ✅ Max drawdown kill switch
- ✅ Trailing stop loss
- ✅ Break-even auto-adjustment
- ✅ Position sizing (Kelly, ATR, Fixed, Percent Risk)
- ✅ Correlated position limits
- ✅ Max open positions limit

### 💹 Supported Markets
- **Crypto**: BTC/USDT, ETH/USDT, SOL/USDT, BNB/USDT, etc. (via Binance)
- **Forex**: EURUSD, GBPUSD, USDJPY, XAUUSD, etc. (via MetaTrader 5)

### 📈 Technical Indicators (30+)
RSI, MACD, Bollinger Bands, EMA, SMA, ATR, Stochastic, ADX, OBV, VWAP, Volume Analysis, Momentum, and more.

### 🤖 ML Features (30+)
Returns, Log Returns, Moving Average Ratios, RSI, MACD, BB Position, Volume Ratios, Volatility, ATR, Momentum, Lagged Returns, Stochastic, Price Patterns, and more.

---

## 🎮 Usage

### Command Line

```bash
# Paper trading with hybrid strategy (default)
python main.py

# Paper trading with technical analysis only
python main.py --strategy technical

# Paper trading with ML only
python main.py --strategy ml

# Live trading with hybrid strategy
python main.py --mode live --strategy hybrid

# Use custom config file
python main.py --config my_config.yaml

# Override symbols
python main.py --symbols "BTC/USDT,ETH/USDT,SOL/USDT"

# Change timeframe
python main.py --timeframe 15m

# Show performance report
python main.py --report

# Train ML models only
python main.py --train
```

### Configuration (config.yaml)

Key settings in `config.yaml`:

```yaml
trading:
  mode: paper          # "paper" or "live"
  timeframe: 1h        # 1m, 5m, 15m, 1h, 4h, 1d
  loop_interval: 60    # seconds between iterations

strategy:
  active: hybrid       # "technical", "ml", or "hybrid"
  confidence_threshold: 0.65

risk:
  max_risk_per_trade: 0.02    # 2% of account
  max_daily_loss: 0.05        # 5% max daily loss
  max_open_positions: 5
  max_leverage: 10.0
  position_sizing: kelly      # "fixed", "kelly", "atr", "percent_risk"
```

---

## 🔧 Setup Guide

### Binance Setup (Crypto)

1. Create account at [binance.com](https://www.binance.com)
2. Enable API access in Settings → API Management
3. Create API key with **Spot Trading** enabled
4. **Important**: Enable IP whitelist for security
5. Copy keys to `.env`:
   ```
   BINANCE_API_KEY=your_key
   BINANCE_SECRET_KEY=your_secret
   ```

### MetaTrader 5 Setup (Forex)

1. Download MT5 from your broker (OANDA, IC Markets, Pepperstone, etc.)
2. Install the MetaTrader5 Python package:
   ```bash
   pip install MetaTrader5
   ```
3. Login with your broker credentials
4. Copy credentials to `.env`:
   ```
   MT5_LOGIN=12345678
   MT5_PASSWORD=your_password
   MT5_SERVER=YourBroker-Server
   ```
> **Note**: MT5 Python package is Windows-only. For Linux/Mac, use paper trading mode.

---

## 📊 Performance Tracking

The agent automatically tracks:
- **Returns**: Total return %, Sharpe ratio, Sortino ratio
- **Risk**: Max drawdown, Calmar ratio, daily/weekly P&L
- **Trades**: Win rate, profit factor, average win/loss
- **Reports**: Human-readable reports printed periodically and on shutdown

View your current report:
```bash
python main.py --report
```

---

## 📁 Project Structure

```
trading_agent/
├── main.py              # Entry point
├── config.py            # Configuration loader
├── config.yaml          # Main configuration
├── engine.py            # Trading engine orchestrator
├── portfolio.py         # Portfolio tracking & reports
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variables template
├── README.md            # This file
├── strategies/
│   ├── technical.py     # Technical analysis strategy
│   ├── ml_strategy.py   # Machine learning strategy
│   └── hybrid.py        # Combined strategy
├── execution/
│   ├── paper_trader.py  # Paper trading simulator
│   ├── crypto_trader.py # Live Binance trading
│   └── forex_trader.py  # Live MT5 trading
├── risk/
│   └── risk_manager.py  # Risk management engine
├── data/
│   └── data_fetcher.py  # Market data fetcher
└── utils/
    └── logger.py        # Logging configuration
```

---

## ⚠️ Important Disclaimers

1. **Trading Risk**: Trading forex and crypto involves substantial risk of loss. Past performance does not guarantee future results.
2. **Paper First**: Always test extensively in paper trading mode before going live.
3. **Start Small**: When going live, start with minimal capital.
4. **No Guarantees**: This tool provides signals, not financial advice.
5. **Monitor**: Never leave a live trading bot completely unmonitored.
6. **Regulations**: Ensure trading is legal in your jurisdiction.

---

## 🔄 Development

### Adding a New Strategy

1. Create a new file in `strategies/`
2. Implement an `analyze(df, symbol)` method returning `{"signal": "BUY/SELL/HOLD", "confidence": 0.0-1.0, "reason": "..."}`
3. Register it in `engine.py` → `_init_strategy()`

### Adding a New Exchange

1. Create a new file in `execution/`
2. Implement `open_position()` and `close_position()` methods
3. Register in `engine.py` → `_init_executor()`

---

## 📞 Support

For issues, feature requests, or questions, please open an issue on the project repository.

---

**Happy Trading! 🚀📈**
