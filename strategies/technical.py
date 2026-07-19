"""
Technical Analysis Strategy Module.
Implements multiple TA-based signals: RSI, MACD, Bollinger Bands, EMA, 
Stochastic, ADX, Volume analysis, and more.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from utils.logger import get_logger

logger = get_logger("Strategy.Technical")


class TechnicalAnalyzer:
    """Calculate technical indicators on price data."""
    
    @staticmethod
    def rsi(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Relative Strength Index."""
        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0.0)
        loss = -delta.where(delta < 0, 0.0)
        avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
        rs = avg_gain / avg_loss
        return 100 - (100 / (1 + rs))
    
    @staticmethod
    def macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, 
             signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """MACD Line, Signal Line, and Histogram."""
        ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
        ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line
        return macd_line, signal_line, histogram
    
    @staticmethod
    def bollinger_bands(df: pd.DataFrame, period: int = 20, 
                        std_dev: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Bollinger Bands: upper, middle, lower."""
        middle = df["close"].rolling(window=period).mean()
        std = df["close"].rolling(window=period).std()
        upper = middle + std_dev * std
        lower = middle - std_dev * std
        return upper, middle, lower
    
    @staticmethod
    def ema(df: pd.DataFrame, period: int) -> pd.Series:
        """Exponential Moving Average."""
        return df["close"].ewm(span=period, adjust=False).mean()
    
    @staticmethod
    def sma(df: pd.DataFrame, period: int) -> pd.Series:
        """Simple Moving Average."""
        return df["close"].rolling(window=period).mean()
    
    @staticmethod
    def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Average True Range."""
        high_low = df["high"] - df["low"]
        high_close = np.abs(df["high"] - df["close"].shift())
        low_close = np.abs(df["low"] - df["close"].shift())
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        return true_range.rolling(window=period).mean()
    
    @staticmethod
    def stochastic(df: pd.DataFrame, k_period: int = 14, 
                   d_period: int = 3) -> Tuple[pd.Series, pd.Series]:
        """Stochastic Oscillator."""
        low_min = df["low"].rolling(window=k_period).min()
        high_max = df["high"].rolling(window=k_period).max()
        denom = high_max - low_min
        # Avoid division by zero
        denom = denom.replace(0, np.nan)
        k = 100 * (df["close"] - low_min) / denom
        k = k.fillna(50)  # Neutral value when range is zero
        d = k.rolling(window=d_period).mean()
        return k, d
    
    @staticmethod
    def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Average Directional Index."""
        high = df["high"]
        low = df["low"]
        close = df["close"]
        
        plus_dm = high.diff()
        minus_dm = -low.diff()
        
        plus_dm = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0.0)
        minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0.0)
        
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)
        
        atr = tr.ewm(alpha=1/period, min_periods=period).mean()
        plus_di = 100 * plus_dm.ewm(alpha=1/period, min_periods=period).mean() / atr
        minus_di = 100 * minus_dm.ewm(alpha=1/period, min_periods=period).mean() / atr
        
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
        adx = dx.ewm(alpha=1/period, min_periods=period).mean()
        return adx
    
    @staticmethod
    def volume_analysis(df: pd.DataFrame, period: int = 20) -> pd.Series:
        """Volume SMA ratio (current volume / average volume)."""
        vol_sma = df["volume"].rolling(window=period).mean()
        return df["volume"] / vol_sma
    
    @staticmethod
    def obv(df: pd.DataFrame) -> pd.Series:
        """On-Balance Volume."""
        obv = [0]
        for i in range(1, len(df)):
            if df["close"].iloc[i] > df["close"].iloc[i-1]:
                obv.append(obv[-1] + df["volume"].iloc[i])
            elif df["close"].iloc[i] < df["close"].iloc[i-1]:
                obv.append(obv[-1] - df["volume"].iloc[i])
            else:
                obv.append(obv[-1])
        return pd.Series(obv, index=df.index)
    
    @staticmethod
    def vwap(df: pd.DataFrame) -> pd.Series:
        """Volume Weighted Average Price."""
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        cumulative_tp_vol = (typical_price * df["volume"]).cumsum()
        cumulative_vol = df["volume"].cumsum()
        return cumulative_tp_vol / cumulative_vol


class TechnicalStrategy:
    """Technical Analysis based trading strategy."""
    
    def __init__(self, config):
        self.config = config
        self.analyzer = TechnicalAnalyzer()
        self.indicator_weights = {
            "rsi": 0.15,
            "macd": 0.20,
            "bollinger": 0.15,
            "ema_cross": 0.15,
            "stochastic": 0.10,
            "adx_trend": 0.10,
            "volume": 0.10,
            "obv": 0.05,
        }
    
    def analyze(self, df: pd.DataFrame, symbol: str) -> Dict:
        """
        Perform full technical analysis on price data.
        Returns signal dict with direction, confidence, and details.
        """
        if len(df) < 50:
            return {"signal": "HOLD", "confidence": 0.0, "reason": "Insufficient data"}
        
        signals = {}
        weighted_score = 0.0
        
        # === RSI Analysis ===
        rsi = self.analyzer.rsi(df, self.config.rsi_oversold if False else 14)
        rsi_current = rsi.iloc[-1]
        rsi_prev = rsi.iloc[-2] if len(rsi) > 1 else rsi_current
        
        if rsi_current < self.config.rsi_oversold:
            signals["rsi"] = 1.0  # Oversold -> Buy
            if rsi_current < rsi_prev:
                signals["rsi"] = 0.5  # Still falling, less confident
        elif rsi_current > self.config.rsi_overbought:
            signals["rsi"] = -1.0  # Overbought -> Sell
            if rsi_current > rsi_prev:
                signals["rsi"] = -0.5
        else:
            # Neutral zone - check for divergence
            if rsi_current < 45:
                signals["rsi"] = 0.3
            elif rsi_current > 55:
                signals["rsi"] = -0.3
            else:
                signals["rsi"] = 0.0
        
        # === MACD Analysis ===
        macd_line, signal_line, histogram = self.analyzer.macd(
            df, self.config.macd_fast, self.config.macd_slow, self.config.macd_signal
        )
        
        if len(histogram.dropna()) > 2:
            hist_current = histogram.iloc[-1]
            hist_prev = histogram.iloc[-2]
            
            if hist_current > 0 and hist_prev <= 0:
                signals["macd"] = 1.0  # Bullish crossover
            elif hist_current < 0 and hist_prev >= 0:
                signals["macd"] = -1.0  # Bearish crossover
            elif hist_current > 0:
                signals["macd"] = 0.5 if hist_current > hist_prev else 0.2
            elif hist_current < 0:
                signals["macd"] = -0.5 if hist_current < hist_prev else -0.2
            else:
                signals["macd"] = 0.0
        else:
            signals["macd"] = 0.0
        
        # === Bollinger Bands Analysis ===
        bb_upper, bb_middle, bb_lower = self.analyzer.bollinger_bands(
            df, self.config.bb_period, self.config.bb_std
        )
        
        if len(bb_upper.dropna()) > 0:
            close = df["close"].iloc[-1]
            bb_width = (bb_upper.iloc[-1] - bb_lower.iloc[-1]) / bb_middle.iloc[-1]
            
            if close <= bb_lower.iloc[-1]:
                signals["bollinger"] = 1.0  # Price at lower band -> Buy
            elif close >= bb_upper.iloc[-1]:
                signals["bollinger"] = -1.0  # Price at upper band -> Sell
            elif close < bb_middle.iloc[-1]:
                signals["bollinger"] = 0.3
            elif close > bb_middle.iloc[-1]:
                signals["bollinger"] = -0.3
            else:
                signals["bollinger"] = 0.0
        else:
            signals["bollinger"] = 0.0
        
        # === EMA Crossover ===
        ema_short = self.analyzer.ema(df, self.config.get("strategy.technical.ema_short", 9))
        ema_medium = self.analyzer.ema(df, self.config.get("strategy.technical.ema_medium", 21))
        ema_long = self.analyzer.ema(df, self.config.get("strategy.technical.ema_long", 50))
        
        if len(ema_short.dropna()) > 2 and len(ema_long.dropna()) > 2:
            if (ema_short.iloc[-1] > ema_medium.iloc[-1] > ema_long.iloc[-1]):
                signals["ema_cross"] = 1.0  # Strong uptrend
            elif (ema_short.iloc[-1] < ema_medium.iloc[-1] < ema_long.iloc[-1]):
                signals["ema_cross"] = -1.0  # Strong downtrend
            elif ema_short.iloc[-1] > ema_medium.iloc[-1]:
                signals["ema_cross"] = 0.4
            elif ema_short.iloc[-1] < ema_medium.iloc[-1]:
                signals["ema_cross"] = -0.4
            else:
                signals["ema_cross"] = 0.0
        else:
            signals["ema_cross"] = 0.0
        
        # === Stochastic ===
        stoch_k, stoch_d = self.analyzer.stochastic(df)
        
        if len(stoch_k.dropna()) > 2:
            k_val = stoch_k.iloc[-1]
            d_val = stoch_d.iloc[-1]
            stoch_oversold = self.config.get("strategy.technical.stoch_oversold", 20)
            stoch_overbought = self.config.get("strategy.technical.stoch_overbought", 80)
            
            if k_val < stoch_oversold and d_val < stoch_oversold:
                signals["stochastic"] = 1.0
            elif k_val > stoch_overbought and d_val > stoch_overbought:
                signals["stochastic"] = -1.0
            elif k_val > d_val and k_val < 50:
                signals["stochastic"] = 0.4
            elif k_val < d_val and k_val > 50:
                signals["stochastic"] = -0.4
            else:
                signals["stochastic"] = 0.0
        else:
            signals["stochastic"] = 0.0
        
        # === ADX (Trend Strength) ===
        adx = self.analyzer.adx(df, self.config.get("strategy.technical.adx_period", 14))
        adx_threshold = self.config.get("strategy.technical.adx_threshold", 25)
        
        if len(adx.dropna()) > 0:
            adx_val = adx.iloc[-1]
            if adx_val > adx_threshold:
                # Strong trend - use EMA direction to determine sign
                if ema_short.iloc[-1] > ema_long.iloc[-1]:
                    signals["adx_trend"] = 0.8  # Strong uptrend
                else:
                    signals["adx_trend"] = -0.8  # Strong downtrend
            else:
                signals["adx_trend"] = 0.0  # No trend / ranging
        else:
            signals["adx_trend"] = 0.0
        
        # === Volume Analysis ===
        vol_ratio = self.analyzer.volume_analysis(df)
        spike_mult = self.config.get("strategy.technical.volume_spike_multiplier", 1.5)
        
        if len(vol_ratio.dropna()) > 0:
            if vol_ratio.iloc[-1] > spike_mult:
                # Volume spike confirms direction
                if df["close"].iloc[-1] > df["close"].iloc[-2]:
                    signals["volume"] = 0.8
                else:
                    signals["volume"] = -0.8
            elif vol_ratio.iloc[-1] > 1.0:
                signals["volume"] = 0.2 if df["close"].iloc[-1] > df["close"].iloc[-2] else -0.2
            else:
                signals["volume"] = 0.0
        else:
            signals["volume"] = 0.0
        
        # === OBV ===
        obv = self.analyzer.obv(df)
        if len(obv) > 10:
            obv_sma = obv.rolling(10).mean()
            if obv.iloc[-1] > obv_sma.iloc[-1]:
                signals["obv"] = 0.5
            elif obv.iloc[-1] < obv_sma.iloc[-1]:
                signals["obv"] = -0.5
            else:
                signals["obv"] = 0.0
        else:
            signals["obv"] = 0.0
        
        # === Calculate Weighted Score ===
        total_weight = sum(self.indicator_weights.values())
        for indicator, score in signals.items():
            weighted_score += score * self.indicator_weights.get(indicator, 0)
        
        # Normalize to [-1, 1]
        normalized_score = weighted_score / total_weight if total_weight > 0 else 0
        
        # === Determine Signal ===
        confidence = abs(normalized_score)
        threshold = self.config.get("strategy.confidence_threshold", 0.65)
        
        if normalized_score > 0.15 and confidence >= threshold * 0.5:
            signal = "BUY"
        elif normalized_score < -0.15 and confidence >= threshold * 0.5:
            signal = "SELL"
        else:
            signal = "HOLD"
        
        # === ATR for dynamic SL/TP ===
        atr_val = self.analyzer.atr(df)
        atr_current = atr_val.iloc[-1] if len(atr_val.dropna()) > 0 else 0
        
        result = {
            "signal": signal,
            "confidence": confidence,
            "score": normalized_score,
            "direction": 1 if signal == "BUY" else (-1 if signal == "SELL" else 0),
            "indicators": signals,
            "rsi": float(rsi_current) if not np.isnan(rsi_current) else 50,
            "atr": float(atr_current) if not np.isnan(atr_current) else 0,
            "reason": self._generate_reason(signals, signal),
            "timestamp": df.index[-1].isoformat() if hasattr(df.index[-1], 'isoformat') else str(df.index[-1])
        }
        
        logger.debug(f"Technical analysis for {symbol}: {signal} (conf: {confidence:.2f}, score: {normalized_score:.3f})")
        return result
    
    def _generate_reason(self, signals: Dict, signal: str) -> str:
        """Generate human-readable reason for the signal."""
        reasons = []
        
        for indicator, value in signals.items():
            if abs(value) >= 0.7:
                direction = "bullish" if value > 0 else "bearish"
                reasons.append(f"{indicator}: {direction}")
        
        if reasons:
            return f"{signal} - " + ", ".join(reasons[:3])
        return f"{signal} - Mixed signals"
