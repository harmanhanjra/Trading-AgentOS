"""
Hybrid Strategy Module.
Combines Technical Analysis, ML, and Sentiment signals into a unified trading decision.
"""

import numpy as np
from typing import Dict
from strategies.technical import TechnicalStrategy
from strategies.ml_strategy import MLStrategy
from utils.logger import get_logger

logger = get_logger("Strategy.Hybrid")


class HybridStrategy:
    """Combines multiple strategy signals for robust trading decisions."""
    
    def __init__(self, config):
        self.config = config
        self.technical = TechnicalStrategy(config)
        self.ml = MLStrategy(config)
        
        # Weights
        self.tech_weight = config.get("strategy.hybrid.technical_weight", 0.4)
        self.ml_weight = config.get("strategy.hybrid.ml_weight", 0.4)
        self.sentiment_weight = config.get("strategy.hybrid.sentiment_weight", 0.2)
        self.min_agreement = config.get("strategy.hybrid.min_agreement", 2)
        self.confidence_threshold = config.get("strategy.confidence_threshold", 0.65)
    
    def analyze(self, df, symbol: str) -> Dict:
        """
        Run all sub-strategies and combine their signals.
        """
        # Get signals from each strategy
        tech_signal = self.technical.analyze(df, symbol)
        ml_signal = self.ml.predict(df, symbol)
        
        # Simple momentum-based "sentiment" proxy
        sentiment_signal = self._analyze_sentiment(df)
        
        # === Combine signals ===
        signals = {
            "technical": tech_signal,
            "ml": ml_signal,
            "sentiment": sentiment_signal,
        }
        
        # Calculate weighted score
        scores = []
        weights = []
        
        if tech_signal["confidence"] > 0:
            scores.append(tech_signal["score"] if "score" in tech_signal else 
                         (1 if tech_signal["signal"] == "BUY" else -1 if tech_signal["signal"] == "SELL" else 0))
            weights.append(self.tech_weight)
        
        if ml_signal["confidence"] > 0:
            ml_score = 1 if ml_signal["signal"] == "BUY" else -1 if ml_signal["signal"] == "SELL" else 0
            scores.append(ml_score * ml_signal["confidence"])
            weights.append(self.ml_weight)
        
        if sentiment_signal["confidence"] > 0:
            sent_score = 1 if sentiment_signal["signal"] == "BUY" else -1 if sentiment_signal["signal"] == "SELL" else 0
            scores.append(sent_score * sentiment_signal["confidence"])
            weights.append(self.sentiment_weight)
        
        if not scores:
            return {"signal": "HOLD", "confidence": 0.0, "reason": "No valid signals"}
        
        # Weighted average
        total_weight = sum(weights)
        combined_score = sum(s * w for s, w in zip(scores, weights)) / total_weight
        
        # Count agreement
        buy_votes = sum(1 for s in [tech_signal, ml_signal, sentiment_signal] if s["signal"] == "BUY" and s["confidence"] > 0.3)
        sell_votes = sum(1 for s in [tech_signal, ml_signal, sentiment_signal] if s["signal"] == "SELL" and s["confidence"] > 0.3)
        
        # Decision logic
        confidence = abs(combined_score)
        
        if combined_score > 0.1 and buy_votes >= self.min_agreement and confidence >= self.confidence_threshold * 0.6:
            final_signal = "BUY"
        elif combined_score < -0.1 and sell_votes >= self.min_agreement and confidence >= self.confidence_threshold * 0.6:
            final_signal = "SELL"
        elif buy_votes >= 3 and confidence > 0.3:
            final_signal = "BUY"  # Unanimous strong buy
        elif sell_votes >= 3 and confidence > 0.3:
            final_signal = "SELL"  # Unanimous strong sell
        else:
            final_signal = "HOLD"
        
        result = {
            "signal": final_signal,
            "confidence": confidence,
            "score": combined_score,
            "direction": 1 if final_signal == "BUY" else (-1 if final_signal == "SELL" else 0),
            "buy_votes": buy_votes,
            "sell_votes": sell_votes,
            "sub_signals": {
                "technical": {"signal": tech_signal["signal"], "confidence": tech_signal["confidence"]},
                "ml": {"signal": ml_signal["signal"], "confidence": ml_signal["confidence"]},
                "sentiment": {"signal": sentiment_signal["signal"], "confidence": sentiment_signal["confidence"]},
            },
            "reason": f"Hybrid {final_signal} - Buy:{buy_votes}/3, Sell:{sell_votes}/3, Score:{combined_score:.3f}",
            "technical_details": tech_signal,
            "rsi": tech_signal.get("rsi", 50),
            "atr": tech_signal.get("atr", 0),
        }
        
        logger.info(f"Hybrid signal for {symbol}: {final_signal} (conf: {confidence:.3f}, "
                    f"buy_votes: {buy_votes}, sell_votes: {sell_votes})")
        
        return result
    
    def _analyze_sentiment(self, df) -> Dict:
        """
        Simple sentiment proxy based on price action patterns.
        In production, this would use news APIs, social media sentiment, etc.
        """
        if len(df) < 20:
            return {"signal": "HOLD", "confidence": 0.0}
        
        close = df["close"]
        volume = df["volume"]
        
        # Momentum score
        returns_5 = (close.iloc[-1] / close.iloc[-5] - 1) * 100 if len(close) >= 5 else 0
        returns_10 = (close.iloc[-1] / close.iloc[-10] - 1) * 100 if len(close) >= 10 else 0
        
        # Volume trend
        vol_recent = volume.iloc[-5:].mean()
        vol_older = volume.iloc[-20:-5].mean()
        vol_trend = (vol_recent / vol_older - 1) if vol_older > 0 else 0
        
        # Candle body analysis (bullish vs bearish candles)
        bodies = (close - df["open"]).iloc[-10:]
        bullish_ratio = (bodies > 0).sum() / len(bodies) if len(bodies) > 0 else 0.5
        
        # Combine into sentiment score
        score = 0
        score += np.clip(returns_5 * 0.5, -1, 1)
        score += np.clip(returns_10 * 0.3, -1, 1)
        score += np.clip(vol_trend * 2, -1, 1) * (1 if returns_5 > 0 else -1)
        score += (bullish_ratio - 0.5) * 2
        
        score = np.clip(score / 4, -1, 1)
        confidence = abs(score)
        
        if score > 0.2:
            signal = "BUY"
        elif score < -0.2:
            signal = "SELL"
        else:
            signal = "HOLD"
        
        return {
            "signal": signal,
            "confidence": confidence,
            "score": score,
            "reason": f"Sentiment: {'positive' if score > 0 else 'negative' if score < 0 else 'neutral'} ({score:.2f})"
        }
