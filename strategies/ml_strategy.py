"""
Machine Learning Strategy Module.
Uses Random Forest, Gradient Boosting, or simple LSTM-like models
to predict price movements.
"""

import numpy as np
import pandas as pd
import pickle
import os
from pathlib import Path
from typing import Dict, Optional, Tuple
from datetime import datetime
from utils.logger import get_logger

logger = get_logger("Strategy.ML")


class FeatureEngineer:
    """Creates ML features from raw price data."""
    
    @staticmethod
    def create_features(df: pd.DataFrame, lookback: int = 50, 
                        prediction_horizon: int = 5) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Create technical features for ML model.
        Returns (features_df, target_series)
        """
        features = pd.DataFrame(index=df.index)
        
        # Price-based features
        features["returns"] = df["close"].pct_change()
        features["log_returns"] = np.log(df["close"] / df["close"].shift(1))
        features["high_low_ratio"] = (df["high"] - df["low"]) / df["close"]
        features["close_open_ratio"] = (df["close"] - df["open"]) / df["open"]
        
        # Moving averages (ratios to close)
        for period in [5, 10, 20, 50]:
            sma = df["close"].rolling(period).mean()
            features[f"sma_{period}_ratio"] = sma / df["close"]
            ema = df["close"].ewm(span=period, adjust=False).mean()
            features[f"ema_{period}_ratio"] = ema / df["close"]
        
        # RSI
        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        loss = loss.replace(0, np.nan)
        rs = gain / loss
        features["rsi"] = 100 - (100 / (1 + rs))
        
        # MACD
        ema12 = df["close"].ewm(span=12, adjust=False).mean()
        ema26 = df["close"].ewm(span=26, adjust=False).mean()
        features["macd"] = ema12 - ema26
        features["macd_signal"] = features["macd"].ewm(span=9, adjust=False).mean()
        features["macd_hist"] = features["macd"] - features["macd_signal"]
        
        # Bollinger Band position
        bb_sma = df["close"].rolling(20).mean()
        bb_std = df["close"].rolling(20).std()
        bb_denom = (2 * bb_std).replace(0, np.nan)
        features["bb_position"] = (df["close"] - bb_sma) / bb_denom
        
        # Volume features
        vol_sma = df["volume"].rolling(20).mean().replace(0, np.nan)
        features["volume_sma_ratio"] = df["volume"] / vol_sma
        features["volume_change"] = df["volume"].pct_change()
        
        # Volatility features
        vol5_mean = df["close"].rolling(5).mean().replace(0, np.nan)
        vol20_mean = df["close"].rolling(20).mean().replace(0, np.nan)
        features["volatility_5"] = df["close"].rolling(5).std() / vol5_mean
        features["volatility_20"] = df["close"].rolling(20).std() / vol20_mean
        
        # ATR (normalized by close)
        high_low = df["high"] - df["low"]
        high_close = np.abs(df["high"] - df["close"].shift())
        low_close = np.abs(df["low"] - df["close"].shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        features["atr"] = tr.rolling(14).mean() / df["close"].replace(0, np.nan)
        
        # Momentum features
        for period in [3, 5, 10, 20]:
            features[f"momentum_{period}"] = df["close"] / df["close"].shift(period) - 1
        
        # Lagged returns (autocorrelation features)
        for lag in [1, 2, 3, 5]:
            features[f"return_lag_{lag}"] = features["returns"].shift(lag)
        
        # Stochastic
        low_14 = df["low"].rolling(14).min()
        high_14 = df["high"].rolling(14).max()
        stoch_range = (high_14 - low_14).replace(0, np.nan)
        features["stoch_k"] = 100 * (df["close"] - low_14) / stoch_range
        features["stoch_d"] = features["stoch_k"].rolling(3).mean()
        
        # Price pattern features
        features["consecutive_up"] = (df["close"].diff() > 0).rolling(5).sum()
        features["consecutive_down"] = (df["close"].diff() < 0).rolling(5).sum()
        
        # === Target: Future returns ===
        future_returns = df["close"].shift(-prediction_horizon) / df["close"] - 1
        target = (future_returns > 0).astype(int)  # 1 = price goes up, 0 = price goes down
        
        # Clean up
        features = features.dropna()
        target = target.loc[features.index]
        
        # Remove any remaining NaN/inf
        mask = features.replace([np.inf, -np.inf], np.nan).notna().all(axis=1)
        features = features[mask]
        target = target[mask]
        
        return features, target
    
    @staticmethod
    def create_live_features(df: pd.DataFrame) -> pd.DataFrame:
        """Create features for the latest data point only (for live prediction)."""
        features = {}
        close = df["close"]
        
        # Price features
        features["returns"] = close.pct_change().iloc[-1]
        features["log_returns"] = np.log(close.iloc[-1] / close.iloc[-2]) if len(close) > 1 else 0
        features["high_low_ratio"] = (df["high"].iloc[-1] - df["low"].iloc[-1]) / close.iloc[-1]
        features["close_open_ratio"] = (close.iloc[-1] - df["open"].iloc[-1]) / df["open"].iloc[-1]
        
        # Moving averages
        for period in [5, 10, 20, 50]:
            if len(close) >= period:
                sma = close.rolling(period).mean().iloc[-1]
                features[f"sma_{period}_ratio"] = sma / close.iloc[-1]
                ema = close.ewm(span=period, adjust=False).mean().iloc[-1]
                features[f"ema_{period}_ratio"] = ema / close.iloc[-1]
        
        # RSI
        delta = close.diff()
        gain = delta.where(delta > 0, 0.0).rolling(14).mean().iloc[-1]
        loss = (-delta.where(delta < 0, 0.0)).rolling(14).mean().iloc[-1]
        rs = gain / loss if loss != 0 else 100
        features["rsi"] = 100 - (100 / (1 + rs))
        
        # MACD
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd_val = (ema12 - ema26).iloc[-1]
        signal_val = (ema12 - ema26).ewm(span=9, adjust=False).mean().iloc[-1]
        features["macd"] = macd_val
        features["macd_signal"] = signal_val
        features["macd_hist"] = macd_val - signal_val
        
        # BB position
        bb_sma = close.rolling(20).mean().iloc[-1]
        bb_std = close.rolling(20).std().iloc[-1]
        bb_std = bb_std if (bb_std > 0 and not np.isnan(bb_std)) else 1e-10
        features["bb_position"] = (close.iloc[-1] - bb_sma) / (2 * bb_std)
        
        # Volume
        vol_sma = df["volume"].rolling(20).mean().iloc[-1]
        vol_sma = vol_sma if (vol_sma > 0 and not np.isnan(vol_sma)) else 1e-10
        features["volume_sma_ratio"] = df["volume"].iloc[-1] / vol_sma
        features["volume_change"] = df["volume"].pct_change().iloc[-1] if len(df) > 1 else 0
        
        # Volatility
        vol5_mean = close.rolling(5).mean().iloc[-1]
        vol20_mean = close.rolling(20).mean().iloc[-1]
        vol5_mean = vol5_mean if vol5_mean > 0 else 1e-10
        vol20_mean = vol20_mean if vol20_mean > 0 else 1e-10
        features["volatility_5"] = close.rolling(5).std().iloc[-1] / vol5_mean
        features["volatility_20"] = close.rolling(20).std().iloc[-1] / vol20_mean
        
        # ATR
        high_low = df["high"] - df["low"]
        high_close = np.abs(df["high"] - close.shift())
        low_close = np.abs(df["low"] - close.shift())
        tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        features["atr"] = tr.rolling(14).mean().iloc[-1] / close.iloc[-1]
        
        # Momentum
        for period in [3, 5, 10, 20]:
            if len(close) > period:
                features[f"momentum_{period}"] = close.iloc[-1] / close.iloc[-period] - 1
        
        # Lagged returns
        returns = close.pct_change()
        for lag in [1, 2, 3, 5]:
            features[f"return_lag_{lag}"] = returns.iloc[-lag] if len(returns) >= lag else 0
        
        # Stochastic
        low_14 = df["low"].rolling(14).min()
        high_14 = df["high"].rolling(14).max()
        range_val = high_14.iloc[-1] - low_14.iloc[-1]
        stoch_k_val = 100 * (close.iloc[-1] - low_14.iloc[-1]) / range_val if range_val != 0 else 50
        features["stoch_k"] = stoch_k_val
        # %D is 3-period SMA of %K
        stoch_k_series = 100 * (close - low_14) / (high_14 - low_14).replace(0, np.nan)
        stoch_k_series = stoch_k_series.fillna(50)
        features["stoch_d"] = float(stoch_k_series.rolling(3).mean().iloc[-1])
        
        # Pattern
        if len(close) >= 5:
            features["consecutive_up"] = sum(1 for i in range(-5, 0) if close.iloc[i] > close.iloc[i-1])
            features["consecutive_down"] = sum(1 for i in range(-5, 0) if close.iloc[i] < close.iloc[i-1])
        
        return pd.DataFrame([features]).replace([np.inf, -np.inf], np.nan).fillna(0)


class MLStrategy:
    """Machine Learning based trading strategy."""
    
    def __init__(self, config):
        self.config = config
        self.models = {}  # symbol -> model
        self.scalers = {}  # symbol -> scaler
        self.feature_names = {}  # symbol -> list of feature column names
        self.model_dir = Path(config.get("data.models_dir", "./models"))
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.last_retrain = {}
        self.model_type = config.get("strategy.ml.model_type", "random_forest")
        self.lookback = config.get("strategy.ml.lookback_window", 50)
        self.prediction_horizon = config.get("strategy.ml.prediction_horizon", 5)
        self.retrain_interval = config.get("strategy.ml.retrain_interval", 24) * 3600
        self.min_samples = config.get("strategy.ml.min_training_samples", 500)
        self.confidence_threshold = config.get("strategy.ml.confidence_threshold", 0.7)
        self.feature_engineer = FeatureEngineer()
    
    def train_model(self, df: pd.DataFrame, symbol: str) -> bool:
        """Train/retrain the ML model for a symbol."""
        try:
            if len(df) < self.min_samples:
                logger.warning(f"Not enough data for {symbol}: {len(df)} < {self.min_samples}")
                return False
            
            features, target = self.feature_engineer.create_features(
                df, self.lookback, self.prediction_horizon
            )
            
            if len(features) < 100:
                logger.warning(f"Not enough features for {symbol} after cleaning")
                return False
            
            # Split train/test
            split_idx = int(len(features) * 0.8)
            X_train = features.iloc[:split_idx]
            y_train = target.iloc[:split_idx]
            X_test = features.iloc[split_idx:]
            y_test = target.iloc[split_idx:]
            
            # Scale features
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Train model
            if self.model_type == "random_forest":
                from sklearn.ensemble import RandomForestClassifier
                model = RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_split=20,
                    min_samples_leaf=10,
                    random_state=42,
                    n_jobs=-1
                )
            elif self.model_type == "gradient_boosting":
                from sklearn.ensemble import GradientBoostingClassifier
                model = GradientBoostingClassifier(
                    n_estimators=200,
                    max_depth=5,
                    learning_rate=0.1,
                    min_samples_split=20,
                    random_state=42
                )
            else:
                from sklearn.ensemble import RandomForestClassifier
                model = RandomForestClassifier(n_estimators=100, random_state=42)
            
            model.fit(X_train_scaled, y_train)
            
            # Evaluate
            train_score = model.score(X_train_scaled, y_train)
            test_score = model.score(X_test_scaled, y_test)
            
            logger.info(f"Model trained for {symbol} - Train: {train_score:.3f}, Test: {test_score:.3f}")
            
            # Feature importance
            if hasattr(model, "feature_importances_"):
                importances = dict(zip(features.columns, model.feature_importances_))
                top_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:5]
                logger.info(f"Top features for {symbol}: {top_features}")
            
            # Save model and scaler
            self.models[symbol] = model
            self.scalers[symbol] = scaler
            self.last_retrain[symbol] = datetime.now()
            self.feature_names[symbol] = list(features.columns)
            
            # Persist to disk
            model_path = self.model_dir / f"{symbol.replace('/', '_')}_model.pkl"
            scaler_path = self.model_dir / f"{symbol.replace('/', '_')}_scaler.pkl"
            names_path = self.model_dir / f"{symbol.replace('/', '_')}_features.pkl"
            
            with open(model_path, "wb") as f:
                pickle.dump(model, f)
            with open(scaler_path, "wb") as f:
                pickle.dump(scaler, f)
            with open(names_path, "wb") as f:
                pickle.dump(list(features.columns), f)
            
            logger.info(f"Model saved to {model_path}")
            return True
            
        except Exception as e:
            logger.error(f"Error training model for {symbol}: {e}")
            return False
    
    def load_model(self, symbol: str) -> bool:
        """Load a previously saved model."""
        try:
            model_path = self.model_dir / f"{symbol.replace('/', '_')}_model.pkl"
            scaler_path = self.model_dir / f"{symbol.replace('/', '_')}_scaler.pkl"
            names_path = self.model_dir / f"{symbol.replace('/', '_')}_features.pkl"
            
            if model_path.exists() and scaler_path.exists():
                with open(model_path, "rb") as f:
                    self.models[symbol] = pickle.load(f)
                with open(scaler_path, "rb") as f:
                    self.scalers[symbol] = pickle.load(f)
                if names_path.exists():
                    with open(names_path, "rb") as f:
                        self.feature_names[symbol] = pickle.load(f)
                logger.info(f"Model loaded for {symbol}")
                return True
        except Exception as e:
            logger.error(f"Error loading model for {symbol}: {e}")
        return False
    
    def predict(self, df: pd.DataFrame, symbol: str) -> Dict:
        """Make a prediction using the trained model."""
        if symbol not in self.models:
            if not self.load_model(symbol):
                return {
                    "signal": "HOLD",
                    "confidence": 0.0,
                    "reason": f"No ML model available for {symbol}"
                }
        
        try:
            # Create features for current data
            features_df = self.feature_engineer.create_live_features(df)
            
            # Ensure feature columns match training order
            model = self.models[symbol]
            scaler = self.scalers[symbol]
            
            if symbol in self.feature_names:
                expected_cols = self.feature_names[symbol]
                # Reorder and add missing columns with 0
                for col in expected_cols:
                    if col not in features_df.columns:
                        features_df[col] = 0
                features_df = features_df[expected_cols]
            
            # Scale and predict
            features_scaled = scaler.transform(features_df)
            
            prediction = model.predict(features_scaled)[0]
            probabilities = model.predict_proba(features_scaled)[0]
            
            # Get confidence (probability of predicted class)
            confidence = float(probabilities[prediction])
            
            if prediction == 1 and confidence >= self.confidence_threshold:
                signal = "BUY"
            elif prediction == 0 and confidence >= self.confidence_threshold:
                signal = "SELL"
            else:
                signal = "HOLD"
            
            result = {
                "signal": signal,
                "confidence": confidence,
                "prediction": int(prediction),
                "probability_up": float(probabilities[1]),
                "probability_down": float(probabilities[0]),
                "reason": f"ML {signal} (P(up)={probabilities[1]:.2f})"
            }
            
            logger.debug(f"ML prediction for {symbol}: {signal} (conf: {confidence:.3f})")
            return result
            
        except Exception as e:
            logger.error(f"Error predicting for {symbol}: {e}")
            return {"signal": "HOLD", "confidence": 0.0, "reason": f"Prediction error: {e}"}
    
    def should_retrain(self, symbol: str) -> bool:
        """Check if model needs retraining."""
        if symbol not in self.last_retrain:
            return True
        elapsed = (datetime.now() - self.last_retrain[symbol]).total_seconds()
        return elapsed >= self.retrain_interval
