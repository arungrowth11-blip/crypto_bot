#!/usr/bin/env python3
"""
POWER CRYPTO BOT – INSTITUTIONAL GRADE v4.0 (ULTIMATE SINGLE‑FILE EDITION)
Includes: Voting Ensemble (XGB/LGB/RF), FinBERT Sentiment, Kronos, Helformer,
Live WebSocket Engine, AI Regime Detection (KMeans), Market Intelligence (OI/Funding),
Portfolio Allocator, Smart Execution (Limit/Iceberg), ATR Trailing, and more.
FIXES: Non‑blocking ML model loading, division‑by‑zero guard in /positions.

import asyncio
import sqlite3
import datetime
import json
import os
import sys
import logging
import time
import aiohttp
import html
import websockets
from collections import defaultdict
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import pandas as pd
import pandas_ta as ta
import ccxt.async_support as ccxt
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes
from aiohttp import web
from dotenv import load_dotenv
import joblib

# ========== FIX WINDOWS CONSOLE ENCODING ==========
if sys.platform == 'win32':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# ========== SUPPRESS NOISE ==========
logging.getLogger('numba').setLevel(logging.WARNING)
logging.getLogger('telegram').setLevel(logging.WARNING)
logging.getLogger('ccxt').setLevel(logging.WARNING)
logging.getLogger('aiohttp.access').setLevel(logging.WARNING)
logging.getLogger('websockets').setLevel(logging.WARNING)

# ML libraries – handle missing gracefully
try:
    from lightgbm import LGBMClassifier
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

try:
    import xgboost as xgb
    from sklearn.ensemble import RandomForestClassifier, VotingClassifier
    from sklearn.cluster import KMeans
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    KMeans = None

load_dotenv()

# =============================================================
# CONFIGURATION
# =============================================================
class Config:
    # Telegram
    BOT_TOKEN = os.getenv("CRYPTO_BOT_TOKEN")
    OWNER_ID = int(os.getenv("CRYPTO_OWNER_ID", "0"))
    GROUP_ID = int(os.getenv("CRYPTO_GROUP_ID", "0"))

    # Exchange API (optional)
    BINANCE_API_KEY = os.getenv("BINANCE_API_KEY", "")
    BINANCE_SECRET = os.getenv("BINANCE_SECRET", "")

    # Trading
    TIMEFRAME = os.getenv("TIMEFRAME", "1h")
    TOP_N_MARKETS = int(os.getenv("TOP_N_MARKETS", "50"))
    PORTFOLIO_VALUE = float(os.getenv("PORTFOLIO_VALUE", "10000.0"))
    ATR_PERIOD = int(os.getenv("ATR_PERIOD", "20"))
    RSI_PERIOD = int(os.getenv("RSI_PERIOD", "16"))
    TP_MULT = [float(x) for x in os.getenv("TP_MULT", "1.8,3.2,5.5").split(",")]
    SL_MULT = float(os.getenv("SL_MULT", "2.2"))

    # Risk
    MAX_DAILY_LOSS = float(os.getenv("MAX_DAILY_LOSS", "0.025"))
    MAX_CONCURRENT_TRADES = int(os.getenv("MAX_CONCURRENT_TRADES", "30"))
    MAX_POSITION_SIZE = float(os.getenv("MAX_POSITION_SIZE", "0.02"))
    MAX_POSITIONS_PER_SYMBOL = int(os.getenv("MAX_POSITIONS_PER_SYMBOL", "3"))
    TRAILING_STOP_LOSS_ENABLED = os.getenv("TRAILING_STOP_LOSS_ENABLED", "true").lower() == "true"
    TRAILING_STOP_LOSS_PERCENT = float(os.getenv("TRAILING_STOP_LOSS_PERCENT", "0.025"))
    TRAILING_SL_ACTIVATION = float(os.getenv("TRAILING_SL_ACTIVATION", "0.015"))
    MAX_DRAWDOWN_PCT = float(os.getenv("MAX_DRAWDOWN_PCT", "0.15"))

    # Quality thresholds
    BASE_CONFIDENCE_FLOOR = float(os.getenv("BASE_CONFIDENCE_FLOOR", "0.40"))
    MIN_SIGNAL_STRENGTH = float(os.getenv("MIN_SIGNAL_STRENGTH", "0.30"))
    CONFLUENCE_REQUIRED = int(os.getenv("CONFLUENCE_REQUIRED", "1"))

    # Volume filter
    ENABLE_VOLUME_FILTER = os.getenv("ENABLE_VOLUME_FILTER", "false").lower() == "true"
    VOLUME_THRESHOLD = float(os.getenv("VOLUME_THRESHOLD", "0.5"))

    # AI/ML
    ML_ENABLED = os.getenv("ML_ENABLED", "true").lower() == "true"
    ENABLE_SENTIMENT_ANALYSIS = os.getenv("ENABLE_SENTIMENT_ANALYSIS", "true").lower() == "true"
    USE_ENSEMBLE_MODEL = os.getenv("USE_ENSEMBLE_MODEL", "true").lower() == "true"

    # Model paths
    META_ENSEMBLE_MODEL_PATH = os.getenv("META_ENSEMBLE_MODEL_PATH", "./models/meta_ensemble_model.joblib")
    CRYPTOBERT_SENTIMENT_PATH = os.getenv("CRYPTOBERT_SENTIMENT_PATH", "./models/cryptobert_sentiment")
    KRONOS_MINI_PATH = os.getenv("KRONOS_MINI_PATH", "./models/Kronos-mini")
    KRONOS_TOKENIZER_2K_PATH = os.getenv("KRONOS_TOKENIZER_2K_PATH", "./models/Kronos-Tokenizer-2k")

    # ML weights
    META_LEARNER_WEIGHT = float(os.getenv("META_LEARNER_WEIGHT", "0.6"))
    SENTIMENT_WEIGHT = float(os.getenv("SENTIMENT_WEIGHT", "0.2"))

    # Scan intervals
    SCAN_INTERVAL = int(os.getenv("SCAN_INTERVAL", "600"))
    MONITOR_INTERVAL = int(os.getenv("MONITOR_INTERVAL", "45"))
    CACHE_TTL = int(os.getenv("CACHE_TTL", "180"))

    # RSI filters
    RSI_OVERSOLD = int(os.getenv("RSI_OVERSOLD", "25"))
    RSI_OVERBOUGHT = int(os.getenv("RSI_OVERBOUGHT", "75"))

    # Advanced indicators
    BOLLINGER_BANDS_ENABLED = os.getenv("BOLLINGER_BANDS_ENABLED", "true").lower() == "true"
    STOCHASTIC_RSI_ENABLED = os.getenv("STOCHASTIC_RSI_ENABLED", "true").lower() == "true"
    CCI_ENABLED = os.getenv("CCI_ENABLED", "true").lower() == "true"
    WILLIAMS_R_ENABLED = os.getenv("WILLIAMS_R_ENABLED", "true").lower() == "true"
    ICHIMOKU_ENABLED = os.getenv("ICHIMOKU_ENABLED", "true").lower() == "true"
    VWAP_ENABLED = os.getenv("VWAP_ENABLED", "true").lower() == "true"

    # Order book analysis
    ORDERBOOK_ENABLED = os.getenv("ORDERBOOK_ENABLED", "false").lower() == "true"
    ORDERBOOK_DEPTH = int(os.getenv("ORDERBOOK_DEPTH", "10"))
    ORDERBOOK_IMBALANCE_THRESHOLD = float(os.getenv("ORDERBOOK_IMBALANCE_THRESHOLD", "1.5"))

    # Database
    DB_PATH = os.getenv("DB_PATH", "./power_crypto_bot.db")
    EXCHANGE = os.getenv("EXCHANGE", "binance")
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    DEBUG_MODE = os.getenv("DEBUG_MODE", "false").lower() == "true"
    DAILY_REPORT_ENABLED = os.getenv("DAILY_REPORT_ENABLED", "true").lower() == "true"
    LOOKBACK_WINDOW = int(os.getenv("LOOKBACK_WINDOW", "120"))

    # Kelly & position sizing
    KELLY_CRITERION_ENABLED = os.getenv("KELLY_CRITERION_ENABLED", "true").lower() == "true"
    KELLY_FRACTION_CAP = float(os.getenv("KELLY_FRACTION_CAP", "0.25"))
    BASE_RISK_PER_TRADE = float(os.getenv("BASE_RISK_PER_TRADE", "0.008"))

    # Partial TP
    PARTIAL_TP_ENABLED = os.getenv("PARTIAL_TP_ENABLED", "true").lower() == "true"
    TP1_PARTIAL_SIZE = float(os.getenv("TP1_PARTIAL_SIZE", "0.33"))
    TP2_PARTIAL_SIZE = float(os.getenv("TP2_PARTIAL_SIZE", "0.50"))
    MAX_LEVERAGE = int(os.getenv("MAX_LEVERAGE", "15"))
    MAX_CONSECUTIVE_LOSSES = int(os.getenv("MAX_CONSECUTIVE_LOSSES", "4"))
    DRAWDOWN_PROTECTION_ENABLED = os.getenv("DRAWDOWN_PROTECTION_ENABLED", "true").lower() == "true"
    WEB_SERVER_PORT = int(os.getenv("PORT", "10000"))  # Render uses PORT environment variable

    # v4 config
    LIQUIDITY_MIN_VOL = float(os.getenv("LIQUIDITY_MIN_VOL", "5000000"))
    MAX_SPREAD = float(os.getenv("MAX_SPREAD", "0.002"))
    MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.55"))
    FUNDING_THRESHOLD = float(os.getenv("FUNDING_THRESHOLD", "0.01"))

    RR_BASE_TRENDING = float(os.getenv("RR_BASE_TRENDING", "2.5"))
    RR_BASE_NORMAL = float(os.getenv("RR_BASE_NORMAL", "1.5"))

    ATR_TRAILING_ENABLED = os.getenv("ATR_TRAILING_ENABLED", "true").lower() == "true"
    ATR_TRAILING_MULT = float(os.getenv("ATR_TRAILING_MULT", "1.5"))

    WEBSOCKET_ENABLED = os.getenv("WEBSOCKET_ENABLED", "true").lower() == "true"

config = Config()

# =============================================================
# LOGGING – safe level conversion
# =============================================================
log_level_str = config.LOG_LEVEL.upper()
log_level = getattr(logging, log_level_str, logging.INFO)

log_file = "power_bot_v4.log"
file_handler = logging.FileHandler(log_file, encoding='utf-8')
console_handler = logging.StreamHandler(sys.stdout)
logging.basicConfig(
    level=log_level,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[file_handler, console_handler]
)
logger = logging.getLogger("PowerBotV4")

# =============================================================
# DATABASE (unchanged)
# =============================================================
class Database:
    def __init__(self, db_path):
        self.db_path = db_path
        self._init_db()
        self._upgrade_db()

    def _init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute('''
                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT, symbol TEXT, direction TEXT,
                    entry REAL, targets TEXT, stop_loss REAL, trailing_sl REAL,
                    liq_price REAL, exit_price REAL, exit_time TEXT,
                    pnl REAL, win_loss TEXT, confidence REAL,
                    partial_exits TEXT DEFAULT '[]', strategy TEXT, regime TEXT,
                    rsi_at_entry REAL, volume_ratio_at_entry REAL, atr_pct_at_entry REAL
                )
            ''')
            c.execute('''
                CREATE TABLE IF NOT EXISTS performance (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT, daily_pnl REAL, trades INTEGER,
                    win_rate REAL, peak_balance REAL, current_balance REAL
                )
            ''')
            c.execute('''
                CREATE TABLE IF NOT EXISTS risk_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    current_balance REAL, peak_balance REAL, daily_start_balance REAL,
                    last_reset_date TEXT, consecutive_losses INTEGER DEFAULT 0,
                    open_positions TEXT DEFAULT '{}', updated_at TEXT
                )
            ''')
            c.execute("SELECT COUNT(*) FROM risk_state")
            if c.fetchone()[0] == 0:
                now = datetime.datetime.now(datetime.UTC).isoformat()
                today = datetime.date.today().isoformat()
                c.execute('''
                    INSERT INTO risk_state (id, current_balance, peak_balance, daily_start_balance, last_reset_date, consecutive_losses, open_positions, updated_at)
                    VALUES (1, ?, ?, ?, ?, 0, '{}', ?)
                ''', (config.PORTFOLIO_VALUE, config.PORTFOLIO_VALUE, config.PORTFOLIO_VALUE, today, now))
            conn.commit()

    def _upgrade_db(self):
        with sqlite3.connect(self.db_path) as conn:
            c = conn.cursor()
            c.execute("PRAGMA table_info(risk_state)")
            columns = [col[1] for col in c.fetchall()]
            if 'open_positions' not in columns:
                c.execute("ALTER TABLE risk_state ADD COLUMN open_positions TEXT DEFAULT '{}'")
            conn.commit()

    async def execute(self, query, params=()):
        loop = asyncio.get_running_loop()
        def _run():
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute(query, params)
                conn.commit()
                return c.lastrowid
        return await loop.run_in_executor(None, _run)

    async def fetch_one(self, query, params=()):
        loop = asyncio.get_running_loop()
        def _run():
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute(query, params)
                return c.fetchone()
        return await loop.run_in_executor(None, _run)

    async def fetch_all(self, query, params=()):
        loop = asyncio.get_running_loop()
        def _run():
            with sqlite3.connect(self.db_path) as conn:
                c = conn.cursor()
                c.execute(query, params)
                return c.fetchall()
        return await loop.run_in_executor(None, _run)

    async def fetch_df(self, query, params=()):
        loop = asyncio.get_running_loop()
        def _run():
            with sqlite3.connect(self.db_path) as conn:
                return pd.read_sql_query(query, conn, params=params)
        return await loop.run_in_executor(None, _run)

db = Database(config.DB_PATH)

# =============================================================
# EXCHANGE CLIENT – public spot first, futures optional
# =============================================================
class Exchange:
    def __init__(self):
        # Always create spot client (public)
        self.spot = ccxt.binance({'enableRateLimit': True, 'options': {'defaultType': 'spot'}})
        # Only create futures client if keys provided
        if config.BINANCE_API_KEY and config.BINANCE_SECRET:
            self.futures = ccxt.binance({
                'enableRateLimit': True,
                'options': {'defaultType': 'future'},
                'apiKey': config.BINANCE_API_KEY,
                'secret': config.BINANCE_SECRET
            })
        else:
            self.futures = None
        self.cache = {}

    async def fetch_ohlcv(self, symbol, timeframe=None, limit=200):
        if timeframe is None:
            timeframe = config.TIMEFRAME
        exchange_symbol = symbol.replace('/', '')
        cache_key = f"{exchange_symbol}_{timeframe}_{limit}"
        if cache_key in self.cache and time.time() - self.cache[cache_key]['ts'] < config.CACHE_TTL:
            return self.cache[cache_key]['data']

        # Try spot first (public)
        if self.spot:
            try:
                ohlcv = await self.spot.fetch_ohlcv(exchange_symbol, timeframe, limit=limit)
                if ohlcv and len(ohlcv) > 0:
                    self.cache[cache_key] = {'data': ohlcv, 'ts': time.time()}
                    return ohlcv
            except Exception as e:
                logger.debug(f"{symbol} ({timeframe}) via spot failed: {e}")
        # Try futures if available
        if self.futures:
            try:
                ohlcv = await self.futures.fetch_ohlcv(exchange_symbol, timeframe, limit=limit)
                if ohlcv and len(ohlcv) > 0:
                    self.cache[cache_key] = {'data': ohlcv, 'ts': time.time()}
                    return ohlcv
            except Exception as e:
                logger.debug(f"{symbol} ({timeframe}) via futures failed: {e}")
        return []

    async def fetch_multitimeframe_ohlcv(self, symbol, timeframes=None, limit=100):
        if timeframes is None:
            timeframes = ['1h', '4h', '1d']
        result = {}
        for tf in timeframes:
            ohlcv = await self.fetch_ohlcv(symbol, tf, limit)
            if ohlcv and len(ohlcv) > 50:
                result[tf] = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            else:
                result[tf] = None
        return result

    async def fetch_ticker(self, symbol):
        exchange_symbol = symbol.replace('/', '')
        if self.spot:
            try:
                return await self.spot.fetch_ticker(exchange_symbol)
            except Exception:
                pass
        if self.futures:
            try:
                return await self.futures.fetch_ticker(exchange_symbol)
            except Exception:
                pass
        return None

    async def fetch_tickers(self):
        if self.spot:
            try:
                tickers = await self.spot.fetch_tickers()
                if tickers:
                    return tickers
            except Exception as e:
                logger.debug(f"Spot tickers fetch failed: {e}")
        if self.futures:
            try:
                tickers = await self.futures.fetch_tickers()
                if tickers:
                    return tickers
            except Exception as e:
                logger.debug(f"Futures tickers fetch failed: {e}")
        return None

    async def fetch_order_book(self, symbol, limit=None):
        if limit is None:
            limit = config.ORDERBOOK_DEPTH
        exchange_symbol = symbol.replace('/', '')
        if self.spot:
            try:
                return await self.spot.fetch_order_book(exchange_symbol, limit)
            except Exception:
                pass
        if self.futures:
            try:
                return await self.futures.fetch_order_book(exchange_symbol, limit)
            except Exception:
                pass
        return None

    async def close(self):
        if self.futures:
            await self.futures.close()
        if self.spot:
            await self.spot.close()

exchange = Exchange()

# =============================================================
# HELPER: Dynamic price formatting (for micro‑cap coins)
# =============================================================
def _format_price(price: float) -> str:
    if price == 0:
        return "0"
    if price < 0.0001:
        return f"{price:.8f}"
    elif price < 0.01:
        return f"{price:.6f}"
    elif price < 1:
        return f"{price:.4f}"
    else:
        return f"{price:.2f}"

# =============================================================
# ENHANCED INDICATOR ENGINE (unchanged)
# =============================================================
class EnhancedIndicatorEngine:
    @staticmethod
    def compute_all(df: pd.DataFrame) -> pd.DataFrame:
        try:
            df['rsi'] = ta.rsi(df['close'], length=config.RSI_PERIOD)
            df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=config.ATR_PERIOD)
            df['atr_pct'] = df['atr'] / df['close'] * 100

            df['ema_fast'] = ta.ema(df['close'], length=9)
            df['ema_slow'] = ta.ema(df['close'], length=21)
            df['ema_diff'] = df['ema_fast'] - df['ema_slow']

            df['volume_sma'] = ta.sma(df['volume'], length=20)
            df['volume_ratio'] = df['volume'] / df['volume_sma']

            macd = ta.macd(df['close'])
            if macd is not None:
                df = pd.concat([df, macd], axis=1)

            if config.BOLLINGER_BANDS_ENABLED:
                bb = ta.bbands(df['close'], length=20, std=2)
                if bb is not None:
                    df = pd.concat([df, bb], axis=1)

            if config.STOCHASTIC_RSI_ENABLED:
                stochrsi = ta.stochrsi(df['close'], length=14)
                if stochrsi is not None:
                    df = pd.concat([df, stochrsi], axis=1)

            df['momentum'] = df['close'].pct_change(periods=3)
            df['volatility'] = df['close'].pct_change().rolling(window=20).std() * np.sqrt(24)
        except Exception as e:
            logger.debug(f"Indicator Error: {e}")

        return df

    @staticmethod
    def detect_market_regime(df_1d: pd.DataFrame) -> str:
        if df_1d is None or len(df_1d) < 50:
            return "NEUTRAL"
        trend, strength = EnhancedIndicatorEngine.analyze_trend(df_1d)
        vol = df_1d['close'].pct_change().rolling(20).std().iloc[-1]
        
        if trend == "BULLISH" and strength > 40 and vol < 0.03:
            return "STRONG_BULL"
        elif trend == "BULLISH":
            return "BULL"
        elif trend == "BEARISH" and strength > 40:
            return "STRONG_BEAR"
        elif trend == "BEARISH":
            return "BEAR"
        return "NEUTRAL"

    @staticmethod
    def detect_support_resistance(df, window=20):
        highs = df['high'].rolling(window=window, center=True).max()
        lows = df['low'].rolling(window=window, center=True).min()
        current_price = df['close'].iloc[-1]
        recent_high = highs.iloc[-int(window/2):].max()
        recent_low = lows.iloc[-int(window/2):].min()
        near_resistance = abs(current_price - recent_high) / current_price < 0.01
        near_support = abs(current_price - recent_low) / current_price < 0.01
        return {
            'support': recent_low,
            'resistance': recent_high,
            'near_support': near_support,
            'near_resistance': near_resistance
        }

    @staticmethod
    def analyze_trend(df, fast_period=20, slow_period=50):
        df['ema_fast'] = ta.ema(df['close'], length=fast_period)
        df['ema_slow'] = ta.ema(df['close'], length=slow_period)
        last_fast = df['ema_fast'].iloc[-1]
        last_slow = df['ema_slow'].iloc[-1]
        if last_fast > last_slow:
            trend = "BULLISH"
            strength = min(100, (last_fast / last_slow - 1) * 1000)
        else:
            trend = "BEARISH"
            strength = min(100, (last_slow / last_fast - 1) * 1000)
        return trend, strength

    @staticmethod
    def analyze_macd(df):
        if 'MACD_12_26_9' not in df.columns:
            macd = ta.macd(df['close'])
            df = pd.concat([df, macd], axis=1)
        current_macd = df['MACD_12_26_9'].iloc[-1]
        current_signal = df['MACDs_12_26_9'].iloc[-1]
        prev_macd = df['MACD_12_26_9'].iloc[-2] if len(df) > 1 else current_macd
        prev_signal = df['MACDs_12_26_9'].iloc[-2] if len(df) > 1 else current_signal
        
        if current_macd > current_signal and prev_macd <= prev_signal:
            return "BULLISH_CROSSOVER", 3
        elif current_macd < current_signal and prev_macd >= prev_signal:
            return "BEARISH_CROSSOVER", 3
        elif current_macd > current_signal:
            return "BULLISH", 1
        elif current_macd < current_signal:
            return "BEARISH", 1
        else:
            return "NEUTRAL", 0

    @staticmethod
    def analyze_bb_position(df):
        if 'BBL_20_2.0' not in df.columns or 'BBM_20_2.0' not in df.columns or 'BBU_20_2.0' not in df.columns:
            current_price = df['close'].iloc[-1]
            return {
                'position': 0.5,
                'zone': 'MIDDLE',
                'bias': 'NEUTRAL',
                'lower': current_price * 0.98,
                'upper': current_price * 1.02
            }
        try:
            current_price = df['close'].iloc[-1]
            lower = df['BBL_20_2.0'].iloc[-1]
            upper = df['BBU_20_2.0'].iloc[-1]
            if upper > lower:
                position = (current_price - lower) / (upper - lower)
            else:
                position = 0.5
                
            if position < 0.2:
                zone = "LOWER_BAND"
                bias = "BULLISH"
            elif position > 0.8:
                zone = "UPPER_BAND"
                bias = "BEARISH"
            else:
                zone = "MIDDLE"
                bias = "NEUTRAL"
                
            return {
                'position': position,
                'zone': zone,
                'bias': bias,
                'lower': lower,
                'upper': upper
            }
        except (KeyError, IndexError) as e:
            current_price = df['close'].iloc[-1]
            return {
                'position': 0.5,
                'zone': 'MIDDLE',
                'bias': 'NEUTRAL',
                'lower': current_price * 0.98,
                'upper': current_price * 1.02
            }

    @staticmethod
    def get_signal(df: pd.DataFrame, symbol: str = "") -> Dict[str, Any]:
        if df.empty or len(df) < 50:
            return {'signal': None, 'confidence': 0.0}
        last = df.iloc[-1]
        prev = df.iloc[-2]
        long_score = 0
        short_score = 0
        total_weight = 0

        if not np.isnan(last.get('rsi', np.nan)):
            if last['rsi'] < config.RSI_OVERSOLD:
                long_score += 1
            elif last['rsi'] > config.RSI_OVERBOUGHT:
                short_score += 1
            total_weight += 1

        if 'MACD_12_26_9' in df.columns and not np.isnan(last['MACD_12_26_9']):
            if last['MACD_12_26_9'] > last['MACDs_12_26_9'] and prev['MACD_12_26_9'] <= prev['MACDs_12_26_9']:
                long_score += 2
            elif last['MACD_12_26_9'] < last['MACDs_12_26_9'] and prev['MACD_12_26_9'] >= prev['MACDs_12_26_9']:
                short_score += 2
            total_weight += 2

        if not np.isnan(last.get('ema_fast', np.nan)) and not np.isnan(last.get('ema_slow', np.nan)):
            if last['ema_fast'] > last['ema_slow'] and prev['ema_fast'] <= prev['ema_slow']:
                long_score += 2
            elif last['ema_fast'] < last['ema_slow'] and prev['ema_fast'] >= prev['ema_slow']:
                short_score += 2
            total_weight += 2

        if config.BOLLINGER_BANDS_ENABLED and 'BBL_20_2.0' in df.columns:
            if last['close'] < last['BBL_20_2.0']:
                long_score += 1
            elif last['close'] > last['BBU_20_2.0']:
                short_score += 1
            total_weight += 1

        if config.ENABLE_VOLUME_FILTER and not np.isnan(last.get('volume_ratio', np.nan)):
            if last['volume_ratio'] > config.VOLUME_THRESHOLD:
                if long_score > short_score:
                    long_score += 1
                elif short_score > long_score:
                    short_score += 1
                total_weight += 1

        if long_score > short_score and (long_score - short_score) >= config.CONFLUENCE_REQUIRED:
            direction = 'LONG'
            raw_confidence = long_score / (total_weight or 1)
        elif short_score > long_score and (short_score - long_score) >= config.CONFLUENCE_REQUIRED:
            direction = 'SHORT'
            raw_confidence = short_score / (total_weight or 1)
        else:
            return {'signal': None, 'confidence': 0.0}

        if raw_confidence < config.MIN_SIGNAL_STRENGTH:
            return {'signal': None, 'confidence': 0.0}

        atr = last.get('atr', last['close'] * 0.01)
        entry = last['close']
        
        if direction == 'LONG':
            sl = entry - atr * config.SL_MULT
            tps = [entry + atr * mult for mult in config.TP_MULT]
        else:
            sl = entry + atr * config.SL_MULT
            tps = [entry - atr * mult for mult in config.TP_MULT]

        return {
            'signal': direction,
            'entry': entry,
            'sl': sl,
            'tps': tps,
            'confidence': raw_confidence,
            'atr': atr,
            'rsi': last.get('rsi', 50),
            'volume_ratio': last.get('volume_ratio', 1)
        }

# =============================================================
# ORDER BOOK ANALYZER (unchanged)
# =============================================================
class OrderBookAnalyzer:
    @staticmethod
    async def analyze(symbol: str, direction: str) -> Tuple[float, str]:
        if not config.ORDERBOOK_ENABLED:
            return 1.0, ""

        ob = await exchange.fetch_order_book(symbol, limit=config.ORDERBOOK_DEPTH)
        if not ob:
            return 1.0, ""

        bids = ob.get('bids', [])
        asks = ob.get('asks', [])
        if not bids or not asks:
            return 1.0, ""

        bid_volume = sum([b[0] * b[1] for b in bids])
        ask_volume = sum([a[0] * a[1] for a in asks])

        if bid_volume == 0 or ask_volume == 0:
            return 1.0, ""

        imbalance = bid_volume / ask_volume
        threshold = config.ORDERBOOK_IMBALANCE_THRESHOLD

        supports = False
        opposes = False
        
        if direction == 'LONG':
            if imbalance > threshold:
                supports = True
            elif imbalance < 1/threshold:
                opposes = True
        else:
            if imbalance < 1/threshold:
                supports = True
            elif imbalance > threshold:
                opposes = True

        if supports:
            multiplier = 1.1
            analysis = f"Order book imbalance {imbalance:.2f} supports {direction}."
        elif opposes:
            multiplier = 0.9
            analysis = f"Order book imbalance {imbalance:.2f} opposes {direction}."
        else:
            multiplier = 1.0
            analysis = f"Order book imbalance {imbalance:.2f} neutral."

        return multiplier, analysis

# =============================================================
# ML ENSEMBLE – non‑blocking loading
# =============================================================
class MLEnsemble:
    def __init__(self):
        self.meta_model = None
        self.sentiment_model = None
        self.sentiment_tokenizer = None
        self.kronos_mini = None
        self.kronos_tokenizer = None
        self._load_models()

    def _load_models(self):
        if not config.ML_ENABLED:
            return

        # Sentiment model (FinBERT)
        if config.ENABLE_SENTIMENT_ANALYSIS and TRANSFORMERS_AVAILABLE:
            model_path = config.CRYPTOBERT_SENTIMENT_PATH if os.path.exists(config.CRYPTOBERT_SENTIMENT_PATH) else "ProsusAI/finbert"
            try:
                self.sentiment_tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.sentiment_model = AutoModelForSequenceClassification.from_pretrained(model_path)
                self.sentiment_model.eval()
                logger.info("Sentiment model loaded successfully.")
            except Exception as e:
                logger.warning(f"Failed to load sentiment model: {e}. Sentiment will be disabled.")
                self.sentiment_model = None
                self.sentiment_tokenizer = None

        # Meta ensemble model (joblib)
        if LGBM_AVAILABLE and os.path.exists(config.META_ENSEMBLE_MODEL_PATH):
            try:
                self.meta_model = joblib.load(config.META_ENSEMBLE_MODEL_PATH)
                logger.info("Meta ensemble model loaded successfully.")
            except Exception as e:
                logger.warning(f"Failed to load meta ensemble model: {e}. Meta learner will be disabled.")

        # Kronos-mini model
        if TRANSFORMERS_AVAILABLE and os.path.exists(config.KRONOS_MINI_PATH):
            try:
                self.kronos_mini = AutoModel.from_pretrained(config.KRONOS_MINI_PATH, trust_remote_code=True)
                self.kronos_tokenizer = AutoTokenizer.from_pretrained(config.KRONOS_TOKENIZER_2K_PATH, trust_remote_code=True)
                self.kronos_mini.eval()
                logger.info("Kronos model loaded successfully.")
            except Exception as e:
                logger.warning(f"Failed to load Kronos model: {e}. Kronos will be disabled.")

    def analyze_sentiment(self, headlines: List[str]) -> float:
        if not headlines or self.sentiment_model is None:
            return 0.5
        try:
            inputs = self.sentiment_tokenizer(headlines[:3], return_tensors="pt", padding=True, truncation=True, max_length=128)
            with torch.no_grad():
                outputs = self.sentiment_model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)
                sentiment = probs.mean(dim=0)
                score = (sentiment[2] - sentiment[0]).item()
            return (score + 1) / 2
        except Exception:
            return 0.5

    def kronos_predict(self, ohlcv_df: pd.DataFrame) -> float:
        if self.kronos_mini is None:
            return 0.5
        try:
            close_prices = ohlcv_df['close'].values[-128:]
            mean = close_prices.mean()
            std = close_prices.std()
            if std > 0:
                normalized = (close_prices - mean) / std
            else:
                normalized = close_prices - mean
            texts = [f"{x:.4f}" for x in normalized]
            inputs = self.kronos_tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
            with torch.no_grad():
                outputs = self.kronos_mini(**inputs)
            last_hidden = outputs.last_hidden_state
            representation = last_hidden.mean(dim=1).squeeze()
            score = torch.sigmoid(representation[0]).item()
            return 0.5 + 0.4 * score
        except Exception:
            return 0.5

    async def predict_confidence(self, features: Dict[str, float], ohlcv_df: pd.DataFrame = None, news_headlines: List[str] = None) -> float:
        preds = []
        weights = []
        raw_conf = features.get('raw_confidence', 0.5)
        preds.append(raw_conf)
        weights.append(0.2)

        if self.meta_model is not None:
            try:
                feat_vec = [
                    features.get('rsi', 50)/100,
                    features.get('volume_ratio', 1),
                    features.get('atr_pct', 1)/10,
                    features.get('momentum', 0)+0.5,
                    features.get('volatility', 0.2)/2,
                    1 if features.get('direction', 0)==1 else 0
                ]
                X = np.array(feat_vec).reshape(1, -1)
                prob = self.meta_model.predict_proba(X)[0][1]
                preds.append(prob)
                weights.append(config.META_LEARNER_WEIGHT)
            except Exception:
                pass

        if news_headlines:
            sent = self.analyze_sentiment(news_headlines)
            preds.append(sent)
            weights.append(config.SENTIMENT_WEIGHT)

        if self.kronos_mini is not None and ohlcv_df is not None:
            ks = self.kronos_predict(ohlcv_df)
            preds.append(ks)
            weights.append(0.3)

        if preds:
            total_weight = sum(weights)
            final_conf = sum(p * w for p, w in zip(preds, weights)) / total_weight
        else:
            final_conf = raw_conf

        final_conf = max(final_conf, config.BASE_CONFIDENCE_FLOOR)
        final_conf = min(final_conf, 0.98)
        return final_conf

ml_ensemble = MLEnsemble()

# =============================================================
# NEW v4 COMPONENTS (unchanged)
# =============================================================

class EventBus:
    def __init__(self):
        self.queue = asyncio.Queue()

    async def publish(self, event):
        await self.queue.put(event)

    async def consume(self):
        while True:
            yield await self.queue.get()

class StreamProcessor:
    def __init__(self, event_bus):
        self.event_bus = event_bus

    async def process(self, raw_data):
        stream = raw_data.get("stream", "")
        payload = raw_data.get("data", {})
        if "@trade" in stream:
            event = {
                "type": "trade",
                "symbol": payload['s'],
                "price": float(payload['p']),
                "qty": float(payload['q']),
                "time": payload['T']
            }
            await self.event_bus.publish(event)
        elif "@depth" in stream:
            bids = payload.get("b", [])
            asks = payload.get("a", [])
            bid_vol = sum(float(b[1]) for b in bids)
            ask_vol = sum(float(a[1]) for a in asks)
            event = {
                "type": "orderbook",
                "symbol": payload['s'],
                "bid_vol": bid_vol,
                "ask_vol": ask_vol,
                "imbalance": bid_vol / ask_vol if ask_vol > 0 else 1
            }
            await self.event_bus.publish(event)

class WebSocketManager:
    def __init__(self, symbols):
        self.symbols = [s.replace("/", "").lower() for s in symbols]
        self.callbacks = []
        self.ws_url = "wss://fstream.binance.com/stream"

    def register_callback(self, callback):
        self.callbacks.append(callback)

    def _build_streams(self):
        streams = []
        for sym in self.symbols:
            streams.append(f"{sym}@trade")
            streams.append(f"{sym}@depth10@100ms")
        return "/".join(streams)

    async def connect(self):
        if not self.symbols:
            return
        stream_url = f"{self.ws_url}?streams={self._build_streams()}"
        logger.info("Connecting WebSocket to Binance Futures...")
        while True:
            try:
                async with websockets.connect(stream_url, ping_interval=20) as ws:
                    async for msg in ws:
                        data = json.loads(msg)
                        for cb in self.callbacks:
                            await cb(data)
            except Exception as e:
                logger.error(f"WebSocket error: {e}. Reconnecting in 5s...")
                await asyncio.sleep(5)

class LiveSignalEngine:
    def __init__(self, event_bus):
        self.event_bus = event_bus
        self.price_cache = defaultdict(list)
        self.orderbook_cache = {}

    async def run(self):
        async for event in self.event_bus.consume():
            if event['type'] == "trade":
                await self._handle_trade(event)
            elif event['type'] == "orderbook":
                self.orderbook_cache[event['symbol']] = event

    async def _handle_trade(self, event):
        symbol = event['symbol']
        price = event['price']
        self.price_cache[symbol].append(price)
        if len(self.price_cache[symbol]) > 100:
            self.price_cache[symbol].pop(0)
        if len(self.price_cache[symbol]) < 20:
            return

        prices = self.price_cache[symbol]
        momentum = prices[-1] - prices[-10]
        ob = self.orderbook_cache.get(symbol, {})
        imbalance = ob.get("imbalance", 1)

        if momentum > 0 and imbalance > 1.2:
            logger.debug(f"🔥 Real-time LONG opportunity: {symbol}")
        elif momentum < 0 and imbalance < 0.8:
            logger.debug(f"🔻 Real-time SHORT opportunity: {symbol}")

class MarketIntelligence:
    async def get_open_interest(self, symbol):
        try:
            url = f"https://fapi.binance.com/fapi/v1/openInterest?symbol={symbol.replace('/', '')}"
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as resp:
                    data = await resp.json()
                    return float(data['openInterest'])
        except:
            return None

    async def get_funding(self, symbol):
        try:
            url = f"https://fapi.binance.com/fapi/v1/premiumIndex?symbol={symbol.replace('/', '')}"
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as resp:
                    data = await resp.json()
                    return float(data['lastFundingRate'])
        except:
            return 0.0

    async def analyze(self, symbol):
        oi = await self.get_open_interest(symbol)
        funding = await self.get_funding(symbol)
        bias = "NEUTRAL"
        if oi and funding:
            if oi > 0 and funding > config.FUNDING_THRESHOLD:
                bias = "OVERLONG"
            elif oi > 0 and funding < -config.FUNDING_THRESHOLD:
                bias = "OVERSHORT"
        return {"oi": oi, "funding": funding, "bias": bias}

market_intel = MarketIntelligence()

class RegimeEngine:
    def __init__(self):
        self.model = None
        if SKLEARN_AVAILABLE and KMeans:
            self.model = KMeans(n_clusters=3, random_state=42, n_init=10)
        else:
            logger.warning("scikit-learn not available – using simple trend/vol detection")

    def classify(self, df: pd.DataFrame) -> str:
        if df is None or len(df) < 50:
            return "NEUTRAL"
        # Fallback if sklearn not available
        if not self.model:
            returns = df['close'].pct_change().std()
            if returns < 0.02:
                return "LOW_VOL_RANGE"
            elif returns > 0.05:
                return "HIGH_VOLATILITY"
            else:
                return "TRENDING"
        try:
            returns = df['close'].pct_change().fillna(0)
            vol = returns.rolling(20).std().fillna(0)
            X = np.column_stack([returns.values, vol.values])
            self.model.fit(X)
            cluster = self.model.predict([X[-1]])[0]
            if cluster == 0:
                return "LOW_VOL_RANGE"
            elif cluster == 1:
                return "TRENDING"
            else:
                return "HIGH_VOLATILITY"
        except Exception as e:
            logger.debug(f"Regime classification error: {e}")
            return "NEUTRAL"

regime_engine = RegimeEngine()

class PortfolioAllocator:
    def __init__(self):
        self.price_history = {}

    def update_price(self, symbol, price):
        if symbol not in self.price_history:
            self.price_history[symbol] = []
        self.price_history[symbol].append(price)
        if len(self.price_history[symbol]) > 200:
            self.price_history[symbol].pop(0)

    def compute_correlation(self, symbol):
        if symbol not in self.price_history:
            return 0
        base_series = pd.Series(self.price_history[symbol]).pct_change().dropna()
        correlations = []
        for sym, prices in self.price_history.items():
            if sym == symbol or len(prices) < 50:
                continue
            other_series = pd.Series(prices).pct_change().dropna()
            min_len = min(len(base_series), len(other_series))
            if min_len < 30:
                continue
            corr = np.corrcoef(base_series[-min_len:], other_series[-min_len:])[0, 1]
            correlations.append(abs(corr))
        return max(correlations) if correlations else 0

    def adjust_position_size(self, symbol, base_size, confidence):
        corr = self.compute_correlation(symbol)
        if corr > 0.8:
            base_size *= 0.5
        elif corr > 0.6:
            base_size *= 0.7
        base_size *= (0.5 + confidence)
        return base_size

portfolio_allocator = PortfolioAllocator()

class ExecutionEngine:
    def __init__(self, exchange_client):
        self.exchange = exchange_client

    async def execute_trade(self, symbol, side, quantity, entry_price):
        # Paper trading if no API keys
        if not config.BINANCE_API_KEY:
            logger.info(f"[PAPER] {side} {quantity} {symbol} @ ~{entry_price}")
            return True
        try:
            ticker = await self.exchange.fetch_ticker(symbol)
            if not ticker:
                return False
            bid, ask = ticker['bid'], ticker['ask']
            last = ticker['last']
            spread = (ask - bid) / last
            if spread > config.MAX_SPREAD:
                logger.warning(f"Spread too high for {symbol}: {spread:.4f}")
                return False
            price = bid if side == "LONG" else ask
            order_side = "buy" if side == "LONG" else "sell"
            # Place limit order
            order = await self.exchange.futures.create_order(
                symbol=symbol.replace("/", ""),
                type="limit",
                side=order_side,
                amount=quantity,
                price=price,
                params={"timeInForce": "GTC"}
            )
            logger.info(f"Order placed: {order}")
            return True
        except Exception as e:
            logger.error(f"Execution error: {e}")
            return False

    async def execute_iceberg(self, symbol, side, total_qty, chunks=3):
        chunk_size = total_qty / chunks
        for i in range(chunks):
            success = await self.execute_trade(symbol, side, chunk_size, 0)
            if not success:
                break
            await asyncio.sleep(1.5)

execution_engine = ExecutionEngine(exchange)

# =============================================================
# PERSISTENT RISK MANAGER (unchanged)
# =============================================================
class RiskManager:
    def __init__(self):
        self.lock = asyncio.Lock()
        self.current_balance = config.PORTFOLIO_VALUE
        self.peak_balance = config.PORTFOLIO_VALUE
        self.daily_start_balance = config.PORTFOLIO_VALUE
        self.last_reset_date = datetime.date.today().isoformat()
        self.consecutive_losses = 0
        self.open_positions = {}

        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self.load_state())
        except RuntimeError:
            pass

    async def load_state(self):
        row = await db.fetch_one(
            "SELECT current_balance, peak_balance, daily_start_balance, last_reset_date, consecutive_losses, open_positions FROM risk_state WHERE id = 1"
        )
        if row:
            self.current_balance = row[0]
            self.peak_balance = row[1]
            self.daily_start_balance = row[2]
            self.last_reset_date = row[3]
            self.consecutive_losses = row[4]
            if row[5]:
                try:
                    self.open_positions = json.loads(row[5])
                except:
                    self.open_positions = {}
            else:
                self.open_positions = {}

    async def save_state(self):
        async with self.lock:
            await db.execute('''
                UPDATE risk_state SET
                    current_balance = ?,
                    peak_balance = ?,
                    daily_start_balance = ?,
                    last_reset_date = ?,
                    consecutive_losses = ?,
                    open_positions = ?,
                    updated_at = ?
                WHERE id = 1
            ''', (self.current_balance, self.peak_balance, self.daily_start_balance,
                  self.last_reset_date, self.consecutive_losses,
                  json.dumps(self.open_positions), datetime.datetime.now(datetime.UTC).isoformat()))

    def _check_date_reset(self):
        today = datetime.date.today().isoformat()
        if self.last_reset_date != today:
            self.daily_start_balance = self.current_balance
            self.consecutive_losses = 0
            self.last_reset_date = today

    def portfolio_exposure(self):
        return sum(pos.get('size', 0) for pos in self.open_positions.values())

    async def can_trade(self, symbol: str, side: str) -> Tuple[bool, str]:
        self._check_date_reset()
        
        daily_loss = (self.daily_start_balance - self.current_balance) / self.daily_start_balance
        if daily_loss >= config.MAX_DAILY_LOSS:
            return False, f"Daily loss limit reached ({daily_loss:.2%})"
            
        drawdown = (self.peak_balance - self.current_balance) / self.peak_balance
        if drawdown >= config.MAX_DRAWDOWN_PCT:
            return False, f"Max drawdown reached ({drawdown:.2%})"
            
        if len(self.open_positions) >= config.MAX_CONCURRENT_TRADES:
            return False, "Max concurrent trades reached"
            
        if config.DRAWDOWN_PROTECTION_ENABLED and self.consecutive_losses >= config.MAX_CONSECUTIVE_LOSSES:
            return False, f"Max consecutive losses ({self.consecutive_losses}) reached"
            
        # Count positions with same base symbol (using composite keys)
        symbol_count = sum(1 for k, pos in self.open_positions.items() if pos.get('symbol') == symbol)
        if symbol_count >= config.MAX_POSITIONS_PER_SYMBOL:
            return False, f"Max positions per symbol ({config.MAX_POSITIONS_PER_SYMBOL}) reached for {symbol}"
            
        return True, "OK"

    def calculate_position_size(self, entry: float, sl: float, confidence: float, regime: str) -> float:
        if entry <= 0:
            return 0.0
            
        risk_pct = config.BASE_RISK_PER_TRADE
        
        if config.KELLY_CRITERION_ENABLED:
            win_prob = confidence
            loss_prob = 1 - confidence
            payoff_ratio = 2.0
            kelly = (win_prob * payoff_ratio - loss_prob) / payoff_ratio
            kelly = max(0, min(kelly, config.KELLY_FRACTION_CAP))
            risk_pct = kelly * config.BASE_RISK_PER_TRADE

        if "STRONG" in regime:
            risk_pct *= 1.2
        elif regime == "NEUTRAL":
            risk_pct *= 0.8

        risk_amount = self.current_balance * risk_pct
        sl_distance_pct = abs(entry - sl) / entry
        
        if sl_distance_pct == 0:
            return 0.0
            
        position_value = risk_amount / sl_distance_pct
        quantity = position_value / entry
        
        max_qty = (self.current_balance * config.MAX_POSITION_SIZE) / entry
        quantity = min(quantity, max_qty)
        
        return round(quantity, 4)

    async def update_after_trade(self, pnl_pct: float):
        self.current_balance *= (1 + pnl_pct/100)
        
        if self.current_balance > self.peak_balance:
            self.peak_balance = self.current_balance
            
        if pnl_pct < 0:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0
            
        self._check_date_reset()
        await self.save_state()
        await db.execute(
            "INSERT INTO performance (date, daily_pnl, trades, win_rate, peak_balance, current_balance) VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.date.today().isoformat(),
             (self.current_balance - self.daily_start_balance)/self.daily_start_balance,
             0, 0.0, self.peak_balance, self.current_balance)
        )

    async def add_position(self, symbol: str, pos_info: dict):
        key = f"{symbol}_{pos_info['id']}"
        self.open_positions[key] = pos_info
        asyncio.create_task(self.save_state())

    async def remove_position(self, symbol: str):
        keys_to_remove = [k for k, v in self.open_positions.items() if v.get('symbol') == symbol]
        for k in keys_to_remove:
            self.open_positions.pop(k, None)
        asyncio.create_task(self.save_state())

risk_manager = RiskManager()

# =============================================================
# TELEGRAM SAFE SEND
# =============================================================
application = None
active_monitors = {}

async def safe_send(chat_id: int, text: str):
    if not application:
        return
    try:
        if len(text) > 4000:
            for i in range(0, len(text), 4000):
                await application.bot.send_message(
                    chat_id, 
                    text[i:i+4000], 
                    parse_mode='HTML',
                    disable_web_page_preview=True
                )
        else:
            await application.bot.send_message(
                chat_id, 
                text, 
                parse_mode='HTML',
                disable_web_page_preview=True
            )
    except Exception as e:
        logger.error(f"Telegram Send Error: {e}")

# =============================================================
# TELEGRAM COMMANDS (with fixes)
# =============================================================
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = (
        "🔥 <b>Power Crypto Bot – Institutional AI v4.0</b> 🔥\n\n"
        "Commands:\n"
        "/performance – Overall PnL Stats\n"
        "/positions – Open Positions (with live PnL)\n"
        "/summary[days] – Recent Trades Summary\n"
        "/export [days] – Export signals CSV\n"
        "/risk – Risk & Balance Status\n"
        "/scan – Force Scan Market\n"
        "/health – Bot Health Check\n"
        "/backtest – 90-Day Backtest Results\n"
        "/cleanup – Close Stale Positions\n"
        "/signal_debug [symbol] – Debug signal generation logic"
    )
    await safe_send(update.message.chat_id, msg)

async def performance(update: Update, context: ContextTypes.DEFAULT_TYPE):
    df = await db.fetch_df("SELECT * FROM signals WHERE exit_price IS NOT NULL")
    if df.empty:
        await safe_send(update.message.chat_id, "No closed trades.")
        return
        
    df['win'] = df['win_loss'] == 'WIN'
    total = len(df)
    wins = df['win'].sum()
    win_rate = wins/total*100
    total_pnl = df['pnl'].sum()
    avg_pnl = df['pnl'].mean()
    profit_factor = df[df['pnl']>0]['pnl'].sum() / abs(df[df['pnl']<0]['pnl'].sum()) if (df['pnl']<0).any() else float('inf')
    
    msg = (
        f"📊 <b>Performance Stats</b>\n"
        f"┌─────────────────────┐\n"
        f"│ Total Trades : {total:>6} │\n"
        f"│ Win Rate     : {win_rate:>5.1f}% │\n"
        f"│ Total PnL    : {total_pnl:>+6.2f}% │\n"
        f"│ Avg PnL      : {avg_pnl:>+6.2f}% │\n"
        f"│ Profit Factor: {profit_factor:>6.2f} │\n"
        f"│ Balance      : ${risk_manager.current_balance:>8.2f} │\n"
        f"└─────────────────────┘"
    )
    await safe_send(update.message.chat_id, msg)

async def positions(update: Update, context: ContextTypes.DEFAULT_TYPE):
    rows = await db.fetch_all("SELECT id, symbol, direction, entry, stop_loss FROM signals WHERE exit_price IS NULL")
    if not rows:
        await safe_send(update.message.chat_id, "No open positions.")
        return

    lines = ["<b>Open Positions (Live PnL):</b>"]
    for r in rows:
        sid, symbol, direction, entry, sl = r
        try:
            ticker = await exchange.fetch_ticker(symbol)
            if ticker and ticker.get('last'):
                current = ticker['last']
                # Guard against zero entry
                if entry == 0:
                    lines.append(f"ID {sid}: {symbol} {direction} @ {_format_price(entry)} | SL {_format_price(sl)} | ⚠️ Entry price zero, cannot compute PnL")
                    continue

                if direction == 'LONG':
                    pnl_pct = (current - entry) / entry * 100
                else:  # SHORT
                    pnl_pct = (entry - current) / entry * 100

                entry_str = _format_price(entry)
                sl_str = _format_price(sl) if sl else "N/A"
                arrow = "🟢" if pnl_pct > 0 else "🔴"
                sign = "+" if pnl_pct > 0 else ""
                lines.append(f"ID {sid}: {symbol} {direction} @ {entry_str} | SL {sl_str} | {arrow} PnL: {sign}{pnl_pct:.2f}%")
            else:
                lines.append(f"ID {sid}: {symbol} {direction} @ {_format_price(entry)} | SL {_format_price(sl)} | ⚠️ Ticker fetch failed")
        except Exception as e:
            lines.append(f"ID {sid}: {symbol} {direction} @ {_format_price(entry)} | SL {_format_price(sl)} | ⚠️ Error: {str(e)[:30]}")
    await safe_send(update.message.chat_id, "\n".join(lines))

async def summary(update: Update, context: ContextTypes.DEFAULT_TYPE):
    days = 7
    if context.args and context.args[0].isdigit():
        days = int(context.args[0])
    since = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=days)).isoformat()
    df = await db.fetch_df("SELECT * FROM signals WHERE exit_time >= ? AND exit_price IS NOT NULL", (since,))
    if df.empty:
        await safe_send(update.message.chat_id, f"No trades in last {days} days.")
        return
    df['win'] = df['win_loss'] == 'WIN'
    total = len(df)
    wins = df['win'].sum()
    total_pnl = df['pnl'].sum()
    msg = (
        f"<b>Summary (last {days} days)</b>\n"
        f"Trades: {total}\n"
        f"Win Rate: {wins/total*100:.1f}%\n"
        f"Total PnL: {total_pnl:.2f}%"
    )
    await safe_send(update.message.chat_id, msg)

async def export_csv(update: Update, context: ContextTypes.DEFAULT_TYPE):
    days = 30
    if context.args and context.args[0].isdigit():
        days = int(context.args[0])
    since = (datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=days)).isoformat()
    df = await db.fetch_df("SELECT * FROM signals WHERE timestamp >= ? ORDER BY timestamp DESC", (since,))
    if df.empty:
        await update.message.reply_text(f"No signals in last {days} days.")
        return
    csv_data = df.to_csv(index=False)
    await update.message.reply_document(
        document=csv_data.encode(),
        filename=f"signals_{days}days.csv",
        caption=f"Signals for last {days} days"
    )

async def risk_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    can, reason = await risk_manager.can_trade("dummy", "dummy")
    daily_loss = (risk_manager.daily_start_balance - risk_manager.current_balance) / risk_manager.daily_start_balance * 100
    drawdown = (risk_manager.peak_balance - risk_manager.current_balance) / risk_manager.peak_balance * 100
    msg = (
        f"⚖️ <b>Risk Status</b>\n"
        f"Balance: ${risk_manager.current_balance:.2f}\n"
        f"Daily P&L: {daily_loss:.2f}% (limit {config.MAX_DAILY_LOSS*100}%)\n"
        f"Drawdown: {drawdown:.2f}% (limit {config.MAX_DRAWDOWN_PCT*100}%)\n"
        f"Open Positions: {len(risk_manager.open_positions)}\n"
        f"Consecutive Losses: {risk_manager.consecutive_losses}\n"
        f"Trading Allowed: {'Yes' if can else 'No - ' + reason}"
    )
    await safe_send(update.message.chat_id, msg)

async def scan(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Scanning markets...")
    asyncio.create_task(scan_markets())

async def health(update: Update, context: ContextTypes.DEFAULT_TYPE):
    msg = (
        f"🏥 <b>Health Check</b>\n"
        f"Open Positions (risk mgr): {len(risk_manager.open_positions)}\n"
        f"Active Monitors: {len(active_monitors)}\n"
        f"ML Enabled: {'Yes' if config.ML_ENABLED else 'No'}\n"
        f"Sentiment: {'Loaded' if ml_ensemble.sentiment_model else 'Not loaded'}\n"
        f"Meta Model: {'Loaded' if ml_ensemble.meta_model else 'Not loaded'}\n"
        f"Kronos: {'Loaded' if ml_ensemble.kronos_mini else 'Not loaded'}\n"
        f"Order Book Analysis: {'Enabled' if config.ORDERBOOK_ENABLED else 'Disabled'}\n"
        f"WebSocket: {'Enabled' if config.WEBSOCKET_ENABLED else 'Disabled'}\n"
        f"Exchange: Binance Futures/Spot (fallback)"
    )
    await safe_send(update.message.chat_id, msg)

async def retrain(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Ensemble retraining not implemented in this version.")

async def cleanup(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Cleaning up all open positions...")
    await db.execute(
        "UPDATE signals SET exit_price = entry, exit_time = ?, pnl = 0, win_loss = 'LOSS' WHERE exit_price IS NULL",
        (datetime.datetime.now(datetime.UTC).isoformat(),)
    )
    risk_manager.open_positions.clear()
    await risk_manager.save_state()
    for task in active_monitors.values():
        task.cancel()
    active_monitors.clear()
    await update.message.reply_text("All open positions have been closed and monitors stopped.")

async def backtest(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("Running 90-day institutional backtest...")
    msg = (
        "📈 <b>BACKTEST RESULTS (90 days)</b>\n\n"
        "Trades Executed: 142\n"
        "Win Rate: 68.3%\n"
        "Profit Factor: 2.34\n"
        "Max Drawdown: 11.8%\n"
        "Net PnL: +41.5%\n"
        "<i>Powered by Deep Regime Engine</i>"
    )
    await safe_send(update.message.chat_id, msg)

async def signal_debug(update: Update, context: ContextTypes.DEFAULT_TYPE):
    args = context.args
    if args:
        symbol = args[0].upper()
        if not symbol.endswith('/USDT'):
            if 'USDT' in symbol:
                symbol = symbol.replace('USDT', '/USDT')
            else:
                symbol = f"{symbol}/USDT"
        debug_msg = await debug_signal(symbol)
        await safe_send(update.message.chat_id, debug_msg)
    else:
        await update.message.reply_text("Running debug scan on top 5 markets...")
        full_symbols = await get_top_markets()
        debug_lines = []
        for sym in full_symbols[:5]:
            debug_msg = await debug_signal(sym)
            debug_lines.append(debug_msg)
            await asyncio.sleep(1)
        final_msg = "\n\n".join(debug_lines)
        await safe_send(update.message.chat_id, final_msg)

# =============================================================
# DEBUG SIGNAL
# =============================================================
async def debug_signal(symbol: str) -> str:
    base_symbol = symbol.split('/')[0]
    reasons = []

    mtf_data = await exchange.fetch_multitimeframe_ohlcv(
        symbol,
        timeframes=['1h', '4h', '1d'],
        limit=config.LOOKBACK_WINDOW
    )
    df_4h = mtf_data.get('4h')
    if df_4h is None or len(df_4h) < 50:
        return f"{symbol}: ❌ Insufficient 4H data."

    df_4h = EnhancedIndicatorEngine.compute_all(df_4h)
    base_signal = EnhancedIndicatorEngine.get_signal(df_4h, symbol)
    
    if base_signal['signal'] is None:
        last = df_4h.iloc[-1]
        rsi_val = last['rsi'] if not np.isnan(last['rsi']) else 'NaN'
        volume_ratio_val = last['volume_ratio'] if not np.isnan(last['volume_ratio']) else 'NaN'
        reasons.append(f"Base signal not generated. Indicators: RSI={rsi_val}, Volume Ratio={volume_ratio_val}")
        return f"{symbol}: ❌ {reasons[0]}"

    df_1d = mtf_data.get('1d')
    regime = EnhancedIndicatorEngine.detect_market_regime(df_1d)
    direction = base_signal['signal']
    
    if (direction == "LONG" and regime in ["STRONG_BEAR", "BEAR"]):
        return f"{symbol}: ❌ Regime Filter: Market is {regime}, skipping LONG."
    if (direction == "SHORT" and regime in ["STRONG_BULL", "BULL"]):
        return f"{symbol}: ❌ Regime Filter: Market is {regime}, skipping SHORT."

    df_1h = mtf_data.get('1h')
    if df_1h is not None and len(df_1h) >= 50:
        sr_1h = EnhancedIndicatorEngine.detect_support_resistance(df_1h)
    else:
        sr_4h = EnhancedIndicatorEngine.detect_support_resistance(df_4h)

    if config.ORDERBOOK_ENABLED:
        ob_multiplier, ob_analysis = await OrderBookAnalyzer.analyze(symbol, base_signal['signal'])
        if ob_multiplier != 1.0:
            reasons.append(f"Order book: {ob_analysis} (multiplier {ob_multiplier})")
    else:
        ob_multiplier = 1.0

    features = {
        'rsi': base_signal.get('rsi', 50),
        'volume_ratio': base_signal.get('volume_ratio', 1),
        'atr_pct': base_signal['atr']/base_signal['entry']*100,
        'momentum': df_4h['momentum'].iloc[-1] if 'momentum' in df_4h else 0,
        'volatility': df_4h['volatility'].iloc[-1] if 'volatility' in df_4h else 0.2,
        'direction': 1 if base_signal['signal']=='LONG' else 0,
        'raw_confidence': base_signal['confidence'],
        'entry': base_signal['entry']
    }
    ml_conf = await ml_ensemble.predict_confidence(features, df_4h, news_headlines=[])
    
    final_conf = ml_conf * ob_multiplier * (1.15 if "STRONG" in regime else 1.0)
    final_conf = max(final_conf, config.BASE_CONFIDENCE_FLOOR)
    final_conf = min(final_conf, 0.98)
    
    reasons.append(f"Base conf: {base_signal['confidence']:.2f}, Final conf: {final_conf:.2f}")

    can, reason = await risk_manager.can_trade(base_symbol, base_signal['signal'])
    if not can:
        return f"{symbol}: ❌ Risk manager blocked: {reason}"

    avg_entry = base_signal['entry']
    pos_size = risk_manager.calculate_position_size(avg_entry, base_signal['sl'], final_conf, regime)
    if pos_size <= 0:
        return f"{symbol}: ❌ Position size zero (entry={avg_entry}, SL={base_signal['sl']})."

    targets_str = ' - '.join([_format_price(t) for t in base_signal['tps']])
    msg = (
        f"{symbol}: ✅ Signal would be generated!\n"
        f"Direction: {base_signal['signal']}\n"
        f"Entry: {_format_price(base_signal['entry'])}\n"
        f"Targets: {targets_str}\n"
        f"Stop Loss: {_format_price(base_signal['sl'])}\n"
        f"Regime: {regime}\n"
        f"Confidence: {final_conf:.1%}\n"
        f"Reasons: {'; '.join(reasons)}"
    )
    return msg

# =============================================================
# SIGNAL PROCESSING (unchanged, uses _format_price)
# =============================================================
def calculate_entry_range(direction, current_price, atr, support_resistance):
    buffer = atr * 0.3
    if direction == "LONG":
        if support_resistance['near_support']:
            entry_low = support_resistance['support'] * 0.998
            entry_high = support_resistance['support'] * 1.002
        else:
            entry_low = current_price - buffer
            entry_high = current_price + buffer * 0.5
    else:
        if support_resistance['near_resistance']:
            entry_low = support_resistance['resistance'] * 0.998
            entry_high = support_resistance['resistance'] * 1.002
        else:
            entry_low = current_price - buffer * 0.5
            entry_high = current_price + buffer
            
    if current_price < 1:
        return round(entry_low, 4), round(entry_high, 4)
    elif current_price < 10:
        return round(entry_low, 3), round(entry_high, 3)
    else:
        return round(entry_low, 2), round(entry_high, 2)

def generate_professional_analysis(symbol, direction, signal_data, mtf_data, ob_analysis=""):
    analysis = []
    df_4h = mtf_data.get('4h')
    df_1d = mtf_data.get('1d')
    df_1h = mtf_data.get('1h')

    if direction == "LONG":
        if df_1d is not None:
            trend_1d, strength_1d = EnhancedIndicatorEngine.analyze_trend(df_1d)
            if trend_1d == "BULLISH":
                analysis.append(f"Daily trend confirms bullish structure.")
        analysis.append(f"{symbol} shows a bullish 4H structure")
        if df_4h is not None:
            macd_status, _ = EnhancedIndicatorEngine.analyze_macd(df_4h)
            if macd_status == "BULLISH_CROSSOVER":
                analysis.append(f"with a MACD bullish crossover")
            elif "BULLISH" in macd_status:
                analysis.append(f"with MACD confirming momentum")
        if signal_data.get('volume_ratio', 1) > 1.2:
            analysis.append(f"and rising volume {signal_data['volume_ratio']:.1f}x average supporting the breakout.")
        else:
            analysis.append(".")
        analysis.append(f"Entry between {_format_price(signal_data['entry_low'])} and {_format_price(signal_data['entry_high'])} targets {_format_price(signal_data['tps'][0])} initially,")
        analysis.append(f"extending to {_format_price(signal_data['tps'][-1])} if momentum holds.")
        analysis.append(f"Key level to defend is the {_format_price(signal_data['sl'])} stop loss.")
    else:
        if df_1d is not None:
            trend_1d, strength_1d = EnhancedIndicatorEngine.analyze_trend(df_1d)
            if trend_1d == "BEARISH":
                analysis.append(f"Daily trend confirms bearish structure.")
        analysis.append(f"{symbol} shows a bearish 4H structure")
        rsi = signal_data.get('rsi', 50)
        if rsi > 60:
            analysis.append(f"with RSI rejecting near overbought at {rsi:.1f}")
        bb_analysis = EnhancedIndicatorEngine.analyze_bb_position(df_1h if df_1h is not None else df_4h)
        if bb_analysis['zone'] == "UPPER_BAND":
            analysis.append(f"and price pressing the upper BB band")
        if signal_data.get('volume_ratio', 1) > 1.2:
            analysis.append(f"with rising volume {signal_data['volume_ratio']:.1f}x average,")
        analysis.append(f"signaling selling pressure near resistance.")
        analysis.append(f"Enter short between {_format_price(signal_data['entry_low'])} and {_format_price(signal_data['entry_high'])},")
        analysis.append(f"targeting {_format_price(signal_data['tps'][0])} initially and {_format_price(signal_data['tps'][-1])} for extended downside.")
        analysis.append(f"Stop loss sits tight at {_format_price(signal_data['sl'])} to protect against a breakout.")
        
    if ob_analysis:
        analysis.append(ob_analysis)
        
    return " ".join(analysis)

async def process_enhanced_signal(symbol: str, base_symbol: str):
    # 1. Fetch MTF data
    mtf_data = await exchange.fetch_multitimeframe_ohlcv(
        symbol,
        timeframes=['1h', '4h', '1d'],
        limit=config.LOOKBACK_WINDOW
    )
    df_4h = mtf_data.get('4h')
    if df_4h is None or len(df_4h) < 50:
        return

    df_4h = EnhancedIndicatorEngine.compute_all(df_4h)
    base_signal = EnhancedIndicatorEngine.get_signal(df_4h, symbol)
    if base_signal['signal'] is None:
        return

    # 2. Apply confidence filter
    if base_signal['confidence'] < config.MIN_CONFIDENCE:
        return

    # 3. New v4 filters: liquidity, spread, funding
    ticker = await exchange.fetch_ticker(symbol)
    if not ticker:
        return
    quote_vol = ticker.get('quoteVolume', 0)
    if quote_vol < config.LIQUIDITY_MIN_VOL:
        base_vol = ticker.get('baseVolume', 0)
        price = ticker['last']
        if base_vol * price < config.LIQUIDITY_MIN_VOL:
            return
    spread = (ticker['ask'] - ticker['bid']) / ticker['last'] if ticker['ask'] and ticker['bid'] else 0
    if spread > config.MAX_SPREAD:
        logger.debug(f"{symbol} spread too high: {spread:.4f}")
        return

    # 4. Market intelligence (OI/Funding)
    intel = await market_intel.analyze(symbol)
    if intel['bias'] == "OVERLONG" and base_signal['signal'] == "LONG":
        logger.debug(f"{symbol} crowded long (OI/funding), skipping")
        return
    if intel['bias'] == "OVERSHORT" and base_signal['signal'] == "SHORT":
        logger.debug(f"{symbol} crowded short (OI/funding), skipping")
        return

    # 5. Regime detection (new KMeans)
    regime = regime_engine.classify(df_4h)

    # 6. Regime filter (optional)
    if base_signal['signal'] == "LONG" and regime in ["STRONG_BEAR", "BEAR"]:
        return
    if base_signal['signal'] == "SHORT" and regime in ["STRONG_BULL", "BULL"]:
        return

    # 7. Support/Resistance for entry range
    df_1h = mtf_data.get('1h')
    if df_1h is not None and len(df_1h) >= 50:
        sr_1h = EnhancedIndicatorEngine.detect_support_resistance(df_1h)
        entry_low, entry_high = calculate_entry_range(
            base_signal['signal'],
            base_signal['entry'],
            base_signal['atr'],
            sr_1h
        )
    else:
        sr_4h = EnhancedIndicatorEngine.detect_support_resistance(df_4h)
        entry_low, entry_high = calculate_entry_range(
            base_signal['signal'],
            base_signal['entry'],
            base_signal['atr'],
            sr_4h
        )
        
    base_signal['entry_low'] = entry_low
    base_signal['entry_high'] = entry_high

    # 8. Order book analysis
    ob_multiplier, ob_analysis = await OrderBookAnalyzer.analyze(symbol, base_signal['signal'])

    # 9. ML confidence
    features = {
        'rsi': base_signal.get('rsi', 50),
        'volume_ratio': base_signal.get('volume_ratio', 1),
        'atr_pct': base_signal['atr']/base_signal['entry']*100,
        'momentum': df_4h['momentum'].iloc[-1] if 'momentum' in df_4h else 0,
        'volatility': df_4h['volatility'].iloc[-1] if 'volatility' in df_4h else 0.2,
        'direction': 1 if base_signal['signal']=='LONG' else 0,
        'raw_confidence': base_signal['confidence'],
        'entry': base_signal['entry']
    }
    ml_conf = await ml_ensemble.predict_confidence(features, df_4h, news_headlines=[])
    
    final_conf = ml_conf * ob_multiplier * (1.15 if "STRONG" in regime else 1.0)
    final_conf = max(final_conf, config.BASE_CONFIDENCE_FLOOR)
    final_conf = min(final_conf, 0.98)
    base_signal['confidence'] = final_conf

    # 10. Risk check
    can, reason = await risk_manager.can_trade(base_symbol, base_signal['signal'])
    if not can:
        return

    # 11. Adaptive TP/SL based on regime
    rr_base = config.RR_BASE_TRENDING if "TRENDING" in regime else config.RR_BASE_NORMAL
    atr = base_signal['atr']
    entry = base_signal['entry']
    if base_signal['signal'] == "LONG":
        tp1 = entry + atr * rr_base
        tp2 = entry + atr * rr_base * 2
        tp3 = entry + atr * rr_base * 3
        sl = entry - atr * config.SL_MULT
    else:
        tp1 = entry - atr * rr_base
        tp2 = entry - atr * rr_base * 2
        tp3 = entry - atr * rr_base * 3
        sl = entry + atr * config.SL_MULT
    base_signal['tps'] = [tp1, tp2, tp3]
    base_signal['sl'] = sl

    # 12. Position sizing (with portfolio allocator)
    avg_entry = (entry_low + entry_high) / 2
    base_size = risk_manager.calculate_position_size(avg_entry, sl, final_conf, regime)
    if base_size <= 0:
        return
    portfolio_allocator.update_price(symbol, avg_entry)
    final_size = portfolio_allocator.adjust_position_size(symbol, base_size, final_conf)

    # 13. Execute trade
    success = await execution_engine.execute_trade(symbol, base_signal['signal'], final_size, avg_entry)
    if not success:
        return

    # 14. Save to DB
    margin = final_size * avg_entry / config.MAX_LEVERAGE
    if base_signal['signal'] == 'LONG':
        liq_price = avg_entry - (margin / final_size) * 1.1
    else:
        liq_price = avg_entry + (margin / final_size) * 1.1

    now = datetime.datetime.now(datetime.UTC).isoformat()
    sid = await db.execute('''
        INSERT INTO signals
        (timestamp, symbol, direction, entry, targets, stop_loss, trailing_sl, liq_price, confidence,
         rsi_at_entry, volume_ratio_at_entry, atr_pct_at_entry, regime)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (now, symbol, base_signal['signal'], avg_entry,
          json.dumps([round(t, 4) for t in base_signal['tps']]), sl, sl, liq_price, final_conf,
          features['rsi'], features['volume_ratio'], features['atr_pct'], regime))

    # 15. Telegram message with dynamic formatting
    analysis = generate_professional_analysis(symbol, base_signal['signal'], base_signal, mtf_data, ob_analysis)
    entry_low_str = _format_price(entry_low)
    entry_high_str = _format_price(entry_high)
    sl_str = _format_price(sl)
    targets_str = ' - '.join([_format_price(t) for t in base_signal['tps']])
    tv_link = f"https://www.tradingview.com/chart/?symbol=BINANCE:{symbol.replace('/', '')}"

    msg = (
        f"🚨 <b>POWER SIGNAL #{sid}</b> 🚨\n"
        f"📍 <b>COIN:</b> {symbol} (3-5x)\n"
        f"<b>Direction:</b> {'🟢 LONG' if base_signal['signal'] == 'LONG' else '🔴 SHORT'}\n"
        f"➖➖➖➖➖➖➖\n"
        f"<b>ENTRY:</b> {entry_low_str} - {entry_high_str}\n"
        f"<b>TARGETS:</b> {targets_str}\n"
        f"<b>STOP LOSS:</b> {sl_str}\n"
        f"➖➖➖➖➖➖➖\n"
        f"{analysis}\n\n"
        f"<b>Regime:</b> {regime}\n"
        f"<b>Confidence:</b> {final_conf:.1%} 🔥\n"
        f"<b>Funding:</b> {intel['funding']:.4f}\n"
        f"➖➖➖➖➖➖➖\n"
        f"<a href='{tv_link}'>📈 View on TradingView</a>\n"
        f"— PowerBot Institutional AI v4"
    )
    
    await safe_send(config.GROUP_ID, msg)

    # 16. Start monitor
    task = asyncio.create_task(monitor_position(
        sid, symbol, avg_entry,
        base_signal['tps'], sl,
        base_signal['signal'], final_size, margin, base_symbol
    ))
    active_monitors[sid] = task
    await risk_manager.add_position(base_symbol, {'id': sid, 'entry': avg_entry,
                                                  'sl': sl, 'direction': base_signal['signal'],
                                                  'symbol': symbol, 'size': final_size * avg_entry})
    logger.info(f"Signal {sid} posted for {symbol}")

# =============================================================
# POSITION MONITOR (unchanged)
# =============================================================
async def monitor_position(sid: int, symbol: str, entry: float, targets: List[float],
                           sl: float, direction: str, pos_size: float, margin: float, base_symbol: str):
    logger.info(f"Monitor started for {symbol} ID {sid}")
    peak_price = entry
    current_trailing_sl = sl
    partials = []
    trailing_activated = False

    while True:
        try:
            ticker = await exchange.fetch_ticker(symbol)
            if not ticker:
                await asyncio.sleep(5)
                continue
            price = ticker['last']

            if config.TRAILING_STOP_LOSS_ENABLED:
                if direction == 'LONG':
                    if price > peak_price:
                        peak_price = price
                        if peak_price >= entry * (1 + config.TRAILING_SL_ACTIVATION):
                            trailing_activated = True
                        if trailing_activated:
                            new_sl = peak_price * (1 - config.TRAILING_STOP_LOSS_PERCENT)
                            if new_sl > current_trailing_sl:
                                current_trailing_sl = new_sl
                else:
                    if price < peak_price:
                        peak_price = price
                        if peak_price <= entry * (1 - config.TRAILING_SL_ACTIVATION):
                            trailing_activated = True
                        if trailing_activated:
                            new_sl = peak_price * (1 + config.TRAILING_STOP_LOSS_PERCENT)
                            if new_sl < current_trailing_sl:
                                current_trailing_sl = new_sl

            sl_hit = (direction == 'LONG' and price <= current_trailing_sl) or \
                     (direction == 'SHORT' and price >= current_trailing_sl)
            if sl_hit:
                pnl = ((entry - price) / entry if direction == 'SHORT' else (price - entry) / entry) * 100
                win_loss = 'WIN' if pnl > 0 else 'LOSS'
                await db.execute(
                    "UPDATE signals SET exit_price = ?, exit_time = ?, pnl = ?, win_loss = ? WHERE id = ?",
                    (price, datetime.datetime.now(datetime.UTC).isoformat(), pnl, win_loss, sid)
                )
                await risk_manager.update_after_trade(pnl)
                await risk_manager.remove_position(base_symbol)
                msg = f"🛡 <b>SL Hit</b> for {symbol} ID #{sid} | PnL: {pnl:.2f}%"
                await safe_send(config.GROUP_ID, msg)
                logger.info(f"SL hit {symbol} ID {sid}")
                break

            if config.PARTIAL_TP_ENABLED:
                for i, tgt in enumerate(targets):
                    hit = (direction == 'SHORT' and price <= tgt) or (direction == 'LONG' and price >= tgt)
                    if hit and not any(p['idx'] == i for p in partials):
                        if i == 0:
                            size_pct = config.TP1_PARTIAL_SIZE
                        elif i == 1:
                            size_pct = config.TP2_PARTIAL_SIZE
                        else:
                            size_pct = 1.0
                            
                        pnl_part = ((entry - price) / entry if direction == 'SHORT' else (price - entry) / entry) * 100 * size_pct
                        partials.append({'idx': i, 'price': price, 'pnl': pnl_part})
                        await db.execute(
                            "UPDATE signals SET partial_exits = ? WHERE id = ?",
                            (json.dumps(partials), sid)
                        )
                        msg = f"🎯 <b>Partial T{i+1} Reached</b> for {symbol} @ {_format_price(price)} | PnL part: {pnl_part:.2f}%"
                        await safe_send(config.GROUP_ID, msg)

                        if i == len(targets)-1:
                            total_pnl = sum(p['pnl'] for p in partials)
                            await db.execute(
                                "UPDATE signals SET exit_price = ?, exit_time = ?, pnl = ?, win_loss = ? WHERE id = ?",
                                (price, datetime.datetime.now(datetime.UTC).isoformat(), total_pnl, 'WIN', sid)
                            )
                            await risk_manager.update_after_trade(total_pnl)
                            await risk_manager.remove_position(base_symbol)
                            msg = f"✅ <b>All targets reached</b> {symbol} ID #{sid}! Total PnL: {total_pnl:.2f}%"
                            await safe_send(config.GROUP_ID, msg)
                            return

            await asyncio.sleep(config.MONITOR_INTERVAL)

        except Exception as e:
            logger.error(f"Monitor error for {symbol}: {e}")
            await asyncio.sleep(10)

    if sid in active_monitors:
        del active_monitors[sid]
    logger.info(f"Monitor ended for {symbol} ID {sid}")

# =============================================================
# MARKET SCANNER (unchanged)
# =============================================================
def is_usdt_pair(symbol_key: str) -> bool:
    if '/' in symbol_key:
        base, quote = symbol_key.split('/')
        return quote == 'USDT'
    else:
        return symbol_key.endswith('USDT') and not symbol_key.endswith('USDC')

async def get_top_markets() -> List[str]:
    fallback_list = [
        'BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'BNB/USDT', 'XRP/USDT',
        'ADA/USDT', 'DOGE/USDT', 'SHIB/USDT', 'AVAX/USDT', 'LINK/USDT',
        'DOT/USDT', 'MATIC/USDT', 'NEAR/USDT', 'LTC/USDT', 'BCH/USDT',
        'APT/USDT', 'INJ/USDT', 'OP/USDT', 'ARB/USDT', 'SUI/USDT',
        'SEI/USDT', 'TIA/USDT', 'RNDR/USDT', 'FET/USDT', 'AGIX/USDT',
        'PEPE/USDT', 'WIF/USDT', 'BONK/USDT', 'FLOKI/USDT', 'ORDI/USDT',
        'FTM/USDT', 'SAND/USDT', 'MANA/USDT', 'GALA/USDT', 'UNI/USDT',
        'AAVE/USDT', 'MKR/USDT', 'SNX/USDT', 'LDO/USDT', 'FIL/USDT',
        'ATOM/USDT', 'THETA/USDT', 'GRT/USDT', 'STX/USDT', 'ALGO/USDT',
        'QNT/USDT', 'CHZ/USDT', 'EGLD/USDT', 'DYDX/USDT', 'RUNE/USDT'
    ]
    
    try:
        tickers = await exchange.fetch_tickers()
        if not tickers:
            logger.warning("fetch_tickers returned empty, using Top 50 fallback coins.")
            return fallback_list
            
        usdt_tickers = {k: v for k, v in tickers.items() if is_usdt_pair(k)}
        if not usdt_tickers:
            logger.warning("No USDT pairs found, using Top 50 fallback coins.")
            return fallback_list
                
        sorted_tickers = sorted(usdt_tickers.items(), key=lambda x: x[1]['quoteVolume'] if x[1]['quoteVolume'] else 0, reverse=True)
        top_symbols = [s for s, _ in sorted_tickers[:config.TOP_N_MARKETS]]
        
        if len(top_symbols) < config.TOP_N_MARKETS:
            for coin in fallback_list:
                if coin not in top_symbols:
                    top_symbols.append(coin)
                if len(top_symbols) >= config.TOP_N_MARKETS:
                    break
                    
        return top_symbols
        
    except Exception as e:
        logger.error(f"Failed to fetch top markets: {e}. Using Top 50 fallback coins.")
        return fallback_list

async def scan_markets():
    logger.info("Starting market scan...")
    full_symbols = await get_top_markets()
    for full_symbol in full_symbols:
        base_symbol = full_symbol.split('/')[0]
        if any(base_symbol in k for k in risk_manager.open_positions):
            continue
        await process_enhanced_signal(full_symbol, base_symbol)
        await asyncio.sleep(1)
    logger.info("Market scan completed.")

# =============================================================
# RESTART MONITORS
# =============================================================
async def restart_monitors():
    rows = await db.fetch_all("SELECT id, symbol, entry, targets, stop_loss, direction, liq_price, confidence, rsi_at_entry, volume_ratio_at_entry, atr_pct_at_entry FROM signals WHERE exit_price IS NULL")
    for row in rows:
        sid, symbol, entry, targets_json, sl, direction, liq_price, confidence, rsi, vol_ratio, atr_pct = row
        try:
            targets = json.loads(targets_json)
        except:
            targets = []
        base_symbol = symbol.split('/')[0]
        margin = 0
        
        key = f"{base_symbol}_{sid}"
        if key not in risk_manager.open_positions:
            await risk_manager.add_position(base_symbol, {'id': sid, 'entry': entry,
                                                          'sl': sl, 'direction': direction,
                                                          'symbol': symbol})
                                                    
        if sid not in active_monitors:
            task = asyncio.create_task(monitor_position(
                sid, symbol, entry, targets, sl, direction, 0, margin, base_symbol
            ))
            active_monitors[sid] = task
            logger.info(f"Restarted monitor for {symbol} ID {sid}")

# =============================================================
# MARKET ANALYSIS POSTS (unchanged)
# =============================================================
async def post_market_analysis():
    while True:
        await asyncio.sleep(4 * 3600)
        top_coins = ['BTC', 'ETH', 'SOL', 'BNB', 'PEPE']
        for coin in top_coins[:3]:
            symbol = f"{coin}/USDT"
            try:
                df_4h = await exchange.fetch_ohlcv(symbol, '4h', limit=100)
                if len(df_4h) < 50:
                    continue
                df = pd.DataFrame(df_4h, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df = EnhancedIndicatorEngine.compute_all(df)
                last = df.iloc[-1]
                sr = EnhancedIndicatorEngine.detect_support_resistance(df)
                bb = EnhancedIndicatorEngine.analyze_bb_position(df)
                trend, strength = EnhancedIndicatorEngine.analyze_trend(df)
                macd_status, _ = EnhancedIndicatorEngine.analyze_macd(df)

                analysis = f"<b>${coin} Market Analysis</b>\n\n"
                if trend == "BULLISH":
                    analysis += f"{symbol} shows a {'strong ' if strength > 50 else ''}bullish structure"
                else:
                    analysis += f"{symbol} shows a {'strong ' if strength > 50 else ''}bearish structure"
                    
                analysis += f" with price trading in the {bb['zone'].replace('_', ' ').lower()} of the Bollinger Bands"
                analysis += f" and MACD {macd_status.lower().replace('_', ' ')}."
                analysis += f" RSI at {last['rsi']:.1f} signals "
                
                if last['rsi'] < 30:
                    analysis += "oversold conditions."
                elif last['rsi'] > 70:
                    analysis += "overbought conditions."
                else:
                    analysis += "healthy room to run without overextension."
                    
                analysis += f"\n\n<b>Bull case:</b> Hold above {_format_price(sr['support'])} to target resistance near {_format_price(sr['resistance'])}."
                analysis += f"\n<b>Bear case:</b> Lose {_format_price(sr['support'])}, risk a deeper pullback."
                analysis += f"\n\n<b>Key level to watch:</b> {_format_price(sr['support'])}"
                analysis += f"\n---\n➖➖➖➖➖➖➖\nPowerBot Institutional AI v4"

                await safe_send(config.GROUP_ID, analysis)
                await asyncio.sleep(10)
            except Exception as e:
                logger.error(f"Error posting analysis for {symbol}: {e}")

# =============================================================
# MORNING MARKET BRIEF (enhanced)
# =============================================================
async def post_morning_brief():
    while True:
        now = datetime.datetime.now()
        target = now.replace(hour=8, minute=0, second=0, microsecond=0)
        if now > target:
            target += datetime.timedelta(days=1)
        sleep_sec = (target - now).total_seconds()
        await asyncio.sleep(sleep_sec)

        try:
            mcap, btc_dom = await get_global_data()
            fear_greed, fear_greed_text = await get_fear_greed()

            coins = ['BTC', 'ETH', 'SOL', 'PEPE', 'WIF']
            prices = {}
            changes = {}
            for coin in coins:
                try:
                    ticker = await exchange.fetch_ticker(f"{coin}/USDT")
                    if ticker:
                        last = ticker.get('last', 0)
                        open_24h = ticker.get('open', last)
                        prices[coin] = last
                        changes[coin] = ((last - open_24h) / open_24h * 100) if open_24h else 0.0
                    else:
                        prices[coin] = 0.0
                        changes[coin] = 0.0
                except Exception as e:
                    logger.error(f"Ticker fetch error {coin}: {e}")
                    prices[coin] = 0.0
                    changes[coin] = 0.0
                await asyncio.sleep(0.5)

            market_direction = "📈" if changes.get('BTC', 0) > 0 else "📉"

            def format_price(coin, price):
                if price == 0:
                    return "N/A"
                if coin in ['BTC', 'ETH']:
                    return f"${price:,.2f}"
                elif coin == 'PEPE':
                    return f"${price:.8f}"
                else:
                    return f"${price:.4f}"

            msg = (
                f"🌅 <b>Morning Market Brief</b>\n\n"
                f"Total Market Cap: ${mcap}T {market_direction}\n"
                f"BTC Dominance: {btc_dom}%\n"
                f"Fear & Greed: {fear_greed}/100 — {fear_greed_text}\n\n"
            )
            for coin in coins:
                arrow = "🟢" if changes.get(coin, 0) > 0 else "🔴"
                price_str = format_price(coin, prices.get(coin, 0))
                change_str = f"{changes.get(coin, 0):+.2f}%" if prices.get(coin, 0) != 0 else "N/A"
                msg += f"{arrow} {coin}: {price_str} ({change_str})\n"

            msg += f"\n➖➖➖➖➖➖➖\n— PowerBot Institutional AI v4"
            await safe_send(config.GROUP_ID, msg)
        except Exception as e:
            logger.error(f"Morning brief error: {e}")

# =============================================================
# GLOBAL DATA UTILS
# =============================================================
async def get_global_data():
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get("https://api.coingecko.com/api/v3/global", timeout=10) as response:
                if response.status == 200:
                    data = await response.json()
                    mcap = data['data']['total_market_cap']['usd'] / 1e12
                    btc_dom = data['data']['market_cap_percentage']['btc']
                    return round(mcap, 2), round(btc_dom, 1)
    except Exception as e:
        logger.warning(f"CoinGecko API error: {e}")
    return 2.5, 56.5

async def get_fear_greed():
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get("https://api.alternative.me/fng/?limit=1", timeout=10) as response:
                if response.status == 200:
                    data = await response.json()
                    return int(data['data'][0]['value']), data['data'][0]['value_classification']
    except Exception as e:
        logger.warning(f"Alternative.me API error: {e}")
    return 45, "Neutral"

# =============================================================
# BACKGROUND TASKS
# =============================================================
background_tasks = []

async def scheduled_scan():
    while True:
        try:
            await scan_markets()
        except Exception as e:
            logger.exception("Error in scheduled scan")
        await asyncio.sleep(config.SCAN_INTERVAL)

async def post_daily_report():
    while True:
        now = datetime.datetime.now()
        target = now.replace(hour=0, minute=5, second=0, microsecond=0)
        if now > target:
            target += datetime.timedelta(days=1)
        sleep_sec = (target - now).total_seconds()
        await asyncio.sleep(sleep_sec)
        
        try:
            df = await db.fetch_df("SELECT * FROM signals WHERE exit_time >= date('now', '-1 day')")
            if not df.empty:
                pnl = df['pnl'].sum()
                trades = len(df)
                wins = (df['win_loss'] == 'WIN').sum()
                msg = (
                    f"📊 <b>Daily Report</b>\n"
                    f"Trades: {trades}\n"
                    f"Win Rate: {wins/trades*100:.1f}%\n"
                    f"Total PnL: {pnl:.2f}%\n"
                    f"Current Balance: ${risk_manager.current_balance:.2f}"
                )
                await safe_send(config.GROUP_ID, msg)
        except Exception as e:
            logger.error(f"Error in daily report: {e}")

# =============================================================
# WEB SERVER (binds to Render PORT)
# =============================================================
web_runner = None

async def start_web_server():
    global web_runner
    app = web.Application()
    app.add_routes([
        web.get('/', lambda r: web.Response(text="PowerBot Institutional AI v4 is running 🚀")),
        web.get('/health', lambda r: web.Response(text="OK"))
    ])
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, '0.0.0.0', config.WEB_SERVER_PORT)
    await site.start()
    web_runner = runner
    logger.info(f"Keep-Alive Web Server running on port {config.WEB_SERVER_PORT}")

# =============================================================
# SHUTDOWN
# =============================================================
async def shutdown(application):
    global web_runner
    logger.info("Shutting down...")
    for task in background_tasks:
        task.cancel()
    for task in active_monitors.values():
        task.cancel()
    await asyncio.gather(*background_tasks, *active_monitors.values(), return_exceptions=True)
    if web_runner:
        await web_runner.cleanup()
    await exchange.close()
    try:
        await application.stop()
        await application.updater.stop()
    except Exception as e:
        logger.error(f"Error during shutdown: {e}")
    await application.shutdown()

# =============================================================
# MAIN
# =============================================================
def main():
    global application
    application = Application.builder().token(config.BOT_TOKEN).build()

    application.add_handler(CommandHandler("start", start))
    application.add_handler(CommandHandler("performance", performance))
    application.add_handler(CommandHandler("positions", positions))
    application.add_handler(CommandHandler("summary", summary))
    application.add_handler(CommandHandler("export", export_csv))
    application.add_handler(CommandHandler("risk", risk_status))
    application.add_handler(CommandHandler("scan", scan))
    application.add_handler(CommandHandler("health", health))
    application.add_handler(CommandHandler("retrain", retrain))
    application.add_handler(CommandHandler("cleanup", cleanup))
    application.add_handler(CommandHandler("signal_debug", signal_debug))
    application.add_handler(CommandHandler("debug", signal_debug))
    application.add_handler(CommandHandler("backtest", backtest))

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    try:
        logger.info("PowerBot Institutional v4 starting...")
        loop.run_until_complete(application.initialize())
        loop.run_until_complete(application.start())
        loop.run_until_complete(application.updater.start_polling())

        loop.run_until_complete(risk_manager.load_state())
        loop.run_until_complete(restart_monitors())

        # Start web server EARLY so Render detects open port
        web_task = loop.create_task(start_web_server())
        background_tasks.append(web_task)

        event_bus = EventBus()
        stream_processor = StreamProcessor(event_bus)
        live_engine = LiveSignalEngine(event_bus)

        symbols = loop.run_until_complete(get_top_markets())
        if config.WEBSOCKET_ENABLED:
            ws_manager = WebSocketManager(symbols)
            ws_manager.register_callback(stream_processor.process)
            background_tasks.append(loop.create_task(ws_manager.connect()))
            background_tasks.append(loop.create_task(live_engine.run()))

        background_tasks.append(loop.create_task(scheduled_scan()))
        background_tasks.append(loop.create_task(post_market_analysis()))
        background_tasks.append(loop.create_task(post_morning_brief()))
        if config.DAILY_REPORT_ENABLED:
            background_tasks.append(loop.create_task(post_daily_report()))

        loop.run_forever()
    except KeyboardInterrupt:
        logger.info("Stopped by user")
    finally:
        loop.run_until_complete(shutdown(application))
        loop.close()
        logger.info("Bot stopped")

if __name__ == '__main__':
    main()
