#!/usr/bin/env python3
"""
Prepare training data for Helformer model.
Run this after you have enough signals with exit_price.
"""

import asyncio
import pandas as pd
import numpy as np
from bot import db, exchange, config  # assuming bot.py is in same directory

async def prepare_helformer_data():
    print("Fetching signals with exit_price...")
    signals = await db.fetch_df("SELECT id, symbol, timestamp, entry, exit_price FROM signals WHERE exit_price IS NOT NULL")
    if len(signals) < 50:
        print(f"Not enough signals: {len(signals)}. Need at least 50.")
        return

    sequences = []
    labels_dir = []   # 0 for SHORT, 1 for LONG
    labels_conf = []  # confidence (0-1) based on return

    for idx, row in signals.iterrows():
        symbol = row['symbol']
        entry_time = pd.to_datetime(row['timestamp'])
        # Fetch OHLCV data before entry (limit = LOOKBACK_WINDOW)
        ohlcv = await exchange.fetch_ohlcv(symbol, config.TIMEFRAME, limit=config.LOOKBACK_WINDOW)
        if len(ohlcv) < 100:
            print(f"Not enough OHLCV for {symbol}, skipping.")
            continue

        df = pd.DataFrame(ohlcv, columns=['timestamp','open','high','low','close','volume'])
        # Use last 100 candles before entry (assuming they are in chronological order)
        recent = df[['open','high','low','close','volume']].values[-100:]

        # Normalize each feature independently
        mean = recent.mean(axis=0, keepdims=True)
        std = recent.std(axis=0, keepdims=True) + 1e-8
        recent_norm = (recent - mean) / std

        sequences.append(recent_norm)

        # Compute label from exit_price
        entry_price = row['entry']
        exit_price = row['exit_price']
        ret = (exit_price - entry_price) / entry_price
        direction = 1 if ret > 0 else 0
        # Map return to confidence (e.g., cap at 1.0)
        confidence = min(abs(ret) * 10, 1.0)  # adjust multiplier as needed
        labels_dir.append(direction)
        labels_conf.append(confidence)

    if len(sequences) == 0:
        print("No sequences generated.")
        return

    # Save to numpy files
    np.save("models/helformer_X.npy", np.array(sequences, dtype=np.float32))
    np.save("models/helformer_y_dir.npy", np.array(labels_dir, dtype=np.int64))
    np.save("models/helformer_y_conf.npy", np.array(labels_conf, dtype=np.float32))
    print(f"Saved {len(sequences)} sequences to models/helformer_*.npy")

if __name__ == "__main__":
    asyncio.run(prepare_helformer_data())