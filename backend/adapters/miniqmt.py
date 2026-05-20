from datetime import datetime
from threading import Lock
from typing import Dict, Optional

import pandas as pd
from xtquant import xtdata


class MiniQmtAdapter:
    def __init__(self):
        self._lock = Lock()
        self._subscribed = set()
        self._history_loaded = set()
        self._history_lock = Lock()

    @staticmethod
    def _to_cn_datetime(series_or_index):
        ts = pd.to_datetime(series_or_index, unit='ms', utc=True, errors='coerce')
        if isinstance(ts, pd.Series):
            return ts.dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
        return ts.tz_convert('Asia/Shanghai').tz_localize(None)

    def ensure_history(self, symbol: str, period: str):
        key = (symbol, period)
        with self._history_lock:
            if key in self._history_loaded:
                return
            xtdata.download_history_data(symbol, period=period, incrementally=True)
            self._history_loaded.add(key)

    def ensure_subscription(self, symbol: str, period: str):
        key = (symbol, period)
        with self._lock:
            if key in self._subscribed:
                return
            try:
                xtdata.subscribe_quote(symbol, period=period, count=-1)
            finally:
                self._subscribed.add(key)

    def get_instrument_name(self, symbol: str) -> str:
        info = xtdata.get_instrument_detail(symbol) or {}
        return info.get('InstrumentName', symbol)

    def fetch_previous_close(self, symbol: str, date: Optional[str] = None) -> float:
        self.ensure_history(symbol, '1d')
        raw = xtdata.get_market_data_ex([], [symbol], period='1d', count=-1, fill_data=True)
        if symbol not in raw or raw[symbol] is None or raw[symbol].empty:
            return 0.0

        df = raw[symbol].copy()
        if 'time' in df.columns:
            df['time'] = self._to_cn_datetime(df['time'])
            df = df.set_index('time')
        elif not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        df = df.sort_index()
        if 'close' not in df.columns:
            return 0.0

        if date:
            target = pd.Timestamp(date).normalize()
            prev_df = df[df.index.normalize() < target]
            if prev_df.empty:
                return 0.0
            return float(prev_df['close'].iloc[-1] or 0)

        if len(df) >= 2:
            return float(df['close'].iloc[-2] or 0)
        if len(df) == 1:
            return float(df['close'].iloc[-1] or 0)
        return 0.0

    def fetch_bars(self, symbol: str, period: str = '5m', date: Optional[str] = None, include_realtime: bool = True) -> Dict:
        self.ensure_history(symbol, period)
        if include_realtime and date is None:
            self.ensure_subscription(symbol, period)

        raw = xtdata.get_market_data_ex([], [symbol], period=period, count=-1, fill_data=True)
        if symbol not in raw or raw[symbol] is None or raw[symbol].empty:
            return {'symbol': symbol, 'period': period, 'final_df': pd.DataFrame(), 'had_cache': False, 'added_new': 0, 'count': 0}

        df = raw[symbol].copy()
        if 'time' in df.columns:
            df['time'] = self._to_cn_datetime(df['time'])
            df = df.set_index('time')
        elif not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        if date:
            target = pd.Timestamp(date).normalize()
            df = df[df.index.normalize() == target].copy()
        elif period.endswith('m') or period.endswith('h'):
            latest_day = df.index.normalize().max()
            df = df[df.index.normalize() == latest_day].copy()

        keep = [c for c in ['open', 'high', 'low', 'close', 'volume', 'amount'] if c in df.columns]
        df = df[keep].copy()
        if 'amount' not in df.columns:
            df['amount'] = df['close'] * df['volume']
        df = df.sort_index()
        return {'symbol': symbol, 'period': period, 'final_df': df, 'had_cache': True, 'added_new': 0, 'count': len(df)}

    def fetch_realtime_snapshot(self, symbol: str) -> Dict:
        tick = xtdata.get_full_tick([symbol]) or {}
        data = tick.get(symbol, {})
        if not data:
            return {}
        pre_close = (
            data.get('lastClose')
            or data.get('preClose')
            or data.get('lastclose')
            or data.get('preclose')
            or 0
        )
        return {
            'symbol': symbol,
            'name': self.get_instrument_name(symbol),
            'last_price': float(data.get('lastPrice', data.get('price', 0)) or 0),
            'pre_close': float(pre_close or 0),
            'open': float(data.get('open', 0) or 0),
            'high': float(data.get('high', 0) or 0),
            'low': float(data.get('low', 0) or 0),
            'volume': float(data.get('volume', 0) or 0),
            'amount': float(data.get('amount', 0) or 0),
            'bid': float(data.get('bidPrice1', 0) or 0),
            'ask': float(data.get('askPrice1', 0) or 0),
            'time': datetime.now().isoformat(),
        }


miniqmt_adapter = MiniQmtAdapter()

