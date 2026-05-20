import numpy as np
import pandas as pd


class TechnicalIndicators:
    @staticmethod
    def calculate_kdj(df: pd.DataFrame, n: int = 9, k: int = 3, d: int = 3) -> pd.DataFrame:
        low_n = df['low'].rolling(n, min_periods=1).min()
        high_n = df['high'].rolling(n, min_periods=1).max()
        rsv = ((df['close'] - low_n) / (high_n - low_n).replace(0, np.nan) * 100).fillna(50)
        df['K'] = rsv.ewm(alpha=1 / k, adjust=False).mean()
        df['D'] = df['K'].ewm(alpha=1 / d, adjust=False).mean()
        df['J'] = 3 * df['K'] - 2 * df['D']
        return df

    @staticmethod
    def calculate_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
        ema_fast = df['close'].ewm(span=fast, adjust=False).mean()
        ema_slow = df['close'].ewm(span=slow, adjust=False).mean()
        df['DIF'] = ema_fast - ema_slow
        df['DEA'] = df['DIF'].ewm(span=signal, adjust=False).mean()
        df['MACD'] = (df['DIF'] - df['DEA']) * 2
        return df

    @staticmethod
    def calculate_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
        delta = df['close'].diff()
        gain = delta.where(delta > 0, 0).rolling(period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(period).mean()
        rs = gain / loss.replace(0, np.nan)
        df['RSI'] = (100 - (100 / (1 + rs))).fillna(50)
        return df

    @staticmethod
    def calculate_volume_ratio(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
        df['vol_ma'] = df['volume'].rolling(lookback, min_periods=1).mean()
        df['vol_ratio'] = (df['volume'] / df['vol_ma'].replace(0, np.nan)).fillna(1.0)
        return df

    @staticmethod
    def calculate_vwap_metrics(df: pd.DataFrame, lookback: int = 20) -> pd.DataFrame:
        pv = (df['close'] * df['volume']).cumsum()
        cv = df['volume'].cumsum().replace(0, np.nan)
        df['VWAP'] = (pv / cv).fillna(df['close']).round(6)
        df['VWAP_DEV'] = (df['close'] - df['VWAP']).round(6)
        df['VWAP_SLOPE'] = df['VWAP'].diff().fillna(0).round(6)
        std = df['VWAP_DEV'].rolling(lookback, min_periods=max(5, min(lookback, 10))).std(ddof=0)
        mean = df['VWAP_DEV'].rolling(lookback, min_periods=max(5, min(lookback, 10))).mean()
        df['VWAP_Z'] = ((df['VWAP_DEV'] - mean) / std.replace(0, np.nan)).replace([np.inf, -np.inf], 0).fillna(0).round(4)
        return df

    @staticmethod
    def calculate_bollinger(df: pd.DataFrame, n: int = 20, k: float = 2.0, squeeze_pctl: float = 0.1) -> pd.DataFrame:
        ma = df['close'].rolling(n, min_periods=max(5, min(n, 10))).mean()
        sd = df['close'].rolling(n, min_periods=max(5, min(n, 10))).std(ddof=0)
        upper = ma + k * sd
        lower = ma - k * sd
        width = (upper - lower) / ma.replace(0, np.nan)
        q = width.rolling(n, min_periods=max(5, min(n, 10))).quantile(squeeze_pctl)
        df['BB_MA'] = ma.round(6)
        df['BB_UPPER'] = upper.round(6)
        df['BB_LOWER'] = lower.round(6)
        df['BB_WIDTH'] = width.replace([np.inf, -np.inf], np.nan).fillna(0).round(6)
        df['BB_SQUEEZE'] = (df['BB_WIDTH'] <= q).fillna(False)
        return df

    @staticmethod
    def calculate_atr(df: pd.DataFrame, n: int = 14) -> pd.DataFrame:
        prev_close = df['close'].shift(1)
        tr = pd.concat([(df['high'] - df['low']).abs(), (df['high'] - prev_close).abs(), (df['low'] - prev_close).abs()], axis=1).max(axis=1)
        df['ATR'] = tr.ewm(alpha=1 / n, adjust=False).mean().round(6)
        return df

    @staticmethod
    def calculate_orb_flags(df: pd.DataFrame, window: int = 15, vol_factor: float = 1.5) -> pd.DataFrame:
        open_slice = df.iloc[:max(1, window)]
        high = float(open_slice['high'].max()) if not open_slice.empty else np.nan
        low = float(open_slice['low'].min()) if not open_slice.empty else np.nan
        vol_med = float(open_slice['volume'].median()) if not open_slice.empty else 0
        df['ORB_HIGH'] = high
        df['ORB_LOW'] = low
        df['ORB_BREAK_UP'] = (df['close'] > high) & (df['volume'] > max(vol_med, 1e-9) * vol_factor)
        df['ORB_BREAK_DOWN'] = (df['close'] < low) & (df['volume'] > max(vol_med, 1e-9) * vol_factor)
        return df

    @staticmethod
    def calculate_kline_strength(df: pd.DataFrame, cs_threshold: float = 0.7, body_threshold: float = 0.6) -> pd.DataFrame:
        rng = (df['high'] - df['low']).replace(0, np.nan)
        body = (df['close'] - df['open']).abs()
        df['K_CLOSE_STRENGTH'] = ((df['close'] - df['low']) / rng).clip(0, 1).fillna(0).round(4)
        df['K_BODY_RATIO'] = (body / rng).clip(0, 1).fillna(0).round(4)
        df['K_BULL_STRONG'] = (df['K_CLOSE_STRENGTH'] > cs_threshold) & (df['K_BODY_RATIO'] > body_threshold) & (df['close'] >= df['open'])
        df['K_BEAR_STRONG'] = (df['K_CLOSE_STRENGTH'] < (1 - cs_threshold)) & (df['K_BODY_RATIO'] > body_threshold) & (df['close'] < df['open'])
        return df

    @staticmethod
    def calculate_all(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
        if df.empty:
            return df
        df = df.copy()
        kdj = cfg.get('indicators', {}).get('kdj', {})
        macd = cfg.get('indicators', {}).get('macd', {})
        rsi = cfg.get('indicators', {}).get('rsi', {})
        vol = cfg.get('volume', {})
        vis = cfg.get('visual', {})
        df = TechnicalIndicators.calculate_kdj(df, n=int(kdj.get('n', 9)), k=int(kdj.get('k', 3)), d=int(kdj.get('d', 3)))
        df = TechnicalIndicators.calculate_macd(df, fast=int(macd.get('fast', 12)), slow=int(macd.get('slow', 26)), signal=int(macd.get('signal', 9)))
        df = TechnicalIndicators.calculate_rsi(df, period=int(rsi.get('period', 14)))
        df = TechnicalIndicators.calculate_volume_ratio(df, lookback=int(vol.get('lookback', 20)))
        vwap_cfg = vis.get('vwap', {})
        df = TechnicalIndicators.calculate_vwap_metrics(df, lookback=int(vwap_cfg.get('lookback', 20)))
        if vis.get('boll', {}).get('enabled', True):
            boll = vis.get('boll', {})
            df = TechnicalIndicators.calculate_bollinger(df, n=int(boll.get('n', 20)), k=float(boll.get('k', 2.0)), squeeze_pctl=float(boll.get('squeeze_pctl', 0.1)))
        if vis.get('atr', {}).get('enabled', True):
            df = TechnicalIndicators.calculate_atr(df, n=int(vis.get('atr', {}).get('n', 14)))
        if vis.get('orb', {}).get('enabled', True):
            orb = vis.get('orb', {})
            df = TechnicalIndicators.calculate_orb_flags(df, window=int(orb.get('window', 15)), vol_factor=float(orb.get('vol_factor', 1.5)))
        if vis.get('kstrength', {}).get('enabled', True):
            ks = vis.get('kstrength', {})
            df = TechnicalIndicators.calculate_kline_strength(df, cs_threshold=float(ks.get('cs_threshold', 0.7)), body_threshold=float(ks.get('body_threshold', 0.6)))
        return df
