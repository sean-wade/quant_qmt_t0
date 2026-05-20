from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd

from indicators.technical import TechnicalIndicators


SCORE_RULES = {
    "macd_golden_cross": 3,
    "macd_death_cross": -3,
    "macd_bottom_divergence": 5,
    "macd_top_divergence": -5,
    "kdj_golden_cross": 2,
    "kdj_golden_cross_oversold": 3,
    "kdj_death_cross": -2,
    "kdj_death_cross_overbought": -3,
    "kdj_oversold": 2,
    "kdj_overbought": -2,
    "boll_lower_bounce": 3,
    "boll_upper_rejection": -3,
    "vwap_cross_above": 2,
    "vwap_cross_below": -2,
    "volume_surge_up": 1,
    "volume_surge_down": -1,
}


LABEL_A_BUY = "\u0041\u7ea7\u4e70\u70b9"
LABEL_B_BUY = "\u0042\u7ea7\u4e70\u70b9"
LABEL_C_BUY = "\u0043\u7ea7\u4e70\u70b9"
LABEL_A_SELL = "\u0041\u7ea7\u5356\u70b9"
LABEL_B_SELL = "\u0042\u7ea7\u5356\u70b9"
LABEL_C_SELL = "\u0043\u7ea7\u5356\u70b9"


@dataclass
class SignalLevel:
    score: int
    label: str
    direction: str


def detect_cross(a: pd.Series, b: pd.Series) -> bool:
    return len(a) >= 2 and a.iloc[-2] <= b.iloc[-2] and a.iloc[-1] > b.iloc[-1]


def detect_cross_below(a: pd.Series, b: pd.Series) -> bool:
    return len(a) >= 2 and a.iloc[-2] >= b.iloc[-2] and a.iloc[-1] < b.iloc[-1]


def find_peaks_valleys(series: pd.Series, lookback: int = 20):
    s = series.values[-lookback:] if len(series) >= lookback else series.values
    peaks, valleys = [], []
    for i in range(1, len(s) - 1):
        idx = len(series) - len(s) + i
        if s[i] > s[i - 1] and s[i] > s[i + 1]:
            peaks.append((idx, s[i]))
        if s[i] < s[i - 1] and s[i] < s[i + 1]:
            valleys.append((idx, s[i]))
    return peaks, valleys


def detect_macd_divergence(close: pd.Series, dif: pd.Series) -> Tuple[bool, bool]:
    if len(close) < 20:
        return False, False
    close_peaks, close_valleys = find_peaks_valleys(close)
    dif_peaks, dif_valleys = find_peaks_valleys(dif)
    bottom = (
        len(close_valleys) >= 2
        and len(dif_valleys) >= 2
        and close_valleys[-1][1] < close_valleys[-2][1]
        and dif_valleys[-1][1] > dif_valleys[-2][1]
    )
    top = (
        len(close_peaks) >= 2
        and len(dif_peaks) >= 2
        and close_peaks[-1][1] > close_peaks[-2][1]
        and dif_peaks[-1][1] < dif_peaks[-2][1]
    )
    return bottom, top


def detect_boll_touch(close: pd.Series, upper: pd.Series, lower: pd.Series, lookback: int = 3) -> Tuple[bool, bool]:
    if len(close) < lookback + 1:
        return False, False
    lower_bounce = close.iloc[-lookback:-1].min() <= lower.iloc[-2] and close.iloc[-1] > lower.iloc[-1]
    upper_reject = close.iloc[-lookback:-1].max() >= upper.iloc[-2] and close.iloc[-1] < upper.iloc[-1]
    return lower_bounce, upper_reject


def detect_volume_surge(volume: pd.Series, close: pd.Series, ma_period: int = 20) -> Tuple[bool, bool]:
    if len(volume) < ma_period:
        return False, False
    vol_ma = volume.rolling(ma_period).mean()
    surge = volume.iloc[-1] > vol_ma.iloc[-1] * 1.5
    return surge and close.iloc[-1] > close.iloc[-2], surge and close.iloc[-1] < close.iloc[-2]


class T0SignalEngine:
    def __init__(self, cfg: Dict):
        self.cfg = cfg
        signals_cfg = cfg.get("signals", {})
        self.min_bars = int(signals_cfg.get("min_bars", 30))
        self.cooldown_bars = int(signals_cfg.get("cooldown_bars", 6))
        thresholds = signals_cfg.get("thresholds", {})
        self.thresholds = {
            "A": int(thresholds.get("A", 8)),
            "B": int(thresholds.get("B", 6)),
            "C": int(thresholds.get("C", 4)),
        }
        location_cfg = signals_cfg.get("location", {})
        self.location_enabled = bool(location_cfg.get("enabled", True))
        self.location_lookback = int(location_cfg.get("lookback", 20))
        self.location_near_atr = float(location_cfg.get("near_atr", 0.6))
        self.location_score_bonus = int(location_cfg.get("score_bonus", 2))
        self.a_max_atr = float(location_cfg.get("a_max_atr", 0.4))
        mtf_cfg = signals_cfg.get("mtf_filter", {})
        self.mtf_enabled = bool(mtf_cfg.get("enabled", True))
        self.mtf_base_period = str(mtf_cfg.get("base_period", "1m"))
        self.mtf_higher_period = str(mtf_cfg.get("higher_period", "5m"))
        self.mtf_mode = str(mtf_cfg.get("mode", "non_opposite"))
        self.mtf_min_bars = int(mtf_cfg.get("min_bars", 20))
        self.mtf_min_score = int(mtf_cfg.get("min_score", self.thresholds["C"]))

    def _ensure_features(self, df: pd.DataFrame) -> pd.DataFrame:
        return TechnicalIndicators.calculate_all(df, self.cfg)

    def _score_at(self, df: pd.DataFrame, i: int) -> Tuple[int, List[Tuple[str, int]]]:
        close = df["close"].iloc[: i + 1]
        volume = df["volume"].iloc[: i + 1]
        dif = df["DIF"].iloc[: i + 1]
        dea = df["DEA"].iloc[: i + 1]
        k = df["K"].iloc[: i + 1]
        d = df["D"].iloc[: i + 1]
        j = df["J"].iloc[: i + 1]
        upper = df["BB_UPPER"].iloc[: i + 1] if "BB_UPPER" in df.columns else None
        lower = df["BB_LOWER"].iloc[: i + 1] if "BB_LOWER" in df.columns else None
        vwap = df["VWAP"].iloc[: i + 1] if "VWAP" in df.columns else None

        score = 0
        details: List[Tuple[str, int]] = []

        if detect_cross(dif, dea):
            score += SCORE_RULES["macd_golden_cross"]
            details.append(("\u004d\u0041\u0043\u0044\u91d1\u53c9", SCORE_RULES["macd_golden_cross"]))
        elif detect_cross_below(dif, dea):
            score += SCORE_RULES["macd_death_cross"]
            details.append(("\u004d\u0041\u0043\u0044\u6b7b\u53c9", SCORE_RULES["macd_death_cross"]))

        bottom_div, top_div = detect_macd_divergence(close, dif)
        if bottom_div:
            score += SCORE_RULES["macd_bottom_divergence"]
            details.append(("\u004d\u0041\u0043\u0044\u5e95\u80cc\u79bb", SCORE_RULES["macd_bottom_divergence"]))
        if top_div:
            score += SCORE_RULES["macd_top_divergence"]
            details.append(("\u004d\u0041\u0043\u0044\u9876\u80cc\u79bb", SCORE_RULES["macd_top_divergence"]))

        if detect_cross(k, d):
            if k.iloc[-1] < 30:
                score += SCORE_RULES["kdj_golden_cross_oversold"]
                details.append(("\u004b\u0044\u004a\u4f4e\u4f4d\u91d1\u53c9", SCORE_RULES["kdj_golden_cross_oversold"]))
            else:
                score += SCORE_RULES["kdj_golden_cross"]
                details.append(("\u004b\u0044\u004a\u91d1\u53c9", SCORE_RULES["kdj_golden_cross"]))
        elif detect_cross_below(k, d):
            if k.iloc[-1] > 70:
                score += SCORE_RULES["kdj_death_cross_overbought"]
                details.append(("\u004b\u0044\u004a\u9ad8\u4f4d\u6b7b\u53c9", SCORE_RULES["kdj_death_cross_overbought"]))
            else:
                score += SCORE_RULES["kdj_death_cross"]
                details.append(("\u004b\u0044\u004a\u6b7b\u53c9", SCORE_RULES["kdj_death_cross"]))

        if j.iloc[-1] < 0 and j.iloc[-2] >= 0:
            score += SCORE_RULES["kdj_oversold"]
            details.append(("\u004b\u0044\u004a\u8d85\u5356", SCORE_RULES["kdj_oversold"]))
        if j.iloc[-1] > 100 and j.iloc[-2] <= 100:
            score += SCORE_RULES["kdj_overbought"]
            details.append(("\u004b\u0044\u004a\u8d85\u4e70", SCORE_RULES["kdj_overbought"]))

        if upper is not None and lower is not None:
            lower_bounce, upper_reject = detect_boll_touch(close, upper, lower)
            if lower_bounce:
                score += SCORE_RULES["boll_lower_bounce"]
                details.append(("\u5e03\u6797\u4e0b\u8f68\u53cd\u5f39", SCORE_RULES["boll_lower_bounce"]))
            if upper_reject:
                score += SCORE_RULES["boll_upper_rejection"]
                details.append(("\u5e03\u6797\u4e0a\u8f68\u56de\u843d", SCORE_RULES["boll_upper_rejection"]))

        if vwap is not None:
            if detect_cross(close, vwap):
                score += SCORE_RULES["vwap_cross_above"]
                details.append(("\u4e0a\u7a7f\u0056\u0057\u0041\u0050", SCORE_RULES["vwap_cross_above"]))
            elif detect_cross_below(close, vwap):
                score += SCORE_RULES["vwap_cross_below"]
                details.append(("\u4e0b\u7a7f\u0056\u0057\u0041\u0050", SCORE_RULES["vwap_cross_below"]))

        up, down = detect_volume_surge(volume, close)
        if up:
            score += SCORE_RULES["volume_surge_up"]
            details.append(("\u653e\u91cf\u4e0a\u884c", SCORE_RULES["volume_surge_up"]))
        if down:
            score += SCORE_RULES["volume_surge_down"]
            details.append(("\u653e\u91cf\u4e0b\u884c", SCORE_RULES["volume_surge_down"]))

        if self.location_enabled:
            location_score, location_details = self._score_location(df, i)
            score += location_score
            details.extend(location_details)

        return score, details

    def _score_location(self, df: pd.DataFrame, i: int) -> Tuple[int, List[Tuple[str, int]]]:
        if "ATR" not in df.columns:
            return 0, []
        atr = df["ATR"].iloc[i]
        if pd.isna(atr) or atr <= 0:
            return 0, []
        start = max(0, i - self.location_lookback + 1)
        window = df.iloc[start : i + 1]
        if window.empty:
            return 0, []
        close = float(df["close"].iloc[i])
        recent_low = float(window["low"].min())
        recent_high = float(window["high"].max())
        dist_low_atr = (close - recent_low) / float(atr)
        dist_high_atr = (recent_high - close) / float(atr)
        score = 0
        details: List[Tuple[str, int]] = []
        if dist_low_atr <= self.location_near_atr:
            score += self.location_score_bonus
            details.append(("\u8d34\u8fd1\u5c40\u90e8\u4f4e\u70b9", self.location_score_bonus))
        if dist_high_atr <= self.location_near_atr:
            score -= self.location_score_bonus
            details.append(("\u8d34\u8fd1\u5c40\u90e8\u9ad8\u70b9", -self.location_score_bonus))
        return score, details

    def _resolve_level(self, score: int) -> Optional[SignalLevel]:
        if score >= self.thresholds["A"]:
            return SignalLevel(score=score, label=LABEL_A_BUY, direction="buy")
        if score >= self.thresholds["B"]:
            return SignalLevel(score=score, label=LABEL_B_BUY, direction="buy")
        if score >= self.thresholds["C"]:
            return SignalLevel(score=score, label=LABEL_C_BUY, direction="buy")
        if score <= -self.thresholds["A"]:
            return SignalLevel(score=score, label=LABEL_A_SELL, direction="sell")
        if score <= -self.thresholds["B"]:
            return SignalLevel(score=score, label=LABEL_B_SELL, direction="sell")
        if score <= -self.thresholds["C"]:
            return SignalLevel(score=score, label=LABEL_C_SELL, direction="sell")
        return None

    def _a_position_ok(self, df: pd.DataFrame, i: int, level: Optional[SignalLevel]) -> bool:
        if level is None or level.label[0] != "A" or "ATR" not in df.columns:
            return True
        atr = df["ATR"].iloc[i]
        if pd.isna(atr) or atr <= 0:
            return False
        start = max(0, i - self.location_lookback + 1)
        window = df.iloc[start : i + 1]
        if window.empty:
            return False
        close = float(df["close"].iloc[i])
        if level.direction == "buy":
            recent_low = float(window["low"].min())
            return (close - recent_low) / float(atr) <= self.a_max_atr
        recent_high = float(window["high"].max())
        return (recent_high - close) / float(atr) <= self.a_max_atr

    def _resample_to_period(self, df: pd.DataFrame, period: str) -> pd.DataFrame:
        if period == "5m":
            rule = "5min"
        else:
            raise ValueError(f"unsupported higher period: {period}")
        agg = {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
        if "amount" in df.columns:
            agg["amount"] = "sum"
        higher_df = df.resample(rule, label="right", closed="right").agg(agg)
        higher_df = higher_df.dropna(subset=["open", "high", "low", "close"])
        return higher_df

    def _build_higher_context(self, df: pd.DataFrame, period: str):
        if not self.mtf_enabled or period != self.mtf_base_period:
            return None
        base_cols = ["open", "high", "low", "close", "volume"]
        if "amount" in df.columns:
            base_cols.append("amount")
        higher_raw = self._resample_to_period(df[base_cols].copy(), self.mtf_higher_period)
        if len(higher_raw) < self.mtf_min_bars:
            return None
        higher_df = self._ensure_features(higher_raw)
        higher_scores: List[int] = []
        for idx in range(len(higher_df)):
            score, _ = self._score_at(higher_df, idx)
            higher_scores.append(score)
        return {"df": higher_df, "scores": higher_scores}

    def _passes_mtf_filter(self, ts, level: Optional[SignalLevel], higher_context) -> bool:
        if level is None or level.label[0] != "A":
            return True
        if higher_context is None:
            return False
        higher_df = higher_context["df"]
        if higher_df.empty:
            return False
        pos = higher_df.index.searchsorted(ts, side="right") - 1
        if pos < 0:
            return False
        higher_score = higher_context["scores"][pos]
        if self.mtf_mode == "non_opposite":
            if level.direction == "buy":
                return higher_score > -self.mtf_min_score
            return higher_score < self.mtf_min_score
        if level.direction == "buy":
            return higher_score >= self.mtf_min_score
        return higher_score <= -self.mtf_min_score

    def _apply_level_filters(
        self,
        df: pd.DataFrame,
        i: int,
        details: List[Tuple[str, int]],
        level: Optional[SignalLevel],
        period: str,
        higher_context,
    ) -> Optional[SignalLevel]:
        if level is None:
            return None
        if level.label[0] == "A" and not self._a_position_ok(df, i, level):
            details.append(("\u672a\u8d34\u8fd1\u5c40\u90e8\u6781\u503c\uff0c\u0041\u7ea7\u964d\u4e3a\u0042\u7ea7", 0))
            fallback_score = self.thresholds["B"] if level.direction == "buy" else -self.thresholds["B"]
            level = self._resolve_level(fallback_score)
        if level is not None and level.label[0] == "A" and not self._passes_mtf_filter(df.index[i], level, higher_context):
            details.append(("\u0035\u5206\u949f\u672a\u786e\u8ba4\uff0c\u0041\u7ea7\u964d\u4e3a\u0042\u7ea7", 0))
            fallback_score = self.thresholds["B"] if level.direction == "buy" else -self.thresholds["B"]
            level = self._resolve_level(fallback_score)
        return level

    def _format_detail_text(self, name: str, pts: int) -> str:
        if pts > 0:
            return f"{name}+{pts}"
        if pts < 0:
            return f"{name}{pts}"
        return name

    def _build_signal(
        self,
        df: pd.DataFrame,
        i: int,
        score: int,
        details: List[Tuple[str, int]],
        level: Optional[SignalLevel],
    ) -> Dict:
        row = df.iloc[i]
        ts = df.index[i]
        reason = "\uff1b".join([self._format_detail_text(name, pts) for name, pts in details]) if details else "\u65e0\u660e\u663e\u5171\u632f"
        score_details = [
            {
                "name": name,
                "points": pts,
                "text": self._format_detail_text(name, pts),
            }
            for name, pts in details
        ]
        if level is None:
            return {
                "timestamp": ts.isoformat(),
                "price": float(row["close"]),
                "side": "HOLD",
                "level": None,
                "label": None,
                "score": score,
                "reason": reason,
                "score_details": score_details,
                "action": "HOLD",
            }
        return {
            "timestamp": ts.isoformat(),
            "price": float(row["close"]),
            "side": "BUY" if level.direction == "buy" else "SELL",
            "level": level.label[0],
            "label": level.label,
            "score": score,
            "reason": reason,
            "score_details": score_details,
            "action": level.direction.upper(),
        }

    def latest_signal(self, df: pd.DataFrame, period: str = "5m") -> Dict:
        df = self._ensure_features(df.copy())
        if len(df) < self.min_bars:
            return {"action": "HOLD", "score": 0, "level": None, "reason": "\u6570\u636e\u4e0d\u8db3"}
        higher_context = self._build_higher_context(df, period)
        score, details = self._score_at(df, len(df) - 1)
        level = self._resolve_level(score)
        level = self._apply_level_filters(df, len(df) - 1, details, level, period, higher_context)
        return self._build_signal(df, len(df) - 1, score, details, level)

    def generate_signals(self, df: pd.DataFrame, period: str = "5m") -> List[Dict]:
        df = self._ensure_features(df.copy())
        if len(df) < self.min_bars:
            return []
        higher_context = self._build_higher_context(df, period)
        signals: List[Dict] = []
        last_emit = {"BUY": -10**9, "SELL": -10**9}
        for i in range(self.min_bars - 1, len(df)):
            score, details = self._score_at(df, i)
            level = self._resolve_level(score)
            level = self._apply_level_filters(df, i, details, level, period, higher_context)
            if level is None:
                continue
            side = "BUY" if level.direction == "buy" else "SELL"
            if i - last_emit[side] < self.cooldown_bars:
                continue
            signals.append(self._build_signal(df, i, score, details, level))
            last_emit[side] = i
        return signals
