from pathlib import Path
import os

import yaml
from dotenv import load_dotenv


class Config:
    def __init__(self):
        self.root_dir = Path(__file__).resolve().parent.parent
        load_dotenv(self.root_dir / 'config' / '.env')

        with open(self.root_dir / 'config' / 'app.yaml', 'r', encoding='utf-8') as f:
            self.yaml_config = yaml.safe_load(f) or {}

        self.app_port = int(os.getenv('APP_PORT', self.yaml_config.get('app', {}).get('port', 50001)))
        self.log_level = os.getenv('LOG_LEVEL', self.yaml_config.get('app', {}).get('log_level', 'INFO')).upper()

        monitor = self.yaml_config.get('monitor', {})
        self.default_period = os.getenv('DEFAULT_PERIOD', monitor.get('default_period', '5m'))
        self.periods = monitor.get('periods', ['1m', '5m'])
        self.refresh_seconds = int(os.getenv('REFRESH_SECONDS', monitor.get('refresh_seconds', 60)))
        self.cache_ttl_seconds = int(os.getenv('CACHE_TTL_SECONDS', monitor.get('cache_ttl_seconds', 50)))
        self.default_watchlist = monitor.get('default_watchlist', [])

        signals = self.yaml_config.get('signals', {})
        thresholds = signals.get('thresholds', {})
        self.signal_thresholds = {
            'A': int(thresholds.get('A', 8)),
            'B': int(thresholds.get('B', 6)),
            'C': int(thresholds.get('C', 4)),
        }
        self.cooldown_bars = int(signals.get('cooldown_bars', 6))
        self.min_bars = int(signals.get('min_bars', 30))
        self.notify_levels = set(signals.get('notify_levels', ['A', 'B']))

        indicators = self.yaml_config.get('indicators', {})
        self.kdj = indicators.get('kdj', {'n': 9, 'k': 3, 'd': 3})
        self.macd = indicators.get('macd', {'fast': 12, 'slow': 26, 'signal': 9})
        self.rsi = indicators.get('rsi', {'period': 14})

        visual = self.yaml_config.get('visual', {})
        self.ma = visual.get('ma', [5, 10, 20, 60])
        self.vwap = visual.get('vwap', {'lookback': 20})
        self.boll = visual.get('boll', {'n': 20, 'k': 2.0, 'squeeze_pctl': 0.1})
        self.atr = visual.get('atr', {'n': 14})
        self.orb = visual.get('orb', {'window': 15, 'vol_factor': 1.5})
        self.kstrength = visual.get('kstrength', {'cs_threshold': 0.7, 'body_threshold': 0.6})

        notification = self.yaml_config.get('notifications', {})
        self.notification_levels = set(notification.get('levels', ['A', 'B']))
        self.notification_cooldown_minutes = int(notification.get('cooldown_minutes', 5))


config = Config()
