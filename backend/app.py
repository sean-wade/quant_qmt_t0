import asyncio
from datetime import datetime, time, timedelta
from pathlib import Path
from threading import Lock
from typing import Dict, Optional
import sys

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger

from adapters.miniqmt import miniqmt_adapter
from config import config
from indicators.technical import TechnicalIndicators
from notifications import notification_manager
from signals.engine import T0SignalEngine


app = FastAPI(title='MiniQMT T0 Dashboard', version='0.1.0')

try:
    logger.remove()
except Exception:
    pass
logger.add(sys.stderr, level=config.log_level)

app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*'],
)

frontend_dir = Path(__file__).resolve().parent.parent / 'frontend'
if frontend_dir.exists():
    app.mount('/static', StaticFiles(directory=str(frontend_dir)), name='static')


@app.middleware('http')
async def log_requests(request, call_next):
    start = datetime.now()
    try:
        response = await call_next(request)
        cost = (datetime.now() - start).total_seconds() * 1000
        logger.info(f'{request.method} {request.url.path} {response.status_code} {cost:.1f}ms')
        return response
    except Exception as exc:
        cost = (datetime.now() - start).total_seconds() * 1000
        logger.exception(f'{request.method} {request.url.path} failed after {cost:.1f}ms: {exc}')
        raise

signal_engine = T0SignalEngine(config.yaml_config)
watchlist_storage = set(config.default_watchlist)
snapshot_cache: Dict[str, Dict] = {}
overview_cache: Dict[str, Dict] = {}
last_notified: Dict[str, str] = {}
cache_lock = Lock()
background_task_running = False


def _normalize_symbol(symbol: str) -> str:
    symbol = (symbol or '').strip().upper()
    if symbol.endswith(('.SH', '.SZ', '.BJ')):
        return symbol
    if symbol.isdigit() and len(symbol) == 6:
        if symbol.startswith(('8', '4')):
            return f'{symbol}.BJ'
        if symbol.startswith(('5', '6', '9')):
            return f'{symbol}.SH'
        return f'{symbol}.SZ'
    return symbol


def _cache_key(symbol: str, period: str, date: Optional[str]) -> str:
    return f'{symbol}|{period}|{date or "realtime"}'


def _period_minutes(period: str) -> int:
    mapping = {'1m': 1, '5m': 5, '15m': 15, '30m': 30, '1h': 60, '1d': 240}
    return mapping.get(period, 5)


def is_market_open() -> bool:
    now = datetime.now()
    if now.weekday() >= 5:
        return False
    current = now.time()
    return (time(9, 30) <= current <= time(11, 30)) or (time(13, 0) <= current <= time(15, 0))


def _safe_float(value, digits=4):
    try:
        if value is None or pd.isna(value):
            return 0.0
        return round(float(value), digits)
    except Exception:
        return 0.0


def _maybe_float(value, digits=4):
    try:
        if value is None or pd.isna(value):
            return None
        return round(float(value), digits)
    except Exception:
        return None


def _bars_payload(df: pd.DataFrame):
    bars = []
    for idx, row in df.iterrows():
        bars.append({
            'ts': idx.isoformat(),
            'open': _safe_float(row.get('open'), 3),
            'high': _safe_float(row.get('high'), 3),
            'low': _safe_float(row.get('low'), 3),
            'close': _safe_float(row.get('close'), 3),
            'volume': _safe_float(row.get('volume'), 0),
            'amount': _safe_float(row.get('amount'), 2),
        })
    return bars


def _indicators_payload(df: pd.DataFrame):
    items = []
    for idx, row in df.iterrows():
        items.append({
            'ts': idx.isoformat(),
            'K': _safe_float(row.get('K'), 2),
            'D': _safe_float(row.get('D'), 2),
            'J': _safe_float(row.get('J'), 2),
            'DIF': _safe_float(row.get('DIF'), 4),
            'DEA': _safe_float(row.get('DEA'), 4),
            'MACD': _safe_float(row.get('MACD'), 4),
            'RSI': _safe_float(row.get('RSI'), 2),
            'vol_ratio': _safe_float(row.get('vol_ratio'), 2),
            'VWAP': _maybe_float(row.get('VWAP'), 3),
            'VWAP_Z': _maybe_float(row.get('VWAP_Z'), 3),
            'BB_UPPER': _maybe_float(row.get('BB_UPPER'), 3),
            'BB_LOWER': _maybe_float(row.get('BB_LOWER'), 3),
            'ATR': _maybe_float(row.get('ATR'), 3),
            'K_CLOSE_STRENGTH': _maybe_float(row.get('K_CLOSE_STRENGTH'), 3),
            'K_BODY_RATIO': _maybe_float(row.get('K_BODY_RATIO'), 3),
            'ORB_HIGH': _maybe_float(row.get('ORB_HIGH'), 3),
            'ORB_LOW': _maybe_float(row.get('ORB_LOW'), 3),
            'ORB_BREAK_UP': bool(row.get('ORB_BREAK_UP', False)),
            'ORB_BREAK_DOWN': bool(row.get('ORB_BREAK_DOWN', False)),
        })
    return items

def _summary_payload(snapshot: Dict) -> Dict:
    bars = snapshot.get('bars', [])
    latest = snapshot.get('latest_signal', {})
    indicators = snapshot.get('indicators', [])
    realtime = snapshot.get('realtime', {}) or {}
    last_price = realtime.get('last_price') or (bars[-1]['close'] if bars else 0)
    previous_close = realtime.get('pre_close') or snapshot.get('previous_close') or 0
    change_pct = ((last_price / previous_close - 1) * 100) if previous_close else 0
    day_high = max([bar.get('high', 0) for bar in bars], default=0) if bars else 0
    day_low = min([bar.get('low', 0) for bar in bars], default=0) if bars else 0
    latest_ind = indicators[-1] if indicators else {}
    return {
        'symbol': snapshot.get('symbol'),
        'name': snapshot.get('name'),
        'last_price': round(last_price, 3),
        'previous_close': round(previous_close, 3) if previous_close else 0,
        'change_pct': round(change_pct, 2),
        'day_high': round(day_high, 3),
        'day_low': round(day_low, 3),
        'score': latest.get('score', 0),
        'action': latest.get('action', 'HOLD'),
        'level': latest.get('level'),
        'label': latest.get('label'),
        'reason': latest.get('reason', ''),
        'timestamp': latest.get('timestamp'),
        'K': latest_ind.get('K', 0),
        'D': latest_ind.get('D', 0),
        'J': latest_ind.get('J', 0),
        'DIF': latest_ind.get('DIF', 0),
        'DEA': latest_ind.get('DEA', 0),
        'MACD': latest_ind.get('MACD', 0),
        'RSI': latest_ind.get('RSI', 0),
        'VWAP': latest_ind.get('VWAP', 0),
        'VWAP_Z': latest_ind.get('VWAP_Z', 0),
        'vol_ratio': latest_ind.get('vol_ratio', 0),
    }


def _build_snapshot_sync(symbol: str, period: str, date: Optional[str], include_realtime: bool = True) -> Dict:
    symbol = _normalize_symbol(symbol)
    fetch_result = miniqmt_adapter.fetch_bars(symbol, period=period, date=date, include_realtime=include_realtime)
    df = fetch_result['final_df']
    name = miniqmt_adapter.get_instrument_name(symbol)
    if df.empty:
        return {
            'symbol': symbol,
            'name': name,
            'period': period,
            'date': date or datetime.now().strftime('%Y-%m-%d'),
            'bars': [],
            'indicators': [],
            'signals': [],
            'latest_signal': {'action': 'HOLD', 'score': 0, 'level': None, 'reason': '无数据'},
            'realtime': {},
            'summary': {},
        }

    feature_df = TechnicalIndicators.calculate_all(df.copy(), config.yaml_config)
    bars = _bars_payload(feature_df)
    indicators = _indicators_payload(feature_df)
    signals = signal_engine.generate_signals(df.copy(), period=period)
    latest_signal = signal_engine.latest_signal(df.copy(), period=period)
    realtime = miniqmt_adapter.fetch_realtime_snapshot(symbol) if include_realtime and date is None else {}
    previous_close = realtime.get('pre_close') if realtime else 0
    if not previous_close:
        previous_close = miniqmt_adapter.fetch_previous_close(symbol, date=date)

    snapshot = {
        'symbol': symbol,
        'name': name,
        'period': period,
        'date': date or datetime.now().strftime('%Y-%m-%d'),
        'previous_close': previous_close,
        'bars': bars,
        'indicators': indicators,
        'signals': signals,
        'latest_signal': latest_signal,
        'realtime': realtime,
    }
    snapshot['summary'] = _summary_payload(snapshot)
    return snapshot


async def load_snapshot(symbol: str, period: str, date: Optional[str] = None, include_realtime: bool = True, force: bool = False) -> Dict:
    symbol = _normalize_symbol(symbol)
    key = _cache_key(symbol, period, date)
    now_ts = datetime.now().timestamp()
    with cache_lock:
        cached = snapshot_cache.get(key)
        if cached and not force:
            ttl = config.cache_ttl_seconds if date is None else 86400
            if now_ts - cached['ts'] < ttl:
                logger.info(f'load_snapshot cache hit: symbol={symbol}, period={period}, date={date}')
                return cached['data']

    logger.info(f'load_snapshot miss: symbol={symbol}, period={period}, date={date}, realtime={include_realtime}')
    snapshot = await asyncio.to_thread(_build_snapshot_sync, symbol, period, date, include_realtime)
    bars_count = len(snapshot.get('bars', []))
    logger.info(f'load_snapshot built: symbol={symbol}, period={period}, date={date}, bars={bars_count}')
    with cache_lock:
        snapshot_cache[key] = {'ts': now_ts, 'data': snapshot}
    return snapshot


def build_overview_item(snapshot: Dict) -> Dict:
    summary = snapshot.get('summary', {})
    return {
        'symbol': snapshot.get('symbol'),
        'name': snapshot.get('name'),
        'last_price': summary.get('last_price', 0),
        'change_pct': summary.get('change_pct', 0),
        'day_high': summary.get('day_high', 0),
        'day_low': summary.get('day_low', 0),
        'action': summary.get('action', 'HOLD'),
        'level': summary.get('level'),
        'score': summary.get('score', 0),
        'reason': summary.get('reason', ''),
        'timestamp': summary.get('timestamp'),
    }


async def background_refresh_watchlist():
    global background_task_running
    while background_task_running:
        wait_seconds = config.refresh_seconds if is_market_open() else 300
        for symbol in sorted(watchlist_storage):
            try:
                for period in config.periods:
                    snapshot = await load_snapshot(symbol, period, force=True)
                    if period == config.default_period:
                        overview_cache[symbol] = build_overview_item(snapshot)

                    recent_candidates = []
                    for sig in snapshot.get('signals', []):
                        level = sig.get('level')
                        ts = sig.get('timestamp')
                        if sig.get('action') not in {'BUY', 'SELL'} or level not in config.notification_levels or not ts:
                            continue
                        signal_time = datetime.fromisoformat(ts)
                        max_age = max(_period_minutes(period) * 3, 15)
                        if datetime.now() - signal_time <= timedelta(minutes=max_age):
                            recent_candidates.append(sig)

                    if recent_candidates:
                        level_rank = {'A': 3, 'B': 2, 'C': 1}
                        best = sorted(
                            recent_candidates,
                            key=lambda s: (
                                level_rank.get(s.get('level', ''), 0),
                                s.get('timestamp', '')
                            ),
                            reverse=True,
                        )[0]
                        sig_key = f"{symbol}|{period}|{best.get('action')}|{best.get('level')}|{best.get('timestamp')}"
                        notify_key = f"{symbol}|{period}"
                        if last_notified.get(notify_key) != sig_key:
                            enriched_signal = dict(best)
                            enriched_signal['period'] = period
                            enriched_signal['notify_key'] = notify_key
                            notification_manager.notify_signal(symbol, enriched_signal, snapshot.get('name'))
                            last_notified[notify_key] = sig_key
                await asyncio.sleep(1)
            except Exception as exc:
                logger.warning(f'刷新 {symbol} 失败: {exc}')
        await asyncio.sleep(wait_seconds)

@app.on_event('startup')
async def startup_event():
    global background_task_running
    notification_manager.configure(config.yaml_config)
    background_task_running = True
    asyncio.create_task(background_refresh_watchlist())
    logger.info('MiniQMT T0 服务已启动，浏览器请访问 http://127.0.0.1:' + str(config.app_port) + ' 或 http://localhost:' + str(config.app_port))


@app.on_event('shutdown')
async def shutdown_event():
    global background_task_running
    background_task_running = False
    logger.info('MiniQMT T0 服务已停止')


@app.get('/')
async def index():
    index_file = frontend_dir / 'index.html'
    if index_file.exists():
        return FileResponse(str(index_file))
    return {'message': 'MiniQMT T0 Dashboard'}


@app.get('/api/health')
async def health():
    return {'success': True, 'data': {'status': 'ok', 'market_open': is_market_open(), 'watchlist_count': len(watchlist_storage)}}


@app.get('/api/dashboard')
async def dashboard(symbol: str = Query(...), period: str = Query(config.default_period), date: Optional[str] = Query(None)):
    logger.info(f'dashboard request: symbol={symbol}, period={period}, date={date}')
    try:
        snapshot = await load_snapshot(symbol, period, date=date)
        bars_count = len(snapshot.get('bars', []))
        signals_count = len(snapshot.get('signals', []))
        logger.info(f'dashboard response: symbol={symbol}, bars={bars_count}, signals={signals_count}')
        return {'success': True, 'data': snapshot}
    except Exception as exc:
        logger.exception(f'dashboard failed: symbol={symbol}, period={period}, date={date}, error={exc}')
        raise


@app.get('/api/bars')
async def bars(symbol: str = Query(...), period: str = Query(config.default_period), date: Optional[str] = Query(None)):
    logger.info(f'bars request: symbol={symbol}, period={period}, date={date}')
    snapshot = await load_snapshot(symbol, period, date=date)
    return {'success': True, 'data': {'symbol': snapshot['symbol'], 'name': snapshot['name'], 'period': period, 'date': snapshot['date'], 'count': len(snapshot['bars']), 'bars': snapshot['bars']}}


@app.get('/api/indicators')
async def indicators(symbol: str = Query(...), period: str = Query(config.default_period), date: Optional[str] = Query(None)):
    snapshot = await load_snapshot(symbol, period, date=date)
    return {'success': True, 'data': {'symbol': snapshot['symbol'], 'count': len(snapshot['indicators']), 'indicators': snapshot['indicators']}}


@app.get('/api/signals')
async def signals(symbol: str = Query(...), period: str = Query(config.default_period), date: Optional[str] = Query(None)):
    logger.info(f'signals request: symbol={symbol}, period={period}, date={date}')
    snapshot = await load_snapshot(symbol, period, date=date)
    return {'success': True, 'data': {'symbol': snapshot['symbol'], 'count': len(snapshot['signals']), 'signals': snapshot['signals'], 'latest_signal': snapshot['latest_signal'], 'summary': snapshot['summary']}}


@app.get('/api/realtime')
async def realtime(symbol: str = Query(...)):
    symbol = _normalize_symbol(symbol)
    logger.info(f'realtime request: symbol={symbol}')
    data = await asyncio.to_thread(miniqmt_adapter.fetch_realtime_snapshot, symbol)
    return {'success': True, 'data': data}


@app.get('/api/watchlist')
async def watchlist():
    return {'success': True, 'data': sorted(watchlist_storage)}


@app.get('/api/watchlist/overview')
async def watchlist_overview(period: str = Query(config.default_period)):
    items = []
    for symbol in sorted(watchlist_storage):
        cached = overview_cache.get(symbol)
        if cached and period == config.default_period:
            items.append(cached)
            continue
        snapshot = await load_snapshot(symbol, period)
        item = build_overview_item(snapshot)
        if period == config.default_period:
            overview_cache[symbol] = item
        items.append(item)
    return {'success': True, 'data': items}


@app.post('/api/watchlist')
async def add_watchlist(body: Dict):
    symbol = _normalize_symbol(body.get('symbol', ''))
    if not symbol:
        raise HTTPException(400, 'symbol is required')
    watchlist_storage.add(symbol)
    await load_snapshot(symbol, config.default_period, force=True)
    return {'success': True, 'data': sorted(watchlist_storage)}


@app.delete('/api/watchlist/{symbol}')
async def remove_watchlist(symbol: str):
    symbol = _normalize_symbol(symbol)
    watchlist_storage.discard(symbol)
    overview_cache.pop(symbol, None)
    return {'success': True, 'data': sorted(watchlist_storage)}


@app.post('/api/test-notification')
async def test_notification():
    ok = notification_manager.test_notification()
    return {'success': ok, 'data': {'enabled': notification_manager.enabled, 'levels': list(notification_manager.levels)}}

if __name__ == '__main__':
    import uvicorn

    logger.info(f'Starting server on port {config.app_port}; please open http://127.0.0.1:{config.app_port}/ or http://localhost:{config.app_port}/')
    uvicorn.run('app:app', host='0.0.0.0', port=config.app_port, reload=False)




