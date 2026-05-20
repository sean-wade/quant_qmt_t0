import platform
import subprocess
import tempfile
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

from loguru import logger

try:
    from win10toast import ToastNotifier
except Exception:
    ToastNotifier = None


BUY_TEXT = "\u4e70\u70b9"
SELL_TEXT = "\u5356\u70b9"
DETAIL_SEP = "\uff1b"


class NotificationManager:
    def __init__(self):
        self.system = platform.system()
        self.is_windows = self.system == "Windows"
        self.is_mac = self.system == "Darwin"
        self.enabled = self.is_windows or self.is_mac
        self.levels = {"A", "B"}
        self.cooldown_minutes = 5
        self.last_sent = {}
        self.toaster = ToastNotifier() if self.is_windows and ToastNotifier else None

    def configure(self, cfg: Dict):
        notifications = cfg.get("notifications", {})
        platform_cfg = notifications.get("windows", {}) if self.is_windows else notifications.get("mac", {})
        self.enabled = platform_cfg.get("enabled", self.enabled)
        self.levels = set(platform_cfg.get("levels", ["A", "B"]))
        self.cooldown_minutes = int(platform_cfg.get("cooldown_minutes", self.cooldown_minutes))
        logger.info(f"notification config: enabled={self.enabled}, levels={sorted(self.levels)}, cooldown={self.cooldown_minutes}m")

    def _can_send(self, key: str, level: str) -> bool:
        if not self.enabled or level not in self.levels:
            return False
        last = self.last_sent.get(key)
        if last and datetime.now() - last < timedelta(minutes=self.cooldown_minutes):
            return False
        return True

    def _send_windows(self, title: str, message: str) -> bool:
        if self.toaster:
            try:
                self.toaster.show_toast(title, message, duration=10, threaded=True)
                return True
            except Exception as exc:
                logger.warning(f"win10toast failed, fallback to PowerShell toast: {exc}")

        try:
            if self._send_windows_powershell(title, message):
                return True
        except Exception as exc:
            logger.warning(f"PowerShell toast failed, fallback to msg: {exc}")

        try:
            return self._send_windows_msg(title, message)
        except Exception as exc:
            logger.error(f"all Windows notification methods failed: {exc}")
            return False

    def _send_windows_powershell(self, title: str, message: str) -> bool:
        script = r"""
param(
    [string]$ToastTitle,
    [string]$ToastMessage
)

[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType=WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType=WindowsRuntime] | Out-Null

$titleEsc = [System.Security.SecurityElement]::Escape($ToastTitle)
$msgEsc = [System.Security.SecurityElement]::Escape($ToastMessage)
$xml = @"
<toast>
  <visual>
    <binding template="ToastGeneric">
      <text>$titleEsc</text>
      <text>$msgEsc</text>
    </binding>
  </visual>
</toast>
"@

$doc = New-Object Windows.Data.Xml.Dom.XmlDocument
$doc.LoadXml($xml)
$toast = [Windows.UI.Notifications.ToastNotification]::new($doc)
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("QMT T0").Show($toast)
"""
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".ps1", delete=False) as f:
                f.write(script)
                tmp_path = f.name

            result = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    tmp_path,
                    title,
                    message,
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if result.returncode != 0:
                logger.warning(f"PowerShell toast returned non-zero: {result.stderr.strip() or result.stdout.strip()}")
            return result.returncode == 0
        finally:
            if tmp_path:
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except Exception:
                    pass

    def _send_windows_msg(self, title: str, message: str) -> bool:
        result = subprocess.run(
            ["msg", "*", "/TIME:12", f"{title}\n{message}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            logger.warning(f"msg returned non-zero: {result.stderr.strip() or result.stdout.strip()}")
        return result.returncode == 0

    def _send_mac(self, title: str, message: str) -> bool:
        try:
            return subprocess.run(
                ["osascript", "-e", f'display notification "{message}" with title "{title}"'],
                capture_output=True,
                text=True,
                timeout=5,
            ).returncode == 0
        except Exception:
            return False

    def _build_message(self, signal: Dict) -> str:
        period = signal.get("period", "")
        side = signal.get("side", "BUY")
        side_text = BUY_TEXT if side == "BUY" else SELL_TEXT
        level = signal.get("level", "")
        price = float(signal.get("price", 0) or 0)
        score = signal.get("score", 0)
        details = signal.get("score_details") or []
        detail_text = DETAIL_SEP.join([str(item.get("text", "")) for item in details if item.get("text")]) or signal.get("reason", "\u65e0\u660e\u7ec6")
        prefix = f"[{period}] " if period else ""
        return f"{prefix}{level}\u7ea7{side_text} \u4ef7\u683c={price:.2f} \u603b\u5206={score} \u660e\u7ec6={detail_text}"

    def notify_signal(self, symbol: str, signal: Dict, stock_name: Optional[str] = None) -> bool:
        level = signal.get("level", "")
        key = signal.get("notify_key") or symbol
        if not self._can_send(key, level):
            return False

        period = signal.get("period", "")
        side = signal.get("side", "BUY")
        side_text = BUY_TEXT if side == "BUY" else SELL_TEXT
        name = stock_name or symbol
        title = f"{symbol} {name} {period} {side_text}".strip()
        message = self._build_message(signal)

        def worker():
            ok = self._send_windows(title, message) if self.is_windows else self._send_mac(title, message)
            if ok:
                self.last_sent[key] = datetime.now()
                logger.info(f"notification sent: {title} | {message}")
            else:
                logger.warning(f"notification failed: {title} | {message}")

        threading.Thread(target=worker, daemon=True).start()
        return True

    def notify_multiple_signals(self, symbol: str, signals: List[Dict], stock_name: Optional[str] = None) -> int:
        if not signals:
            return 0
        level_rank = {"A": 3, "B": 2, "C": 1}
        best = sorted(signals, key=lambda x: level_rank.get(x.get("level", ""), 0), reverse=True)[0]
        return 1 if self.notify_signal(symbol, best, stock_name) else 0

    def test_notification(self) -> bool:
        if not self.enabled:
            return False
        signal = {
            "side": "BUY",
            "level": "A",
            "price": 12.34,
            "score": 8,
            "period": "1m",
            "score_details": [
                {"text": "MACD\u91d1\u53c9+3"},
                {"text": "KDJ\u4f4e\u4f4d\u91d1\u53c9+3"},
                {"text": "\u4e0a\u7a7fVWAP+2"},
            ],
        }
        title = "QMT T0 \u901a\u77e5\u6d4b\u8bd5"
        message = self._build_message(signal)
        ok = self._send_windows(title, message) if self.is_windows else self._send_mac(title, message)
        if ok:
            logger.info("notification test passed")
        else:
            logger.warning("notification test failed")
        return ok


notification_manager = NotificationManager()
