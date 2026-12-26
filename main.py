from __future__ import annotations

import datetime
import os
import platform
import sys
import traceback
from pathlib import Path

PROJECT_URL = "https://github.com/Suigetsusama/Endfield-Witchcraft-Standalone"
ISSUES_URL = f"{PROJECT_URL}/issues/new"


def _app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _write_crash_log(tb_text: str) -> Path:
    crash_path = _app_root() / "crash.log"
    header = (
        f"=== Endfield-Witchcraft-Standalone Crash Log ===\n"
        f"Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"OS: {platform.platform()}\n"
        f"Python: {sys.version.split()[0]} (frozen={getattr(sys, 'frozen', False)})\n"
        f"Project: {PROJECT_URL}\n"
        f"Report Bug: {ISSUES_URL}\n"
        f"================================================\n\n"
    )
    try:
        crash_path.write_text(header + tb_text, encoding="utf-8")
    except Exception:
        pass
    return crash_path


def _show_crash_dialog(crash_path: Path, tb_text: str) -> None:
    if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
        return
    try:
        from PyQt6.QtCore import Qt
        from PyQt6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication([])
        box = QMessageBox()
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle("程序发生异常 · Bug 反馈指引")
        box.setTextFormat(Qt.TextFormat.RichText)
        box.setText(
            "<b>程序遇到未预期错误，已自动保存崩溃日志：</b><br>"
            f"<code>{crash_path}</code><br><br>"
            "<b>请按以下方式反馈 Bug（方便作者快速修复）：</b><br>"
            f"1. 前往 GitHub Issues：<a href='{ISSUES_URL}'>{ISSUES_URL}</a><br>"
            "2. 附上同目录生成的 <code>crash.log</code>（若为对局结算异常，请一并附上「📜 复盘」复制文本）。<br><br>"
            f"项目主页：<a href='{PROJECT_URL}'>{PROJECT_URL}</a>"
        )
        box.setDetailedText(tb_text)
        box.exec()
    except Exception:
        pass


def _install_excepthook() -> None:
    orig_hook = sys.excepthook

    def _hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            orig_hook(exc_type, exc_value, exc_tb)
            return
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        crash_path = _write_crash_log(tb_text)
        try:
            print(f"\n[CRASH] 日志已写入: {crash_path}\n反馈地址: {ISSUES_URL}\n{tb_text}", file=sys.stderr, flush=True)
        except Exception:
            pass
        _show_crash_dialog(crash_path, tb_text)

    sys.excepthook = _hook


def main() -> int:
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")
    _install_excepthook()
    try:
        from ui.game_client import main as run_client

        return int(run_client() or 0)
    except Exception:
        tb_text = traceback.format_exc()
        crash_path = _write_crash_log(tb_text)
        print(f"\n[CRASH] 日志已写入: {crash_path}\n反馈地址: {ISSUES_URL}\n{tb_text}", file=sys.stderr, flush=True)
        _show_crash_dialog(crash_path, tb_text)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
