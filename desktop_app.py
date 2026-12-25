"""
Điểm vào Desktop Windows cho CreditXAI (đóng gói thành CreditXAI.exe bằng PyInstaller).
- Tự động chạy Waitress WSGI server nền trên 127.0.0.1 với cổng trống (ưu tiên 5000).
- Khởi tạo CreditRiskEngine ở background thread để hiển thị ngay màn hình Splash loading.
- Mở giao diện native desktop bằng pywebview (Edge WebView2); tự fallback sang trình duyệt nếu thiếu WebView2.
"""

import ctypes
import multiprocessing
import os
from pathlib import Path
import socket
import sys
import threading
import time
import webbrowser


def _get_app_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _setup_safe_stdio(app_dir: Path) -> None:
    """Chuyển hướng stdout/stderr an toàn khi build --noconsole để tránh crash NoneType.write."""
    log_path = app_dir / "creditxai.log"
    if sys.stdout is None or sys.stderr is None:
        log_file = open(log_path, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_file
        if sys.stderr is None:
            sys.stderr = log_file
    else:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _find_free_port(preferred: int = 5000) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_server(port: int, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                return True
        except OSError:
            time.sleep(0.08)
    return False


def _show_message_box(title: str, text: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(0, text, title, 0x40)
    except Exception:
        pass


def main() -> None:
    multiprocessing.freeze_support()
    app_dir = _get_app_dir()
    _setup_safe_stdio(app_dir)

    print(f"\n=== CreditXAI Startup ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===")
    print(f"APP_DIR: {app_dir}")

    use_browser = "--browser" in sys.argv
    headless_server = "--headless-server" in sys.argv

    # Import Flask app sau khi đã thiết lập stdio an toàn
    from waitress import serve
    import app as credit_app

    port = _find_free_port(5000)
    url = f"http://127.0.0.1:{port}"
    print(f"Starting Waitress server at {url}")

    # Khởi chạy engine song song ở thread nền để UI splash xuất hiện ngay lập tức
    init_thread = threading.Thread(target=credit_app.init_engine, daemon=True)
    init_thread.start()

    # Khởi chạy Waitress server ở thread nền
    server_thread = threading.Thread(
        target=serve,
        kwargs={"app": credit_app.app, "host": "127.0.0.1", "port": port, "threads": 6},
        daemon=True,
    )
    server_thread.start()

    if not _wait_for_server(port, timeout=15.0):
        msg = f"Không thể khởi động máy chủ nội bộ tại {url}. Kiểm tra tệp creditxai.log."
        print(msg, file=sys.stderr)
        _show_message_box("CreditXAI — Lỗi khởi động", msg)
        os._exit(1)

    # Chế độ kiểm thử server tự động (không mở GUI)
    if headless_server:
        port_file = app_dir / ".creditxai_port"
        port_file.write_text(str(port), encoding="utf-8")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            os._exit(0)

    if not use_browser:
        try:
            import webview

            webview.settings["ALLOW_DOWNLOADS"] = True
            webview.create_window(
                title="CreditXAI — Hệ thống Đánh giá Rủi ro Tín dụng Explainable AI",
                url=url,
                width=1380,
                height=860,
                min_size=(1080, 680),
                confirm_close=False,
            )
            webview.start(gui="edgechromium", debug=False)
            os._exit(0)
        except Exception as exc:
            print(f"pywebview fallback to browser: {exc}", file=sys.stderr)

    # Fallback: mở bằng trình duyệt mặc định
    webbrowser.open(url)
    _show_message_box(
        "CreditXAI đang chạy",
        f"Ứng dụng đã được mở trong trình duyệt tại:\n{url}\n\nBấm OK để tắt máy chủ CreditXAI khi bạn sử dụng xong.",
    )
    os._exit(0)


if __name__ == "__main__":
    main()
