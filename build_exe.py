"""Script hỗ trợ build CreditXAI.exe tự động bằng PyInstaller từ .venv-build."""

from pathlib import Path
import shutil
import subprocess
import sys


def main() -> int:
    root = Path(__file__).resolve().parent
    pyinstaller = root / ".venv-build" / "Scripts" / "pyinstaller.exe"
    python_exe = root / ".venv-build" / "Scripts" / "python.exe"
    if not pyinstaller.exists():
        print("Không tìm thấy .venv-build\\Scripts\\pyinstaller.exe", file=sys.stderr)
        return 1

    icon_path = root / "assets" / "creditxai.ico"
    if not icon_path.exists():
        subprocess.check_call([str(python_exe), str(root / "make_icon.py")], cwd=root)

    spec_path = root / "CreditXAI.spec"
    cmd = [str(pyinstaller), "--clean", "--noconfirm", str(spec_path)]
    print("Đang build:", " ".join(cmd))
    res = subprocess.run(cmd, cwd=root)
    if res.returncode != 0:
        return res.returncode

    exe_path = root / "dist" / "CreditXAI.exe"
    if exe_path.exists():
        size_mb = exe_path.stat().st_size / (1024 * 1024)
        print(f"BUILD THÀNH CÔNG: {exe_path} ({size_mb:.1f} MB)")
        # Sao chép .env.example (và .env nếu có) ngay cạnh CreditXAI.exe để chạy sẵn Gemini
        env_example = root / ".env.example"
        if env_example.exists():
            shutil.copy2(env_example, exe_path.parent / ".env.example")
        env_file = root / ".env"
        if env_file.exists():
            shutil.copy2(env_file, exe_path.parent / ".env")
            print(f"Đã đồng bộ cấu hình API: {exe_path.parent / '.env'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
