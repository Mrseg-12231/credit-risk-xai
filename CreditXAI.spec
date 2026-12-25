# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

project_dir = Path(SPECPATH).resolve()

datas = [
    (str(project_dir / "templates"), "templates"),
    (str(project_dir / "static"), "static"),
    (str(project_dir / "data" / "german_credit.csv"), "data"),
    (str(project_dir / "outputs"), "outputs"),
    (str(project_dir / ".env.example"), "."),
]
if (project_dir / ".env").exists():
    datas.append((str(project_dir / ".env"), "."))
binaries = []
hiddenimports = [
    "app",
    "src",
    "src.xai_engine",
    "src.credit_risk_pipeline",
    "waitress",
    "sklearn.utils._typedefs",
    "sklearn.utils._heap",
    "sklearn.utils._sorting",
    "sklearn.utils._vector_sentinel",
    "sklearn.neighbors._partition_nodes",
    "sklearn.tree._utils",
    "sklearn.metrics._pairwise_distances_reduction._datasets_pair",
    "sklearn.metrics._pairwise_distances_reduction._middle_term_computer",
    "scipy.special._ufuncs",
    "scipy.linalg.cython_blas",
    "scipy.linalg.cython_lapack",
]

# Thu thập đầy đủ DLL / dữ liệu / submodules cho các gói cần thiết
for pkg in ("xgboost", "webview", "clr_loader", "pythonnet"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

for pkg in ("shap", "lime", "matplotlib", "seaborn", "sklearn"):
    datas += collect_data_files(pkg, include_py_files=False)

binaries += collect_dynamic_libs("scipy")
binaries += collect_dynamic_libs("sklearn")
hiddenimports += collect_submodules("sklearn.metrics._pairwise_distances_reduction")
hiddenimports += collect_submodules("shap.explainers")
hiddenimports += collect_submodules("lime")

# Lọc trùng nhưng giữ nguyên thứ tự
hiddenimports = list(dict.fromkeys(hiddenimports))

excludes = [
    "jupyter",
    "notebook",
    "nbformat",
    "IPython",
    "tkinter",
    "pytest",
    "torch",
    "tensorflow",
    "cv2",
    "PyQt5",
    "PyQt6",
    "PySide6",
    "bokeh",
    "plotly",
]

a = Analysis(
    [str(project_dir / "desktop_app.py")],
    pathex=[str(project_dir)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="CreditXAI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(project_dir / "assets" / "creditxai.ico"),
)
