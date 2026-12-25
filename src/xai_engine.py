"""
Engine đánh giá rủi ro tín dụng và giải thích XAI thời gian thực cho ứng dụng Web.
Tái sử dụng pipeline chuẩn từ src/credit_risk_pipeline.py.
"""

from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

import lime.lime_tabular
import numpy as np
import pandas as pd
import shap
from sklearn.datasets import fetch_openml
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.tree import export_text

from src.credit_risk_pipeline import (
    RANDOM_STATE,
    evaluate_models,
    load_and_prepare_data,
    save_eda_plots,
    save_evaluation_plots,
    run_xai_suite,
)

FEATURE_LABELS_VI: Dict[str, str] = {
    "checking_status": "Tài khoản thanh toán",
    "duration": "Thời hạn vay (tháng)",
    "credit_history": "Lịch sử tín dụng",
    "purpose": "Mục đích vay",
    "credit_amount": "Số tiền vay (DM)",
    "savings_status": "Tài khoản tiết kiệm",
    "employment": "Thâm niên làm việc",
    "installment_commitment": "Tỷ lệ trả góp / thu nhập (%)",
    "personal_status": "Tình trạng cá nhân",
    "other_parties": "Người bảo lãnh / đồng vay",
    "residence_since": "Số năm cư trú hiện tại",
    "property_magnitude": "Tài sản đảm bảo",
    "age": "Tuổi khách hàng",
    "other_payment_plans": "Khoản trả góp khác",
    "housing": "Tình trạng nhà ở",
    "existing_credits": "Số khoản vay hiện tại",
    "job": "Nghề nghiệp",
    "num_dependents": "Số người phụ thuộc",
    "own_telephone": "Có điện thoại đăng ký",
    "foreign_worker": "Lao động nước ngoài",
}

VALUE_LABELS_VI: Dict[str, Dict[str, str]] = {
    "checking_status": {
        "<0": "Số dư âm (< 0 DM)",
        "0<=X<200": "Từ 0 đến < 200 DM",
        ">=200": "Từ >= 200 DM",
        "no checking": "Không dùng tài khoản vãng lai",
    },
    "credit_history": {
        "no credits/all paid": "Chưa vay / đã trả hết tại NH này",
        "all paid": "Đã trả đủ các khoản trước",
        "existing paid": "Đang trả đúng hạn",
        "delayed previously": "Từng chậm trả trước đây",
        "critical/other existing credit": "Tài khoản đặc biệt / có nợ nơi khác",
    },
    "savings_status": {
        "<100": "Dưới 100 DM",
        "100<=X<500": "100 đến < 500 DM",
        "500<=X<1000": "500 đến < 1.000 DM",
        ">=1000": "Từ 1.000 DM trở lên",
        "no known savings": "Không rõ / không có tiết kiệm",
    },
    "employment": {
        "unemployed": "Thất nghiệp",
        "<1": "Dưới 1 năm",
        "1<=X<4": "1 đến < 4 năm",
        "4<=X<7": "4 đến < 7 năm",
        ">=7": "Từ 7 năm trở lên",
    },
    "purpose": {
        "radio/tv": "Mua thiết bị điện tử (Radio/TV)",
        "education": "Giáo dục / học tập",
        "furniture/equipment": "Nội thất / trang thiết bị",
        "new car": "Mua xe mới",
        "used car": "Mua xe cũ",
        "business": "Kinh doanh",
        "domestic appliance": "Đồ gia dụng",
        "repairs": "Sửa chữa nhà cửa",
        "retraining": "Đào tạo nghề",
        "other": "Mục đích khác",
    },
    "housing": {"own": "Nhà sở hữu", "rent": "Nhà thuê", "for free": "Ở miễn phí"},
    "property_magnitude": {
        "real estate": "Bất động sản",
        "life insurance": "Bảo hiểm nhân thọ / quỹ tiết kiệm",
        "car": "Ô tô hoặc tài sản khác",
        "no known property": "Không có tài sản đảm bảo",
    },
    "other_payment_plans": {"none": "Không có", "bank": "Ngân hàng khác", "stores": "Cửa hàng trả góp"},
    "other_parties": {"none": "Không có", "co applicant": "Người đồng vay", "guarantor": "Người bảo lãnh"},
    "job": {
        "unemp/unskilled non res": "Thất nghiệp / lao động phổ thông (tạm trú)",
        "unskilled resident": "Lao động phổ thông (cư trú)",
        "skilled": "Lao động có tay nghề / nhân viên",
        "high qualif/self emp/mgmt": "Quản lý / chuyên môn cao / tự doanh",
    },
    "own_telephone": {"yes": "Có", "none": "Không"},
    "foreign_worker": {"yes": "Có", "no": "Không"},
}


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


_MALE_SURNAMES = ["Nguyễn", "Trần", "Lê", "Phạm", "Hoàng", "Huỳnh", "Phan", "Vũ", "Đặng", "Bùi", "Đỗ", "Hồ"]
_MALE_GIVEN = [
    "Minh Tuấn", "Hoàng Nam", "Văn Hùng", "Đức Anh", "Quốc Bảo", "Gia Huy",
    "Công Mạnh", "Thanh Tùng", "Trung Kiên", "Ngọc Sơn", "Anh Dũng", "Quang Vinh",
]
_FEMALE_GIVEN = [
    "Thị Lan Anh", "Ngọc Hân", "Minh Thư", "Thanh Thảo", "Phương Linh", "Thu Hà",
    "Khánh Vy", "Bích Ngọc", "Hoài Thương", "Diệu Linh", "Bảo Châu", "Yến Nhi",
]
_ADDRESSES = [
    "Q. Cầu Giấy, Hà Nội", "Q. Thanh Xuân, Hà Nội", "TP. Thái Nguyên, Thái Nguyên",
    "Q. 1, TP. Hồ Chí Minh", "Q. Bình Thạnh, TP. Hồ Chí Minh", "Q. Hải Châu, Đà Nẵng",
    "Q. Ngô Quyền, Hải Phòng", "Q. Ninh Kiều, Cần Thơ", "TP. Biên Hòa, Đồng Nai",
    "TP. Bắc Ninh, Bắc Ninh",
]


def _ascii_slug(name: str) -> str:
    trans = str.maketrans(
        "áàảãạăắằẳẵặâấầẩẫậđéèẻẽẹêếềểễệíìỉĩịóòỏõọôốồổỗộơớờởỡợúùủũụưứừửữựýỳỷỹỵ"
        "ÁÀẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÉÈẺẼẸÊẾỀỂỄỆÍÌỈĨỊÓÒỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÚÙỦŨỤƯỨỪỬỮỰÝỲỶỸỴ",
        "aaaaaaaaaaaaaaaaadeeeeeeeeeeeiiiiiooooooooooooooooouuuuuuuuuuuyyyyy"
        "AAAAAAAAAAAAAAAAADEEEEEEEEEEEIIIIIOOOOOOOOOOOOOOOOOUUUUUUUUUUUYYYYY",
    )
    parts = name.translate(trans).lower().split()
    return "".join(parts[-2:]) if len(parts) >= 2 else "".join(parts)


VN_TZ = timezone(timedelta(hours=7))
_WEEKDAYS_VI = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
_TIME_SYNC_LOCK = threading.Lock()
_TIME_SYNC_STATE: Dict[str, Any] = {
    "offset_sec": 0.0,
    "synced_monotonic": 0.0,
    "source": "system_clock",
    "synced_from": "Đồng hồ hệ thống",
}
_TIME_SYNC_TTL_SEC = 900.0
_TIME_SYNC_HOSTS = (
    "https://www.google.com",
    "https://cloudflare.com",
    "https://generativelanguage.googleapis.com",
)


def sync_network_time(force: bool = False) -> Dict[str, Any]:
    """Đồng bộ độ lệch thời gian thực tế qua HTTP Date header (cache 15 phút, fallback đồng hồ OS)."""
    now_mono = time.monotonic()
    with _TIME_SYNC_LOCK:
        if (
            not force
            and _TIME_SYNC_STATE["synced_monotonic"] > 0.0
            and (now_mono - _TIME_SYNC_STATE["synced_monotonic"]) < _TIME_SYNC_TTL_SEC
        ):
            return dict(_TIME_SYNC_STATE)

    synced = False
    new_offset = 0.0
    new_host = "Đồng hồ hệ thống"
    for url in _TIME_SYNC_HOSTS:
        try:
            req = urllib.request.Request(
                url,
                method="HEAD",
                headers={"User-Agent": "CreditXAI/1.0"},
            )
            with urllib.request.urlopen(req, timeout=4) as resp:
                date_hdr = resp.headers.get("Date")
            if date_hdr:
                remote_dt = parsedate_to_datetime(date_hdr)
                if remote_dt.tzinfo is None:
                    remote_dt = remote_dt.replace(tzinfo=timezone.utc)
                new_offset = remote_dt.astimezone(timezone.utc).timestamp() - time.time()
                new_host = url.replace("https://", "").split("/")[0]
                synced = True
                break
        except Exception:
            continue

    with _TIME_SYNC_LOCK:
        _TIME_SYNC_STATE["offset_sec"] = new_offset if synced else 0.0
        _TIME_SYNC_STATE["synced_monotonic"] = time.monotonic()
        _TIME_SYNC_STATE["source"] = "network_http_sync" if synced else "system_clock"
        _TIME_SYNC_STATE["synced_from"] = new_host
        return dict(_TIME_SYNC_STATE)


def get_realtime_info(force_sync: bool = False) -> Dict[str, Any]:
    """Trả về thông tin thời gian thực tế chuẩn theo múi giờ Việt Nam (UTC+7)."""
    state = sync_network_time(force=force_sync)
    now_utc = datetime.fromtimestamp(time.time() + state["offset_sec"], tz=timezone.utc)
    now_vn = now_utc.astimezone(VN_TZ)
    weekday_vi = _WEEKDAYS_VI[now_vn.weekday()]
    date_vi = now_vn.strftime("%d/%m/%Y")
    time_hms = now_vn.strftime("%H:%M:%S")
    return {
        "iso": now_vn.isoformat(timespec="seconds"),
        "epoch_ms": int(now_utc.timestamp() * 1000),
        "date_iso": now_vn.strftime("%Y-%m-%d"),
        "date_vi": date_vi,
        "time_hms": time_hms,
        "weekday_vi": weekday_vi,
        "formatted_vi": f"{weekday_vi}, {date_vi} {time_hms} (UTC+7)",
        "year": int(now_vn.year),
        "timezone": "Asia/Ho_Chi_Minh (UTC+7)",
        "source": state["source"],
        "synced_from": state["synced_from"],
    }


class CreditRiskEngine:
    """Quản lý mô hình học máy, giải thích SHAP/LIME và mô phỏng What-If."""

    def __init__(self, root_dir: Path, writable_dir: Optional[Path] = None):
        self.root_dir = Path(root_dir)
        self.writable_dir = Path(writable_dir) if writable_dir is not None else self.root_dir

        writable_data_path = self.writable_dir / "data" / "german_credit.csv"
        bundled_data_path = self.root_dir / "data" / "german_credit.csv"
        self.data_path = writable_data_path if writable_data_path.exists() else bundled_data_path

        bundled_outputs = self.root_dir / "outputs"
        writable_outputs = self.writable_dir / "outputs"
        if (bundled_outputs / "08_shap_beeswarm.png").exists():
            self.output_dir = bundled_outputs
        elif (writable_outputs / "08_shap_beeswarm.png").exists():
            self.output_dir = writable_outputs
        else:
            self.output_dir = writable_outputs
            self.output_dir.mkdir(parents=True, exist_ok=True)

        self.df, self.X, self.y, self.num_cols, self.cat_cols = load_and_prepare_data(
            self.data_path
        )
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, stratify=self.y, random_state=RANDOM_STATE
        )

        self.results_df, self.fitted_pipelines = evaluate_models(
            self.X_train, self.X_test, self.y_train, self.y_test, self.num_cols, self.cat_cols
        )
        self.best_test_model = self.results_df.iloc[0]["Model"]
        ensemble_df = self.results_df[self.results_df["Model"].isin(["Random Forest", "XGBoost"])]
        self.default_model = ensemble_df.sort_values("CV ROC-AUC (mean)", ascending=False).iloc[0]["Model"]

        # Đảm bảo toàn bộ biểu đồ toàn cục có sẵn nếu chưa tồn tại
        if not (self.output_dir / "08_shap_beeswarm.png").exists():
            save_eda_plots(self.df, self.output_dir)
            save_evaluation_plots(
                self.fitted_pipelines, self.X_test, self.y_test, self.best_test_model, self.output_dir
            )
            run_xai_suite(
                self.fitted_pipelines, self.X_train, self.X_test, self.y_test, self.default_model, self.output_dir
            )

        self.shap_explainers: Dict[str, Any] = {}
        self.lime_explainers: Dict[str, Any] = {}
        self.feature_names_map: Dict[str, List[str]] = {}
        self._init_explainers()
        self._compute_global_summary()
        sync_network_time()
        self.applicant_profiles: Dict[int, Dict[str, str]] = self._build_applicant_profiles()

        self.llm_api_key: str = ""
        self.llm_base_url: str = self._DEFAULT_GEMINI_BASE_URL
        self.llm_model: str = self._DEFAULT_GEMINI_MODEL
        self.use_external_llm: bool = True
        self.llm_last_error: Optional[str] = None
        self.llm_config_paths: List[str] = []
        self._load_env_config()

    _DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
    _DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
    _PREFERRED_GEMINI_MODELS = [
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.8-flash",
        "gemini-flash-latest",
    ]
    _LEGACY_GEMINI_MODELS = {
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "gemini-pro",
    }

    # Các model Grok đời cũ đã ngừng hỗ trợ trên API xAI -> tự chuyển sang model hiện hành
    _LEGACY_GROK_MODELS = {
        "grok-beta", "grok-2", "grok-2-1212", "grok-2-mini",
        "grok-3", "grok-3-mini", "grok-3-fast", "grok-3-mini-fast", "grok-code-fast-1",
    }
    _PREFERRED_GROK_MODELS = [
        "grok-4.3",
        "grok-4.7",
        "grok-4.6",
        "grok-4.5",
        "grok-4.20-0309-non-reasoning",
        "grok-4.20-0309-reasoning",
    ]

    @staticmethod
    def _clean_env_value(value: str) -> str:
        value = (value or "").strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1].strip()
        return value

    def _is_gemini_base_url(self) -> bool:
        return "generativelanguage.googleapis.com" in self.llm_base_url.lower()

    def _is_xai_base_url(self) -> bool:
        host = self.llm_base_url.lower()
        return "api.x.ai" in host or "api.grok.com" in host

    def _provider_display_name(self) -> str:
        host = self.llm_base_url.lower()
        if self._is_gemini_base_url():
            return "Google Gemini"
        if self._is_xai_base_url():
            return "xAI Grok"
        if "api.groq.com" in host:
            return "Groq"
        if "openrouter.ai" in host:
            return "OpenRouter"
        if "localhost" in host or "127.0.0.1" in host:
            return "Ollama Local"
        return "OpenAI-Compatible API"

    def _get_user_env_path(self) -> Path:
        """Đường dẫn tệp cấu hình bền vững theo tài khoản người dùng (%APPDATA%\\CreditXAI\\.env)."""
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / "CreditXAI" / ".env"
        return Path.home() / ".creditxai" / ".env"

    @classmethod
    def _read_env_file(cls, path: Path) -> Dict[str, str]:
        """Đọc các cặp KEY=VALUE từ tệp .env (bỏ qua dòng trống và chú thích)."""
        values: Dict[str, str] = {}
        try:
            if not path.exists():
                return values
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                key = k.strip()
                if key:
                    values[key] = cls._clean_env_value(v)
        except OSError:
            return {}
        return values

    @staticmethod
    def _write_env_file(path: Path, managed: Dict[str, str]) -> bool:
        """Ghi đè các khóa được quản lý vào tệp .env, giữ nguyên các khóa khác."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            kept: List[str] = []
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if stripped and not stripped.startswith("#") and "=" in stripped:
                        if stripped.split("=", 1)[0].strip() in managed:
                            continue
                    kept.append(line)
            while kept and not kept[-1].strip():
                kept.pop()
            if kept:
                kept.append("")
            kept.extend(f"{key}={value}" for key, value in managed.items())
            path.write_text("\n".join(kept) + "\n", encoding="utf-8")
            return True
        except OSError:
            return False

    def _load_env_config(self):
        """Đọc cấu hình API đa tầng (local .env -> %APPDATA%\\CreditXAI\\.env -> bundled .env) và tự động lưu."""
        local_env = self.writable_dir / ".env"
        user_env = self._get_user_env_path()
        bundled_env = self.root_dir / ".env"

        ordered_paths: List[Path] = []
        for p in (local_env, user_env, bundled_env):
            try:
                resolved = p.resolve()
            except OSError:
                resolved = p
            if resolved not in [x[0] for x in ordered_paths]:
                ordered_paths.append((resolved, p))  # type: ignore[arg-type]

        merged: Dict[str, str] = {}
        layer_maps: List[Tuple[Path, Dict[str, str]]] = []
        for _, p in ordered_paths:
            parsed = self._read_env_file(p)
            layer_maps.append((p, parsed))
            for k, v in parsed.items():
                if k not in merged or (not merged[k] and v):
                    merged[k] = v

        # Đồng bộ biến môi trường hệ thống: chỉ điền nếu chưa có hoặc đang rỗng
        for k, v in merged.items():
            if not self._clean_env_value(os.environ.get(k, "")) and v:
                os.environ[k] = v

        self.llm_api_key = self._clean_env_value(
            os.environ.get("XAI_API_KEY")
            or os.environ.get("GEMINI_API_KEY")
            or merged.get("XAI_API_KEY")
            or merged.get("GEMINI_API_KEY", "")
        )
        self.llm_base_url = (
            self._clean_env_value(
                os.environ.get("XAI_BASE_URL") or merged.get("XAI_BASE_URL") or self._DEFAULT_GEMINI_BASE_URL
            ).rstrip("/")
            or self._DEFAULT_GEMINI_BASE_URL
        )
        self.llm_model = (
            self._clean_env_value(
                os.environ.get("XAI_MODEL") or merged.get("XAI_MODEL") or self._DEFAULT_GEMINI_MODEL
            )
            or self._DEFAULT_GEMINI_MODEL
        )
        if self._is_gemini_base_url() and self.llm_model in self._LEGACY_GEMINI_MODELS:
            self.llm_model = self._DEFAULT_GEMINI_MODEL
        elif self._is_xai_base_url() and self.llm_model in self._LEGACY_GROK_MODELS:
            self.llm_model = "grok-4.3"

        self.llm_config_paths = []
        user_data = self._read_env_file(user_env)
        local_data = self._read_env_file(local_env)
        if self.llm_api_key:
            need_user_save = (not user_env.exists()) or (user_data.get("XAI_API_KEY", "") != self.llm_api_key)
            need_local_save = (not local_env.exists()) or (local_data.get("XAI_API_KEY", "") != self.llm_api_key)
            if need_user_save or need_local_save:
                self._save_env_config()
            else:
                if user_env.exists():
                    self.llm_config_paths.append(str(user_env))
                if local_env.exists() and str(local_env) != str(user_env):
                    self.llm_config_paths.append(str(local_env))

    def _save_env_config(self):
        """Tự động ghi cấu hình API vào %APPDATA%\\CreditXAI\\.env (chính) và .env cạnh ứng dụng (best-effort)."""
        managed = {
            "XAI_API_KEY": self.llm_api_key,
            "XAI_BASE_URL": self.llm_base_url,
            "XAI_MODEL": self.llm_model,
        }
        user_env = self._get_user_env_path()
        local_env = self.writable_dir / ".env"

        saved_paths: List[str] = []
        seen_resolved = set()
        for target in (user_env, local_env):
            try:
                resolved = target.resolve()
            except OSError:
                resolved = target
            if resolved in seen_resolved:
                continue
            seen_resolved.add(resolved)
            if self._write_env_file(target, managed):
                saved_paths.append(str(target))

        self.llm_config_paths = saved_paths
        for key, value in managed.items():
            os.environ[key] = value

    def get_llm_status(self) -> Dict[str, Any]:
        """Trả về trạng thái kết nối API mở (che khóa bí mật)."""
        key = self.llm_api_key
        masked = f"{key[:6]}...{key[-4:]}" if len(key) > 12 else ("Đã cấu hình" if key else "Chưa cấu hình")
        return {
            "configured": bool(key),
            "masked_key": masked,
            "base_url": self.llm_base_url,
            "model": self.llm_model,
            "provider": self._provider_display_name(),
            "is_gemini": self._is_gemini_base_url(),
            "enabled": self.use_external_llm,
            "last_error": self.llm_last_error,
            "auto_saved": bool(key and self.llm_config_paths),
            "saved_paths": list(self.llm_config_paths),
            "primary_config_path": str(self._get_user_env_path()),
        }

    def _parse_http_error_vi(self, code: int, body: str) -> str:
        """Chuyển lỗi JSON từ API ngoài thành thông báo tiếng Việt gọn, chuyên nghiệp."""
        lower = body.lower()
        if code == 503:
            return "Máy chủ AI đang quá tải tạm thời (HTTP 503). Hệ thống sẽ tự chuyển sang model dự phòng hoặc XAI Nội bộ."
        if code == 403 and self._is_gemini_base_url():
            return (
                "API key Google Gemini bị từ chối hoặc chưa bật Generative Language API (HTTP 403). "
                "Kiểm tra lại quyền key trong Google AI Studio."
            )
        if code == 403 and any(k in lower for k in ["credit", "spending limit", "quota", "billing"]):
            return (
                "Tài khoản xAI/nhà cung cấp đã hết credit hoặc chạm hạn mức chi tiêu tháng (HTTP 403). "
                "Nạp credit hoặc tăng hạn mức tại console.x.ai → Billing → Credits, "
                "hoặc đổi sang nhà cung cấp khác (Google Gemini/Groq/OpenRouter/Ollama)."
            )
        if code == 403:
            return "API từ chối truy cập (HTTP 403). Kiểm tra quyền của API key hoặc hạn mức tài khoản."
        if code == 401:
            return "API key không hợp lệ hoặc đã hết hạn (HTTP 401)"
        if code == 400 and ("api key" in lower or "incorrect" in lower or "invalid api key" in lower):
            return "API key không hợp lệ hoặc không thuộc nhà cung cấp hiện tại (HTTP 400)"
        if code == 404 or (
            code == 400 and "model" in lower
            and any(k in lower for k in ["not found", "does not exist", "invalid", "unknown", "no such", "not supported", "decommission"])
        ):
            return (
                f"Model '{self.llm_model}' không tồn tại hoặc đã ngừng hỗ trợ (HTTP {code}). "
                "Hãy chọn model mới hơn trong Cấu hình API."
            )
        if code == 429 and self._is_gemini_base_url():
            return (
                "API Gemini vượt quá hạn mức gọi hiện tại (HTTP 429). "
                "Vui lòng thử lại sau ít giây hoặc chuyển model nhẹ hơn (gemini-3.5-flash-lite)."
            )
        if code == 429:
            return "API vượt quá giới hạn tốc độ gọi (HTTP 429)"
        return f"Lỗi API ngoài (HTTP {code})"

    def _list_models(self, timeout: int = 10) -> Tuple[List[str], Optional[str]]:
        """Lấy danh sách model khả dụng từ endpoint /models; trả về (danh sách, thông báo lỗi)."""
        if not self.llm_api_key:
            return [], "Chưa nhập API key"
        req = urllib.request.Request(
            f"{self.llm_base_url}/models",
            headers={"Authorization": f"Bearer {self.llm_api_key}", "User-Agent": "CreditXAI/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            is_gemini = self._is_gemini_base_url()
            models: List[str] = []
            for m in payload.get("data", []):
                mid = m.get("id")
                if not mid:
                    continue
                mid_str = str(mid)
                if is_gemini and mid_str.startswith("models/"):
                    mid_str = mid_str[len("models/"):]
                models.append(mid_str)
            return models, None
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="ignore")
            return [], self._parse_http_error_vi(e.code, body)
        except Exception as e:
            return [], f"Lỗi kết nối: {e}"

    def _pick_available_model(self, available: List[str]) -> Optional[str]:
        """Chọn model chat khả dụng khi model đã cấu hình bị ngừng hỗ trợ."""
        if not available:
            return None
        if self._is_gemini_base_url():
            for preferred in self._PREFERRED_GEMINI_MODELS:
                if preferred in available:
                    return preferred
            skip_keys = ("image", "audio", "tts", "embed", "imagen", "veo", "robotics", "whisper")
            for model_id in available:
                low = model_id.lower()
                if low.startswith("gemini-") and not any(k in low for k in skip_keys):
                    return model_id
            return None
        if not self._is_xai_base_url():
            return None
        for preferred in self._PREFERRED_GROK_MODELS:
            if preferred in available:
                return preferred
        media_keys = ("imagine", "image", "video", "voice", "audio", "tts", "whisper", "embed")
        for model_id in available:
            low = model_id.lower()
            if low.startswith("grok") and not any(k in low for k in media_keys):
                return model_id
        return None

    @staticmethod
    def _is_model_not_found_error(code: Optional[int], body: str) -> bool:
        if code == 404:
            return True
        if code != 400:
            return False
        lower = body.lower()
        return "model" in lower and any(
            k in lower for k in ["not found", "does not exist", "invalid", "unknown", "no such", "not supported", "decommission"]
        )

    def set_llm_config(
        self,
        api_key: Optional[str],
        base_url: Optional[str],
        model: Optional[str],
        enabled: bool = True,
        test_connection: bool = True,
    ) -> Dict[str, Any]:
        """Cập nhật cấu hình OpenAI-compatible API, tự động lưu bền vững và tùy chọn kiểm tra /models."""
        save_needed = False
        if api_key is not None and api_key.strip():
            self.llm_api_key = api_key.strip()
            save_needed = True
        if base_url is not None and base_url.strip():
            self.llm_base_url = base_url.strip().rstrip("/")
            save_needed = True
        if model is not None and model.strip():
            self.llm_model = model.strip()
            save_needed = True
        self.use_external_llm = bool(enabled)

        saved = False
        if save_needed or (self.llm_api_key and not self.llm_config_paths):
            self._save_env_config()
            saved = bool(self.llm_config_paths)

        if not test_connection:
            msg = (
                "Đã tự động lưu API key & cấu hình."
                if self.llm_api_key
                else "Đã tự động lưu cấu hình."
            )
            return {
                **self.get_llm_status(),
                "saved": saved,
                "test_ok": bool(self.llm_api_key),
                "test_message": msg,
            }

        test_ok = False
        test_msg = "Chưa nhập API key"
        if self.llm_api_key:
            avail, list_err = self._list_models(timeout=10)
            if list_err:
                test_msg = f"{list_err} (Đã tự động lưu cấu hình.)" if saved else list_err
                self.llm_last_error = list_err
            else:
                test_ok = True
                self.llm_last_error = None
                shown = avail[:8]
                save_note = " (Đã tự động lưu bền vững.)" if saved else ""
                test_msg = f"Kết nối thành công! Models sẵn có: {', '.join(shown) if shown else self.llm_model}{save_note}"
                if avail and self.llm_model not in avail:
                    suggestion = self._pick_available_model(avail)
                    if suggestion:
                        test_msg += (
                            f" Lưu ý: model '{self.llm_model}' không có trong danh sách, "
                            f"nên dùng '{suggestion}'."
                        )

        return {**self.get_llm_status(), "saved": saved, "test_ok": test_ok, "test_message": test_msg}

    def retrain_from_openml(self) -> Dict[str, Any]:
        """Tải dữ liệu mới nhất từ OpenML Open API (credit-g) và huấn luyện lại toàn bộ 4 mô hình."""
        data = fetch_openml("credit-g", version=1, as_frame=True)
        df_new = data.frame
        target_data_dir = self.writable_dir / "data"
        target_data_dir.mkdir(parents=True, exist_ok=True)
        self.data_path = target_data_dir / "german_credit.csv"
        df_new.to_csv(self.data_path, index=False)

        self.df, self.X, self.y, self.num_cols, self.cat_cols = load_and_prepare_data(self.data_path)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, stratify=self.y, random_state=RANDOM_STATE
        )
        self.results_df, self.fitted_pipelines = evaluate_models(
            self.X_train, self.X_test, self.y_train, self.y_test, self.num_cols, self.cat_cols
        )
        self.best_test_model = self.results_df.iloc[0]["Model"]
        ensemble_df = self.results_df[self.results_df["Model"].isin(["Random Forest", "XGBoost"])]
        self.default_model = ensemble_df.sort_values("CV ROC-AUC (mean)", ascending=False).iloc[0]["Model"]

        self._init_explainers()
        self._compute_global_summary()
        self.applicant_profiles = self._build_applicant_profiles()
        return {
            "status": "ok",
            "source": "OpenML Open Data API (dataset: credit-g, v1)",
            "rows": int(len(self.df)),
            "metrics_table": self.results_df.round(4).to_dict(orient="records"),
        }

    def _init_explainers(self):
        """Khởi tạo SHAP và LIME explainer cho từng mô hình."""
        for name, pipe in self.fitted_pipelines.items():
            prep = pipe.named_steps["preprocessor"]
            clf = pipe.named_steps["classifier"]
            enc_names = list(prep.get_feature_names_out())
            self.feature_names_map[name] = enc_names

            X_train_enc = prep.transform(self.X_train)
            if name == "Logistic Regression":
                self.shap_explainers[name] = shap.LinearExplainer(clf, X_train_enc)
            else:
                self.shap_explainers[name] = shap.TreeExplainer(clf)

            self.lime_explainers[name] = lime.lime_tabular.LimeTabularExplainer(
                training_data=X_train_enc,
                feature_names=enc_names,
                class_names=["Tín dụng tốt (0)", "Rủi ro (1)"],
                mode="classification",
                random_state=RANDOM_STATE,
            )

    def _build_applicant_profiles(self) -> Dict[int, Dict[str, str]]:
        """Tạo hồ sơ định danh khách hàng đồng bộ theo row_id (chỉ hiển thị nghiệp vụ, không đưa vào ML)."""
        profiles: Dict[int, Dict[str, str]] = {}
        rng = np.random.default_rng(RANDOM_STATE)
        today = datetime.strptime(get_realtime_info()["date_iso"], "%Y-%m-%d").date()
        current_year = today.year
        for idx in self.df.index:
            row = self.df.loc[idx]
            is_female = "female" in str(row["personal_status"]).lower()
            surname = _MALE_SURNAMES[int(rng.integers(0, len(_MALE_SURNAMES)))]
            given = (
                _FEMALE_GIVEN[int(rng.integers(0, len(_FEMALE_GIVEN)))]
                if is_female
                else _MALE_GIVEN[int(rng.integers(0, len(_MALE_GIVEN)))]
            )
            full_name = f"{surname} {given}"
            birth_year = max(1950, min(current_year - 18, current_year - int(row["age"])))
            prov = f"{int(rng.integers(1, 96)):03d}"
            g_digit = ("2" if is_female else "1") if birth_year < 2000 else ("4" if is_female else "3")
            cccd = f"{prov}{g_digit}{birth_year % 100:02d}{int(idx):04d}{int(rng.integers(10, 99))}"
            phone_prefix = ["091", "098", "090", "038", "086", "093"][int(idx) % 6]
            phone = f"{phone_prefix}{int(rng.integers(100, 999))}{int(idx):04d}"[:10]
            email = f"{_ascii_slug(full_name)}.{int(idx)}@gmail.com"
            address = _ADDRESSES[int(rng.integers(0, len(_ADDRESSES)))]
            sub_date = today - timedelta(days=int(rng.integers(0, 121)))
            profiles[int(idx)] = {
                "application_code": f"HS-{int(idx):04d}",
                "full_name": full_name,
                "cccd": cccd,
                "phone": phone,
                "email": email,
                "address": address,
                "submitted_date": sub_date.strftime("%Y-%m-%d"),
            }
        return profiles

    def _compute_global_summary(self):
        """Tính bảng đặc trưng quan trọng và luật cây để hiển thị trên tab Global XAI."""
        pipe = self.fitted_pipelines[self.default_model]
        perm = permutation_importance(
            pipe, self.X_test, self.y_test, n_repeats=10, random_state=RANDOM_STATE, scoring="roc_auc"
        )
        self.perm_table = (
            pd.DataFrame(
                {
                    "feature": self.X.columns,
                    "label_vi": [FEATURE_LABELS_VI.get(c, c) for c in self.X.columns],
                    "importance": perm.importances_mean,
                    "std": perm.importances_std,
                }
            )
            .sort_values("importance", ascending=False)
            .to_dict(orient="records")
        )

        tree_pipe = self.fitted_pipelines["Decision Tree"]
        tree_feats = list(tree_pipe.named_steps["preprocessor"].get_feature_names_out())
        self.tree_rules = export_text(
            tree_pipe.named_steps["classifier"], feature_names=tree_feats, max_depth=3
        )

        log_pipe = self.fitted_pipelines["Logistic Regression"]
        log_feats = list(log_pipe.named_steps["preprocessor"].get_feature_names_out())
        coefs = log_pipe.named_steps["classifier"].coef_[0]
        odds_df = pd.DataFrame(
            {"feature": log_feats, "coef": coefs, "odds_ratio": np.exp(coefs)}
        ).sort_values("coef", ascending=False)
        self.top_odds_increase = odds_df.head(6).round(4).to_dict(orient="records")
        self.top_odds_decrease = odds_df.tail(6).sort_values("coef").round(4).to_dict(orient="records")

    def _map_encoded_to_original_feature(self, enc_name: str) -> str:
        """Ánh xạ tên cột sau One-Hot Encoding về tên đặc trưng gốc ban đầu."""
        if enc_name in self.num_cols:
            return enc_name
        # Sắp xếp giảm dần theo độ dài để tránh khớp nhầm prefix
        for col in sorted(self.cat_cols, key=len, reverse=True):
            if enc_name.startswith(col + "_"):
                return col
        return enc_name

    def _coerce_applicant_df(self, applicant: Dict[str, Any]) -> pd.DataFrame:
        """Chuẩn hóa kiểu dữ liệu 1 hồ sơ đầu vào thành DataFrame đúng schema."""
        default_row = self.X_test.iloc[0].to_dict()
        clean = {}
        for col in self.X.columns:
            val = applicant.get(col, default_row[col])
            if col in self.num_cols:
                clean[col] = float(val)
            else:
                clean[col] = str(val)
        return pd.DataFrame([clean], columns=self.X.columns)

    def _format_value_vi(self, col: str, val: Any) -> str:
        if col in self.num_cols:
            num = float(val)
            return f"{int(num):,}" if num.is_integer() else f"{num:,.2f}"
        return VALUE_LABELS_VI.get(col, {}).get(str(val), str(val))

    def predict_and_explain(
        self, applicant: Dict[str, Any], model_name: str = None, include_lime: bool = True
    ) -> Dict[str, Any]:
        """Chấm điểm 1 hồ sơ khách hàng và sinh giải thích SHAP, LIME, ngôn ngữ tự nhiên & What-If."""
        if not model_name or model_name not in self.fitted_pipelines:
            model_name = self.default_model

        row_df = self._coerce_applicant_df(applicant)
        pipe = self.fitted_pipelines[model_name]
        prep = pipe.named_steps["preprocessor"]
        clf = pipe.named_steps["classifier"]

        prob_bad = float(pipe.predict_proba(row_df)[0, 1])
        credit_score = int(round(850 - prob_bad * 550))
        if prob_bad < 0.35:
            risk_level = "Thấp"
            decision = "Phê duyệt"
            badge = "approved"
        elif prob_bad < 0.50:
            risk_level = "Trung bình"
            decision = "Cần thẩm định thêm"
            badge = "review"
        else:
            risk_level = "Cao"
            decision = "Từ chối / Yêu cầu tài sản bổ sung"
            badge = "rejected"

        # Tính SHAP
        X_enc = prep.transform(row_df)
        enc_names = self.feature_names_map[model_name]
        explainer = self.shap_explainers[model_name]
        sv = explainer.shap_values(X_enc)

        if isinstance(sv, list):
            # SHAP cũ trả list theo từng lớp
            shap_vec = np.asarray(sv[1])[0]
            base_val = float(np.asarray(explainer.expected_value)[1])
        elif np.asarray(sv).ndim == 3:
            # RandomForest / DecisionTree trả shape (1, n_features, 2)
            shap_vec = np.asarray(sv)[0, :, 1]
            ev = np.asarray(explainer.expected_value)
            base_val = float(ev[1] if ev.ndim > 0 else ev)
        else:
            shap_vec = np.asarray(sv)[0]
            ev = np.asarray(explainer.expected_value)
            base_val = float(ev.item() if ev.size == 1 else ev[0])

        # Gom SHAP theo 20 đặc trưng gốc để người dùng nghiệp vụ đọc cực kỳ dễ hiểu
        grouped_shap: Dict[str, float] = {c: 0.0 for c in self.X.columns}
        for enc_name, s_val in zip(enc_names, shap_vec):
            orig = self._map_encoded_to_original_feature(enc_name)
            grouped_shap[orig] += float(s_val)

        shap_items = []
        raw_row = row_df.iloc[0].to_dict()
        for col, s_val in grouped_shap.items():
            shap_items.append(
                {
                    "feature": col,
                    "label_vi": FEATURE_LABELS_VI.get(col, col),
                    "raw_value": raw_row[col],
                    "value_vi": self._format_value_vi(col, raw_row[col]),
                    "shap_value": round(s_val, 5),
                }
            )
        shap_items.sort(key=lambda d: abs(d["shap_value"]), reverse=True)

        # LIME
        lime_items = []
        if include_lime:
            lime_exp = self.lime_explainers[model_name].explain_instance(
                X_enc[0], clf.predict_proba, num_features=8
            )
            for cond, weight in lime_exp.as_list():
                lime_items.append({"condition": cond, "weight": round(float(weight), 5)})

        # Sinh giải thích ngôn ngữ tự nhiên
        risk_up = [d for d in shap_items if d["shap_value"] > 0][:3]
        risk_down = [d for d in shap_items if d["shap_value"] < 0][:3]
        if prob_bad >= 0.50:
            summary_lead = f"Hồ sơ bị xếp mức rủi ro CAO ({prob_bad:.1%}, điểm tín dụng {credit_score}/850)."
        elif prob_bad >= 0.35:
            summary_lead = f"Hồ sơ ở mức rủi ro TRUNG BÌNH ({prob_bad:.1%}, điểm tín dụng {credit_score}/850), nên kiểm tra thêm chứng từ thu nhập."
        else:
            summary_lead = f"Hồ sơ đạt mức AN TOÀN ({prob_bad:.1%}, điểm tín dụng {credit_score}/850), đủ điều kiện phê duyệt."

        # Mô phỏng What-If (Counterfactual đơn giản & có ý nghĩa nghiệp vụ)
        what_if_suggestions = self._generate_what_if(row_df, pipe, prob_bad)

        space_note = (
            "Xác suất" if model_name in ["Random Forest", "Decision Tree"] else "Log-Odds"
        )
        base_prob = (
            base_val if space_note == "Xác suất" else _sigmoid(base_val)
        )

        # Dữ liệu chuỗi cộng dồn (Waterfall Cascade) từ mức nền -> đầu ra
        top_wf = shap_items[:7]
        rest_sum = sum(d["shap_value"] for d in shap_items[7:])
        waterfall_steps = []
        cursor = float(base_val)
        for d in top_wf:
            nxt = cursor + d["shap_value"]
            waterfall_steps.append(
                {
                    "label": f"{d['label_vi']}: {d['value_vi']}",
                    "delta": round(d["shap_value"], 5),
                    "start": round(cursor, 5),
                    "end": round(nxt, 5),
                }
            )
            cursor = nxt
        if abs(rest_sum) > 1e-5:
            waterfall_steps.append(
                {
                    "label": f"{len(shap_items) - 7} yếu tố khác",
                    "delta": round(rest_sum, 5),
                    "start": round(cursor, 5),
                    "end": round(cursor + rest_sum, 5),
                }
            )

        # Chỉ số Radar 5 chiều sức khỏe tài chính (0 = yếu, 100 = rất tốt)
        chk_map = {"<0": 20, "0<=X<200": 55, ">=200": 90, "no checking": 85}
        sav_map = {"<100": 25, "100<=X<500": 50, "500<=X<1000": 75, ">=1000": 95, "no known savings": 60}
        hist_map = {
            "delayed previously": 25,
            "all paid": 60,
            "no credits/all paid": 45,
            "existing paid": 70,
            "critical/other existing credit": 85,
        }
        dur_score = max(10, min(100, round(100 - (float(raw_row["duration"]) - 4) / 68 * 90)))
        amt_score = max(10, min(100, round(100 - (float(raw_row["credit_amount"]) - 250) / 18000 * 90)))
        radar_profile = [
            {"axis": "Tài khoản TT", "applicant": chk_map.get(str(raw_row["checking_status"]), 50), "good_avg": 72, "bad_avg": 38},
            {"axis": "Kỳ hạn ngắn", "applicant": dur_score, "good_avg": 78, "bad_avg": 60},
            {"axis": "Hạn mức vừa", "applicant": amt_score, "good_avg": 85, "bad_avg": 74},
            {"axis": "Tiết kiệm", "applicant": sav_map.get(str(raw_row["savings_status"]), 50), "good_avg": 52, "bad_avg": 35},
            {"axis": "Lịch sử TD", "applicant": hist_map.get(str(raw_row["credit_history"]), 50), "good_avg": 75, "bad_avg": 58},
        ]

        return {
            "model": model_name,
            "prob_bad": round(prob_bad, 4),
            "prob_good": round(1.0 - prob_bad, 4),
            "credit_score": credit_score,
            "risk_level": risk_level,
            "decision": decision,
            "badge": badge,
            "shap_space": space_note,
            "base_value": round(base_val, 4),
            "base_prob": round(base_prob, 4),
            "shap_features": shap_items[:12],
            "waterfall_steps": waterfall_steps,
            "radar_profile": radar_profile,
            "risk_up": risk_up,
            "risk_down": risk_down,
            "summary_lead": summary_lead,
            "lime_features": lime_items,
            "what_if": what_if_suggestions,
        }

    def _generate_what_if(self, row_df: pd.DataFrame, pipe, base_prob: float) -> List[Dict[str, Any]]:
        """Thử nghiệm các điều chỉnh thực tế để xem mức giảm xác suất rủi ro."""
        candidates = []
        row = row_df.iloc[0]

        scenarios = []
        if float(row["duration"]) > 18:
            scenarios.append(("Giảm thời hạn vay xuống 12 tháng", {"duration": 12.0}))
        if float(row["duration"]) > 24:
            scenarios.append(("Giảm thời hạn vay xuống 18 tháng", {"duration": 18.0}))
        if float(row["credit_amount"]) > 2500:
            new_amt = round(float(row["credit_amount"]) * 0.6, 0)
            scenarios.append((f"Giảm số tiền vay 40% (còn {int(new_amt):,} DM)", {"credit_amount": new_amt}))
        if str(row["checking_status"]) == "<0":
            scenarios.append(("Tất toán âm, nâng tài khoản thanh toán lên >= 200 DM", {"checking_status": ">=200"}))
        if str(row["savings_status"]) in ["<100", "no known savings"]:
            scenarios.append(("Bổ sung sổ tiết kiệm >= 500 DM", {"savings_status": "500<=X<1000"}))
        if str(row["other_parties"]) == "none":
            scenarios.append(("Bổ sung người bảo lãnh (guarantor)", {"other_parties": "guarantor"}))

        # Kịch bản kết hợp nếu đang rủi ro cao
        if base_prob >= 0.50 and float(row["duration"]) > 18 and float(row["credit_amount"]) > 2500:
            new_amt = round(float(row["credit_amount"]) * 0.6, 0)
            scenarios.append(
                (
                    f"Kết hợp: vay 12 tháng + giảm khoản vay còn {int(new_amt):,} DM",
                    {"duration": 12.0, "credit_amount": new_amt},
                )
            )

        for label, updates in scenarios:
            mod_df = row_df.copy()
            for k, v in updates.items():
                mod_df.loc[:, k] = v
            new_prob = float(pipe.predict_proba(mod_df)[0, 1])
            delta = new_prob - base_prob
            if delta < -0.01:
                candidates.append(
                    {
                        "action": label,
                        "new_prob_bad": round(new_prob, 4),
                        "delta": round(delta, 4),
                        "flips_to_approve": new_prob < 0.50 and base_prob >= 0.50,
                    }
                )

        candidates.sort(key=lambda x: x["new_prob_bad"])
        return candidates[:4]

    def get_metadata(self) -> Dict[str, Any]:
        """Trả về schema form, danh sách preset mẫu và kết quả đánh giá toàn cục."""
        # Chọn các hồ sơ mẫu thực tế từ tập Test
        rf_pipe = self.fitted_pipelines[self.default_model]
        probs = rf_pipe.predict_proba(self.X_test)[:, 1]
        hi_pos = int(np.argmax(probs))
        lo_pos = int(np.argmin(probs))
        mid_pos = int(np.argmin(np.abs(probs - 0.45)))

        def row_to_dict(pos: int) -> Dict[str, Any]:
            r = self.X_test.iloc[pos].to_dict()
            for k in self.num_cols:
                r[k] = float(r[k])
            return r

        presets = [
            {
                "id": "high_risk",
                "name": f"Hồ sơ Rủi ro Cao (#{self.X_test.index[hi_pos]})",
                "desc": f"Khách hàng: {self.applicant_profiles[int(self.X_test.index[hi_pos])]['full_name']} • Thực tế: Nợ xấu | RF: {probs[hi_pos]:.1%}",
                "data": row_to_dict(hi_pos),
                "profile": self.applicant_profiles[int(self.X_test.index[hi_pos])],
            },
            {
                "id": "medium_risk",
                "name": f"Hồ sơ Cần Thẩm định (#{self.X_test.index[mid_pos]})",
                "desc": f"Khách hàng: {self.applicant_profiles[int(self.X_test.index[mid_pos])]['full_name']} • Vùng ranh giới | RF: {probs[mid_pos]:.1%}",
                "data": row_to_dict(mid_pos),
                "profile": self.applicant_profiles[int(self.X_test.index[mid_pos])],
            },
            {
                "id": "low_risk",
                "name": f"Hồ sơ An toàn (#{self.X_test.index[lo_pos]})",
                "desc": f"Khách hàng: {self.applicant_profiles[int(self.X_test.index[lo_pos])]['full_name']} • Thực tế: Tốt | RF: {probs[lo_pos]:.1%}",
                "data": row_to_dict(lo_pos),
                "profile": self.applicant_profiles[int(self.X_test.index[lo_pos])],
            },
        ]

        fields = []
        for col in self.X.columns:
            if col in self.num_cols:
                fields.append(
                    {
                        "name": col,
                        "label": FEATURE_LABELS_VI.get(col, col),
                        "type": "number",
                        "min": float(self.X[col].min()),
                        "max": float(self.X[col].max()),
                        "default": float(self.X[col].median()),
                    }
                )
            else:
                opts = [
                    {"value": v, "label": VALUE_LABELS_VI.get(col, {}).get(v, v)}
                    for v in self.X[col].unique().tolist()
                ]
                fields.append(
                    {
                        "name": col,
                        "label": FEATURE_LABELS_VI.get(col, col),
                        "type": "select",
                        "options": opts,
                        "default": str(self.X[col].mode()[0]),
                    }
                )

        return {
            "default_model": self.default_model,
            "best_test_model": self.best_test_model,
            "models": list(self.fitted_pipelines.keys()),
            "metrics_table": self.results_df.round(4).to_dict(orient="records"),
            "presets": presets,
            "fields": fields,
            "perm_table": self.perm_table[:10],
            "tree_rules": self.tree_rules,
            "top_odds_increase": self.top_odds_increase,
            "top_odds_decrease": self.top_odds_decrease,
            "dataset_info": {
                "total": int(len(self.df)),
                "train": int(len(self.X_train)),
                "test": int(len(self.X_test)),
                "good_count": int((self.y == 0).sum()),
                "bad_count": int((self.y == 1).sum()),
            },
            "server_time": get_realtime_info(),
            "llm_status": self.get_llm_status(),
        }

    def get_random_test_sample(self) -> Dict[str, Any]:
        """Lấy ngẫu nhiên 1 hồ sơ từ tập kiểm tra kèm thông tin người nộp và nhãn thực tế."""
        pos = int(np.random.randint(0, len(self.X_test)))
        idx = int(self.X_test.index[pos])
        r = self.X_test.iloc[pos].to_dict()
        for k in self.num_cols:
            r[k] = float(r[k])
        return {
            "index": idx,
            "actual": "Rủi ro (bad)" if self.y_test.iloc[pos] == 1 else "Tốt (good)",
            "data": r,
            "profile": self.applicant_profiles.get(idx, {}),
        }

    def score_batch_df(self, df_in: pd.DataFrame, model_name: str = None, limit: int = 50) -> Dict[str, Any]:
        """Chấm điểm hàng loạt hồ sơ kèm thông tin người nộp từ DataFrame."""
        if not model_name or model_name not in self.fitted_pipelines:
            model_name = self.default_model

        pipe = self.fitted_pipelines[model_name]
        work_df = df_in.copy()
        actual_col = work_df["class"].tolist() if "class" in work_df.columns else None
        for col in self.X.columns:
            if col not in work_df.columns:
                work_df[col] = self.X[col].mode()[0] if col in self.cat_cols else float(self.X[col].median())
        X_sub = work_df[self.X.columns].copy()
        for col in self.num_cols:
            X_sub[col] = X_sub[col].astype(float)

        probs = pipe.predict_proba(X_sub)[:, 1]
        rows = []
        for i in range(min(limit, len(X_sub))):
            p = float(probs[i])
            decision = "Phê duyệt" if p < 0.35 else ("Thẩm định" if p < 0.50 else "Từ chối")
            row_dict = X_sub.iloc[i].to_dict()
            rid = int(X_sub.index[i])
            if "full_name" in work_df.columns:
                # File CSV tải lên có cột định danh riêng -> ưu tiên dùng thông tin người nộp từ file
                raw_row = work_df.iloc[i]

                def _cell(name: str, default: str = "-") -> str:
                    if name not in work_df.columns:
                        return default
                    val = raw_row.get(name)
                    if pd.isna(val) or str(val).strip() == "":
                        return default
                    return str(val).strip()

                prof = {
                    "application_code": _cell("application_code", f"HS-{i + 1:04d}"),
                    "full_name": _cell("full_name", f"Khách hàng #{i + 1}"),
                    "cccd": _cell("cccd"),
                    "phone": _cell("phone"),
                    "email": _cell("email"),
                    "address": _cell("address"),
                    "submitted_date": _cell("submitted_date", get_realtime_info()["date_iso"]),
                }
            else:
                prof = self.applicant_profiles.get(
                    rid,
                    {
                        "application_code": f"HS-{rid:04d}",
                        "full_name": str(work_df.iloc[i].get("full_name", f"Khách hàng #{rid}")),
                        "cccd": str(work_df.iloc[i].get("cccd", "-")),
                        "phone": str(work_df.iloc[i].get("phone", "-")),
                        "email": str(work_df.iloc[i].get("email", "-")),
                        "address": str(work_df.iloc[i].get("address", "-")),
                        "submitted_date": str(work_df.iloc[i].get("submitted_date", get_realtime_info()["date_iso"])),
                    },
                )
            rows.append(
                {
                    "row_id": rid,
                    "application_code": prof["application_code"],
                    "full_name": prof["full_name"],
                    "cccd": prof["cccd"],
                    "phone": prof["phone"],
                    "email": prof.get("email", "-"),
                    "address": prof["address"],
                    "submitted_date": prof["submitted_date"],
                    "purpose_vi": VALUE_LABELS_VI["purpose"].get(str(row_dict["purpose"]), str(row_dict["purpose"])),
                    "job_vi": VALUE_LABELS_VI["job"].get(str(row_dict["job"]), str(row_dict["job"])),
                    "checking_status": str(row_dict["checking_status"]),
                    "duration": float(row_dict["duration"]),
                    "credit_amount": float(row_dict["credit_amount"]),
                    "age": float(row_dict["age"]),
                    "prob_bad": round(p, 4),
                    "credit_score": int(round(850 - p * 550)),
                    "decision": decision,
                    "actual": actual_col[i] if actual_col is not None else "-",
                    "raw_data": row_dict,
                    "profile": prof,
                }
            )

        return {
            "model": model_name,
            "total_scored": int(len(X_sub)),
            "high_risk_count": int((probs >= 0.50).sum()),
            "review_count": int(((probs >= 0.35) & (probs < 0.50)).sum()),
            "approved_count": int((probs < 0.35).sum()),
            "rows": rows,
        }

    def _parse_what_if_from_text(self, text_lower: str) -> Dict[str, Any]:
        """Trích xuất các giả định What-If từ câu hỏi tiếng Việt tự nhiên."""
        updates: Dict[str, Any] = {}
        dur_m = re.search(r"(?:thời hạn|kỳ hạn|duration)[^\d]{0,18}(\d+)", text_lower)
        if not dur_m:
            dur_m = re.search(r"(\d+)\s*tháng", text_lower)
        if dur_m:
            val = float(dur_m.group(1))
            if 4 <= val <= 72:
                updates["duration"] = val

        amt_m = re.search(r"(?:vay|số tiền|khoản vay|hạn mức|amount)[^\d]{0,18}(\d[\d.,]*)", text_lower)
        if amt_m and "tháng" not in text_lower[amt_m.start():amt_m.end() + 8]:
            raw_num = amt_m.group(1).replace(".", "").replace(",", "")
            if raw_num.isdigit():
                val = float(raw_num)
                if 250 <= val <= 20000:
                    updates["credit_amount"] = val

        age_m = re.search(r"(?:tuổi|age)[^\d]{0,12}(\d+)", text_lower)
        if age_m:
            val = float(age_m.group(1))
            if 18 <= val <= 80:
                updates["age"] = val

        if "bảo lãnh" in text_lower or "guarantor" in text_lower:
            updates["other_parties"] = "guarantor"
        if "tiết kiệm" in text_lower and any(k in text_lower for k in ["tăng", "lên", "1000", "500", "nhiều"]):
            updates["savings_status"] = ">=1000" if "1000" in text_lower else "500<=X<1000"
        if any(k in text_lower for k in ["tài khoản dương", "tài khoản >= 200", "nâng tài khoản", "tất toán âm"]):
            updates["checking_status"] = ">=200"
        elif "không dùng tài khoản" in text_lower or "no checking" in text_lower:
            updates["checking_status"] = "no checking"

        return updates

    def _call_open_llm_api(
        self,
        user_msg: str,
        base_res: Dict[str, Any],
        applicant: Dict[str, Any],
        model_name: str,
        profile: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Gọi OpenAI-compatible API (Google Gemini / xAI Grok / Groq / OpenRouter / Ollama) kèm ngữ cảnh thời gian thực, danh mục và SHAP/LIME."""
        if not (self.use_external_llm and self.llm_api_key):
            return None, None

        rt = get_realtime_info()
        pipe_cur = self.fitted_pipelines[model_name]
        all_probs = pipe_cur.predict_proba(self.X)[:, 1]
        approved_cnt = int((all_probs < 0.35).sum())
        review_cnt = int(((all_probs >= 0.35) & (all_probs < 0.50)).sum())
        rejected_cnt = int((all_probs >= 0.50).sum())
        total_cnt = int(len(self.df))
        actual_good_cnt = int((self.y == 0).sum())
        actual_bad_cnt = int((self.y == 1).sum())
        top_perm_summary = "\n".join(
            f"- {p_item['label_vi']} ({p_item['feature']}): giảm ROC-AUC={p_item['importance']:.4f}"
            for p_item in self.perm_table[:5]
        )

        p = profile or {}
        default_row = self.X_test.iloc[0].to_dict()
        profile_summary = "\n".join(
            [
                f"- Mã hồ sơ: {p.get('application_code') or 'HS-NEW'}",
                f"- Họ và tên người nộp: {p.get('full_name') or 'Chưa có thông tin'}",
                f"- CCCD/CMND: {p.get('cccd') or '-'}",
                f"- Số điện thoại: {p.get('phone') or '-'}",
                f"- Email: {p.get('email') or '-'}",
                f"- Địa chỉ: {p.get('address') or '-'}",
                f"- Ngày nộp hồ sơ: {p.get('submitted_date') or '-'}",
            ]
        )
        all_features_summary = "\n".join(
            f"- {FEATURE_LABELS_VI.get(col, col)} ({col}): "
            f"{self._format_value_vi(col, applicant.get(col, default_row[col]))}"
            for col in self.X.columns
        )

        shap_summary = "\n".join(
            f"- {d['label_vi']} = {d['value_vi']}: SHAP = {d['shap_value']:+.4f}"
            for d in base_res["shap_features"][:8]
        )
        lime_summary = "\n".join(
            f"- {d['condition']}: weight = {d['weight']:+.4f}"
            for d in base_res["lime_features"][:5]
        )
        wf_summary = "\n".join(
            f"- {w['action']} -> P(bad) mới {w['new_prob_bad']:.1%} (giảm {abs(w['delta']*100):.1f}%)"
            for w in base_res["what_if"]
        ) or "- Không có gợi ý bổ sung."
        bench_summary = "\n".join(
            f"- {r['Model']}: Test ROC-AUC={r['Test ROC-AUC']:.4f}, CV={r['CV ROC-AUC (mean)']:.4f}, Recall(Bad)={r['Recall (Bad)']:.1%}"
            for r in self.results_df.to_dict(orient="records")
        )

        role_header = (
            "Bạn là Trợ lý AI Quản trị & Thẩm định Tín dụng CreditXAI (do Google Gemini phụ trách), "
            if self._is_gemini_base_url()
            else f"Bạn là Trợ lý AI Quản trị & Thẩm định Tín dụng CreditXAI ({self._provider_display_name()}), "
        )
        system_prompt = (
            role_header
            + "trả lời bằng tiếng Việt, ngắn gọn, chính xác, chuyên nghiệp và CHỈ sử dụng các thông tin, số liệu thật "
            "được cung cấp dưới đây (tuyệt đối không bịa số, tên, CCCD, SĐT, địa chỉ, email hay ngày giờ).\n"
            "Quy tắc bắt buộc:\n"
            "1. Khi người dùng hỏi ngày/giờ hiện tại, hôm nay, năm hiện tại hoặc thông tin thời gian thực, hãy trích chính xác "
            "từ mục 'THỜI GIAN THỰC TẾ HIỆN TẠI (ĐÃ ĐỒNG BỘ)'.\n"
            "2. Khi người dùng hỏi về người nộp hồ sơ / thông tin khách hàng / hồ sơ hiện tại, hãy trích đúng thông tin ở mục "
            "'THÔNG TIN NGƯỜI NỘP HỒ SƠ HIỆN TẠI' (kèm kết quả thẩm định nếu phù hợp). Không được trả lời là không có thông tin.\n"
            "3. Khi người dùng hỏi danh sách chi tiết nhiều hồ sơ ngoài hồ sơ hiện tại, hãy nêu số liệu tổng quan chính xác từ mục "
            "'TỔNG QUAN DANH MỤC' và gợi ý hỏi 'Danh sách hồ sơ được phê duyệt', 'Danh sách hồ sơ bị từ chối' hoặc "
            "'Thống kê hồ sơ phê duyệt và từ chối' để hệ thống xuất bảng đầy đủ; không tự bịa danh sách.\n"
            "4. Trả lời có cấu trúc rõ ràng (gạch đầu dòng/bảng khi cần), nêu rõ P(bad), điểm tín dụng và các yếu tố SHAP/LIME liên quan.\n\n"
            "THỜI GIAN THỰC TẾ HIỆN TẠI (ĐÃ ĐỒNG BỘ):\n"
            f"- Thời gian Việt Nam: {rt['formatted_vi']}\n"
            f"- Ngày chuẩn ISO: {rt['date_iso']} | Múi giờ: {rt['timezone']}\n"
            f"- Nguồn đồng bộ: {rt['source']} ({rt['synced_from']})\n\n"
            f"TỔNG QUAN DANH MỤC ({total_cnt} hồ sơ - German Credit, mô hình {model_name}):\n"
            f"- Nhãn thực tế: {actual_good_cnt} Tốt ({actual_good_cnt/total_cnt:.1%}) | {actual_bad_cnt} Nợ xấu ({actual_bad_cnt/total_cnt:.1%})\n"
            f"- Dự đoán mô hình {model_name}: {approved_cnt} Phê duyệt (<35%) | {review_cnt} Cần thẩm định (35–50%) | {rejected_cnt} Từ chối (>=50%)\n"
            f"- Top 5 yếu tố quan trọng toàn cục (Permutation Importance):\n{top_perm_summary}\n\n"
            f"Mô hình đang chọn: {model_name}\n"
            f"Kết quả hồ sơ hiện tại: Quyết định={base_res['decision']}, Mức rủi ro={base_res['risk_level']}, "
            f"P(bad)={base_res['prob_bad']:.2%}, Điểm tín dụng={base_res['credit_score']}/850, Nền={base_res['base_prob']:.1%}\n\n"
            f"THÔNG TIN NGƯỜI NỘP HỒ SƠ HIỆN TẠI:\n{profile_summary}\n\n"
            f"TOÀN BỘ 20 ĐẶC TRƯNG CỦA HỒ SƠ HIỆN TẠI:\n{all_features_summary}\n\n"
            f"Top đóng góp SHAP:\n{shap_summary}\n\n"
            f"Top điều kiện LIME:\n{lime_summary}\n\n"
            f"Mô phỏng What-If:\n{wf_summary}\n\n"
            f"Bảng so sánh 4 mô hình (German Credit - {total_cnt} hồ sơ):\n{bench_summary}"
        )

        is_gemini = self._is_gemini_base_url()
        payload: Dict[str, Any] = {
            "model": self.llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.2,
            "max_tokens": 1400 if is_gemini else 700,
        }
        # Tối ưu reasoning theo nhà cung cấp để phản hồi nhanh và không bị cắt vì max_tokens
        if self._is_xai_base_url():
            if self.llm_model.startswith("grok-4.3"):
                payload["reasoning_effort"] = "none"
            elif self.llm_model.startswith(("grok-4.5", "grok-4.6", "grok-4.7")):
                payload["reasoning_effort"] = "low"
        elif "api.groq.com" in self.llm_base_url.lower() and "gpt-oss" in self.llm_model.lower():
            # Groq GPT-OSS mặc định reasoning mạnh, có thể "ăn" hết max_tokens khiến content rỗng
            payload["reasoning_effort"] = "low"

        content, err, code, err_body = self._openai_chat_completion(payload)

        # Gemini: tự thử model dự phòng khi gặp 404/429/503 hoặc nội dung rỗng
        if not content and is_gemini:
            should_retry = (
                self._is_model_not_found_error(code, err_body)
                or code in (429, 503)
                or (err == "API trả về nội dung rỗng")
            )
            if should_retry:
                orig_model = self.llm_model
                permanent_404 = self._is_model_not_found_error(code, err_body)
                candidates = [m for m in self._PREFERRED_GEMINI_MODELS if m != orig_model][:2]
                for fb_model in candidates:
                    payload["model"] = fb_model
                    fb_content, fb_err, fb_code, fb_body = self._openai_chat_completion(payload)
                    if fb_content:
                        self.llm_model = fb_model
                        if permanent_404:
                            self._save_env_config()
                        self.llm_last_error = None
                        return fb_content, None
                    err, code, err_body = fb_err, fb_code, fb_body

        # xAI Grok model cũ/ngừng hỗ trợ: tự dò model chat khả dụng rồi thử lại 1 lần
        if err and self._is_model_not_found_error(code, err_body) and self._is_xai_base_url():
            avail, _ = self._list_models(timeout=8)
            fallback = self._pick_available_model(avail)
            if fallback and fallback != self.llm_model:
                self.llm_model = fallback
                payload["model"] = fallback
                content, err, code, err_body = self._openai_chat_completion(payload)
                if content:
                    self._save_env_config()

        if content:
            self.llm_last_error = None
            return content, None
        self.llm_last_error = err
        return None, err

    def _openai_chat_completion(
        self, payload: Dict[str, Any], timeout: int = 45
    ) -> Tuple[Optional[str], Optional[str], Optional[int], str]:
        """Gửi yêu cầu /chat/completions và trả về (nội dung, lỗi tiếng Việt, mã HTTP, body lỗi gốc)."""
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.llm_base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.llm_api_key}",
                "User-Agent": "CreditXAI/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choices = data.get("choices") or []
            message = (choices[0].get("message") or {}) if choices else {}
            content = str(message.get("content") or "").strip()
            if not content:
                return None, "API trả về nội dung rỗng", None, ""
            return content, None, None, ""
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")
            return None, self._parse_http_error_vi(e.code, err_body), e.code, err_body
        except Exception as e:
            return None, f"Không kết nối được API mở ({e})", None, ""

    def _query_dataset_from_text(
        self, msg_l: str, model_name: str
    ) -> Optional[Tuple[str, List[int]]]:
        """Truy vấn trực tiếp trên bộ dữ liệu 1.000 hồ sơ và dự đoán của mô hình."""
        list_words = [
            "danh sách", "hồ sơ nào", "những hồ sơ", "các hồ sơ", "liệt kê",
            "tìm hồ sơ", "xem hồ sơ", "bao nhiêu hồ sơ", "có mấy", "top ", "thống kê",
            "tỷ lệ nợ xấu", "tỷ lệ rủi ro", "cao nhất", "thấp nhất", "lớn nhất",
            "đếm số", "cơ cấu", "tổng số hồ sơ", "hồ sơ đã", "hồ sơ được", "hồ sơ bị",
            "hồ sơ duyệt", "hồ sơ từ chối",
        ]
        is_list_query = any(k in msg_l for k in list_words)
        # Tránh bắt nhầm câu hỏi giải thích hồ sơ đang mở ("hồ sơ này", "tại sao...")
        if any(k in msg_l for k in ["hồ sơ này", "hồ sơ hiện tại", "đang xét"]):
            return None
        asks_explain = any(k in msg_l for k in ["tại sao", "vì sao", "nguyên nhân", "giải thích"])
        has_list_word = any(
            k in msg_l
            for k in [
                "danh sách", "liệt kê", "thống kê", "bao nhiêu", "có mấy",
                "những hồ sơ", "các hồ sơ", "hồ sơ nào", "top ", "đếm", "cơ cấu",
            ]
        )
        if asks_explain and not has_list_word:
            return None
        if not is_list_query:
            return None

        work = self.df.copy()
        pipe = self.fitted_pipelines[model_name]
        work["prob_bad"] = pipe.predict_proba(self.X)[:, 1]
        filters_applied = []

        # Nhãn thực tế (chỉ áp dụng khi hỏi rõ "nợ xấu"/"bad", "tín dụng tốt"/"good")
        if any(k in msg_l for k in ["nợ xấu", "vỡ nợ", "thực tế xấu", "nhãn xấu", "bad"]):
            work = work[work["class"] == "bad"]
            filters_applied.append("Nhãn thực tế = Nợ xấu (bad)")
        elif any(k in msg_l for k in ["tín dụng tốt", "hồ sơ tốt", "an toàn", "thực tế tốt", "nhãn tốt", "good"]):
            work = work[work["class"] == "good"]
            filters_applied.append("Nhãn thực tế = Tốt (good)")

        if any(k in msg_l for k in ["đã trả đúng hạn", "trả đúng hạn", "đang trả đúng hạn"]):
            work = work[work["credit_history"].isin(["existing paid", "all paid", "no credits/all paid"])]
            filters_applied.append("Lịch sử = Đang/đã trả đúng hạn (existing paid / all paid)")
        elif any(k in msg_l for k in ["chậm trả", "trễ hạn"]):
            work = work[work["credit_history"] == "delayed previously"]
            filters_applied.append("Lịch sử = Từng chậm trả")

        if any(k in msg_l for k in ["tài khoản âm", "số dư âm", "<0"]):
            work = work[work["checking_status"] == "<0"]
            filters_applied.append("Tài khoản TT = Số dư âm (<0)")
        elif any(k in msg_l for k in ["không có tài khoản", "không dùng tài khoản", "no checking"]):
            work = work[work["checking_status"] == "no checking"]
            filters_applied.append("Tài khoản TT = Không dùng tài khoản")

        if "mua xe" in msg_l or "xe mới" in msg_l or "xe cũ" in msg_l:
            work = work[work["purpose"].isin(["new car", "used car"])]
            filters_applied.append("Mục đích = Mua xe")
        elif "kinh doanh" in msg_l:
            work = work[work["purpose"] == "business"]
            filters_applied.append("Mục đích = Kinh doanh")
        elif "giáo dục" in msg_l or "học" in msg_l:
            work = work[work["purpose"] == "education"]
            filters_applied.append("Mục đích = Giáo dục")

        if "thất nghiệp" in msg_l:
            work = work[work["employment"] == "unemployed"]
            filters_applied.append("Việc làm = Thất nghiệp")
        if "bảo lãnh" in msg_l:
            work = work[work["other_parties"] == "guarantor"]
            filters_applied.append("Có người bảo lãnh")

        # Bộ lọc số: vay trên X / dưới X / thời hạn trên X tháng / tuổi dưới X
        amt_gt = re.search(r"(?:vay|số tiền)[^\d]{0,12}(?:trên|lớn hơn|>)[^\d]{0,6}(\d[\d.,]*)", msg_l)
        if amt_gt:
            v = float(amt_gt.group(1).replace(".", "").replace(",", ""))
            work = work[work["credit_amount"] > v]
            filters_applied.append(f"Số tiền vay > {int(v):,} DM")
        amt_lt = re.search(r"(?:vay|số tiền)[^\d]{0,12}(?:dưới|nhỏ hơn|<)[^\d]{0,6}(\d[\d.,]*)", msg_l)
        if amt_lt:
            v = float(amt_lt.group(1).replace(".", "").replace(",", ""))
            work = work[work["credit_amount"] < v]
            filters_applied.append(f"Số tiền vay < {int(v):,} DM")

        dur_gt = re.search(r"(?:thời hạn|kỳ hạn)[^\d]{0,12}(?:trên|lớn hơn|>)[^\d]{0,6}(\d+)", msg_l)
        if dur_gt:
            v = float(dur_gt.group(1))
            work = work[work["duration"] > v]
            filters_applied.append(f"Thời hạn > {int(v)} tháng")

        age_lt = re.search(r"tuổi[^\d]{0,10}(?:dưới|<)[^\d]{0,5}(\d+)", msg_l)
        if age_lt:
            v = float(age_lt.group(1))
            work = work[work["age"] < v]
            filters_applied.append(f"Tuổi < {int(v)}")

        # Lọc theo quyết định của mô hình (Phê duyệt / Cần thẩm định / Từ chối)
        asks_approved = (
            any(k in msg_l for k in ["phê duyệt", "được duyệt", "đã duyệt", "chấp thuận", "approved", "đủ điều kiện"])
            and not any(k in msg_l for k in ["chưa được duyệt", "không được duyệt", "chưa phê duyệt", "không phê duyệt"])
        )
        asks_rejected = any(k in msg_l for k in ["từ chối", "bị từ chối", "loại hồ sơ", "rejected"])
        asks_review = any(k in msg_l for k in ["cần thẩm định", "thẩm định thêm", "vùng thẩm định", "review"])
        asks_decision_stats = (
            any(k in msg_l for k in ["thống kê", "cơ cấu", "tổng số hồ sơ", "bao nhiêu hồ sơ", "có mấy hồ sơ", "đếm"])
            and (asks_approved or asks_rejected or asks_review or "quyết định" in msg_l or "duyệt" in msg_l)
        )

        if asks_decision_stats or (asks_approved and asks_rejected):
            return self._decision_stats_reply(work, model_name, filters_applied)

        decision_filter = None
        if asks_approved:
            decision_filter = "approved"
        elif asks_rejected:
            decision_filter = "rejected"
        elif asks_review:
            decision_filter = "review"

        if decision_filter == "approved":
            work = work[work["prob_bad"] < 0.35]
            filters_applied.append("Quyết định mô hình = Phê duyệt (P(bad) < 35%)")
        elif decision_filter == "review":
            work = work[(work["prob_bad"] >= 0.35) & (work["prob_bad"] < 0.50)]
            filters_applied.append("Quyết định mô hình = Cần thẩm định thêm (35% ≤ P(bad) < 50%)")
        elif decision_filter == "rejected":
            work = work[work["prob_bad"] >= 0.50]
            filters_applied.append("Quyết định mô hình = Từ chối (P(bad) ≥ 50%)")

        if len(work) == 0:
            desc = " • ".join(filters_applied) if filters_applied else "các điều kiện bạn nêu"
            return f"Không tìm thấy hồ sơ nào thỏa mãn đồng thời các điều kiện trong 1.000 hồ sơ ({desc}).", []

        if "lớn nhất" in msg_l or "vay nhiều" in msg_l:
            work = work.sort_values("credit_amount", ascending=False)
        elif (
            "thấp nhất" in msg_l
            or "an toàn" in msg_l
            or "tín dụng tốt" in msg_l
            or decision_filter == "approved"
            or (
                any(k in msg_l for k in ["đã trả đúng hạn", "trả đúng hạn", "đang trả đúng hạn"])
                and not any(k in msg_l for k in ["nợ xấu", "rủi ro", "cao nhất", "bad"])
            )
        ):
            work = work.sort_values("prob_bad", ascending=True)
        else:
            work = work.sort_values("prob_bad", ascending=False)

        total_matched = len(work)
        bad_rate = (work["class"] == "bad").mean() * 100
        avg_amt = work["credit_amount"].mean()
        avg_dur = work["duration"].mean()

        filter_desc = " • ".join(filters_applied) if filters_applied else "Toàn bộ tập dữ liệu"
        lines = [
            f"**Kết quả truy vấn dữ liệu ({filter_desc}):**",
            f"- Tìm thấy **{total_matched}/1.000** hồ sơ ({total_matched/10:.1f}%), tỷ lệ nợ xấu thực tế trong nhóm: **{bad_rate:.1f}%**, "
            f"vay TB **{avg_amt:,.0f} DM** / **{avg_dur:.1f} tháng**.",
            f"- **Top {min(6, total_matched)} hồ sơ tiêu biểu kèm thông tin người nộp (theo mô hình {model_name}):**",
        ]

        quick_ids = []
        top_rows = work.head(6)
        for idx, r in top_rows.iterrows():
            rid = int(idx)
            quick_ids.append(rid)
            prof = self.applicant_profiles.get(rid, {})
            lbl_vi = "Nợ xấu" if r["class"] == "bad" else "Tốt"
            decision_vi = "Phê duyệt" if r["prob_bad"] < 0.35 else ("Thẩm định" if r["prob_bad"] < 0.50 else "Từ chối")
            purp_vi = VALUE_LABELS_VI["purpose"].get(str(r["purpose"]), str(r["purpose"]))
            lines.append(
                f"  • {self._format_profile_line(rid, prof)}\n"
                f"    Dự đoán: **{decision_vi}** (`P(bad)={r['prob_bad']:.1%}`) | Thực tế: *{lbl_vi}* | "
                f"Vay `{int(r['credit_amount']):,} DM` ({int(r['duration'])} tháng) | {purp_vi}"
            )
        lines.append("\n👉 *Bấm vào mã `#ID` bên dưới (hoặc gõ `xem #ID`) để mở đầy đủ thông tin người nộp & SHAP/LIME.*")
        return "\n".join(lines), quick_ids

    def _format_profile_line(self, rid: int, prof: Dict[str, Any]) -> str:
        """Định dạng 1 dòng thông tin người nộp hồ sơ đầy đủ để hiển thị trong câu trả lời Chatbot."""
        name_str = prof.get("full_name", f"KH #{rid}")
        return (
            f"**#{rid} — {name_str}** "
            f"(Mã HS `{prof.get('application_code', f'HS-{rid:04d}')}` | CCCD `{prof.get('cccd', '-')}` | "
            f"SĐT `{prof.get('phone', '-')}` | Địa chỉ: {prof.get('address', '-')})"
        )

    def _decision_stats_reply(
        self, work: pd.DataFrame, model_name: str, filters_applied: List[str]
    ) -> Tuple[str, List[int]]:
        """Thống kê số hồ sơ Phê duyệt / Cần thẩm định / Từ chối kèm ví dụ có thông tin người nộp."""
        total = len(work)
        if total == 0:
            desc = " • ".join(filters_applied) if filters_applied else "các điều kiện bạn nêu"
            return f"Không tìm thấy hồ sơ nào thỏa mãn đồng thời các điều kiện trong 1.000 hồ sơ ({desc}).", []
        probs = work["prob_bad"]
        approved = work[probs < 0.35]
        review = work[(probs >= 0.35) & (probs < 0.50)]
        rejected = work[probs >= 0.50]
        filter_desc = " • ".join(filters_applied) if filters_applied else "Toàn bộ 1.000 hồ sơ"
        lines = [
            f"**Thống kê quyết định theo mô hình {model_name} ({filter_desc}):**",
            f"- **Tổng số hồ sơ:** {total}",
            f"- **Phê duyệt (P(bad) < 35%):** {len(approved)} hồ sơ ({len(approved)/total:.1%})",
            f"- **Cần thẩm định thêm (35%–50%):** {len(review)} hồ sơ ({len(review)/total:.1%})",
            f"- **Từ chối / yêu cầu tài sản bổ sung (≥ 50%):** {len(rejected)} hồ sơ ({len(rejected)/total:.1%})",
            f"- **Tỷ lệ nợ xấu thực tế trong nhóm:** {(work['class'] == 'bad').mean():.1%}",
        ]
        quick_ids: List[int] = []
        for title, subset in [
            ("Phê duyệt", approved.sort_values("prob_bad", ascending=True).head(4)),
            ("Từ chối", rejected.sort_values("prob_bad", ascending=False).head(4)),
        ]:
            if len(subset) == 0:
                continue
            lines.append(f"\n**Hồ sơ {title} tiêu biểu (kèm thông tin người nộp):**")
            for idx, r in subset.iterrows():
                rid = int(idx)
                quick_ids.append(rid)
                prof = self.applicant_profiles.get(rid, {})
                purp_vi = VALUE_LABELS_VI["purpose"].get(str(r["purpose"]), str(r["purpose"]))
                lines.append(
                    f"  • {self._format_profile_line(rid, prof)}\n"
                    f"    P(bad)={r['prob_bad']:.1%} | Vay `{int(r['credit_amount']):,} DM` ({int(r['duration'])} tháng) | {purp_vi}"
                )
        lines.append("\n👉 *Bấm `Xem #ID` bên dưới hoặc gõ `xem #ID` để mở hồ sơ đầy đủ (SHAP/LIME/What-If).*")
        return "\n".join(lines), quick_ids

    def _explain_feature_insight(self, msg_l: str) -> Optional[str]:
        """Trả lời sâu khi người dùng hỏi về ảnh hưởng của một đặc trưng cụ thể."""
        if "mục đích" in msg_l or "purpose" in msg_l:
            grp = (
                self.df.groupby("purpose")["class"]
                .agg(total="count", bad_rate=lambda s: (s == "bad").mean() * 100)
                .sort_values("bad_rate", ascending=False)
            )
            top_bad = ", ".join(
                f"**{VALUE_LABELS_VI['purpose'].get(k, k)}** (`{r['bad_rate']:.1f}%`, {int(r['total'])} hồ sơ)"
                for k, r in grp.head(3).iterrows()
            )
            low_bad = ", ".join(
                f"**{VALUE_LABELS_VI['purpose'].get(k, k)}** (`{r['bad_rate']:.1f}%`, {int(r['total'])} hồ sơ)"
                for k, r in grp.tail(3).iterrows()
            )
            return (
                "**Phân tích rủi ro theo Mục đích vay (`purpose`) trên 1.000 hồ sơ:**\n"
                f"- Nhóm tỷ lệ nợ xấu **cao nhất**: {top_bad}.\n"
                f"- Nhóm tỷ lệ nợ xấu **thấp nhất**: {low_bad}."
            )

        if any(k in msg_l for k in ["tài khoản thanh toán", "tài khoản vãng lai", "checking"]):
            grp = (
                self.df.groupby("checking_status")["class"]
                .agg(total="count", bad_rate=lambda s: (s == "bad").mean() * 100)
                .sort_values("bad_rate", ascending=False)
            )
            rows = [
                f"  • **{VALUE_LABELS_VI['checking_status'].get(k, k)}**: nợ xấu `{r['bad_rate']:.1f}%` ({int(r['total'])} hồ sơ)"
                for k, r in grp.iterrows()
            ]
            return "**Ảnh hưởng của Tài khoản thanh toán (`checking_status` — yếu tố số 1 trong mô hình):**\n" + "\n".join(rows)

        if any(k in msg_l for k in ["thời hạn", "kỳ hạn", "duration", "tuổi", "age", "số tiền vay"]):
            good_df = self.df[self.df["class"] == "good"]
            bad_df = self.df[self.df["class"] == "bad"]
            return (
                "**So sánh các biến số chính giữa nhóm Tín dụng Tốt và Nợ xấu (1.000 hồ sơ):**\n"
                f"- **Thời hạn vay (`duration`):** Nhóm tốt TB `{good_df['duration'].mean():.1f} tháng` vs nhóm nợ xấu TB **`{bad_df['duration'].mean():.1f} tháng`** (càng dài rủi ro càng cao).\n"
                f"- **Số tiền vay (`credit_amount`):** Nhóm tốt TB `{good_df['credit_amount'].mean():,.0f} DM` vs nhóm nợ xấu TB **`{bad_df['credit_amount'].mean():,.0f} DM`**.\n"
                f"- **Tuổi khách hàng (`age`):** Nhóm tốt TB `{good_df['age'].mean():.1f} tuổi` vs nhóm nợ xấu TB `{bad_df['age'].mean():.1f} tuổi`."
            )
        return None

    @staticmethod
    def _is_profile_question(msg_l: str) -> bool:
        """Nhận diện câu hỏi về thông tin người nộp / hồ sơ khách hàng hiện tại."""
        if any(
            k in msg_l
            for k in [
                "danh sách", "nhiều hồ sơ", "các hồ sơ", "những hồ sơ", "hồ sơ nào",
                "thống kê", "bao nhiêu hồ sơ", "cơ cấu",
            ]
        ):
            return False
        return any(
            k in msg_l
            for k in [
                "người nộp", "chủ hồ sơ", "ai nộp", "thông tin cá nhân", "thông tin khách hàng",
                "thông tin hồ sơ", "hồ sơ khách hàng", "tên gì", "tên khách hàng", "số điện thoại",
                "cccd", "cmnd", "email", "địa chỉ", "ngày nộp", "mã hồ sơ", "khách hàng này là ai",
            ]
        )

    def _profile_info_reply(
        self,
        base_res: Dict[str, Any],
        model_name: str,
        profile: Optional[Dict[str, Any]] = None,
        applicant: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Trả lời chính xác thông tin người nộp hồ sơ hiện tại (không phụ thuộc API ngoài)."""
        p = profile or {}
        lines = [
            f"**Thông tin Người nộp Hồ sơ hiện tại ({p.get('application_code') or 'HS-NEW'}):**",
            f"- **Họ và tên:** {p.get('full_name') or 'Chưa có thông tin'}",
            f"- **CCCD/CMND:** `{p.get('cccd') or '-'}` | **SĐT:** `{p.get('phone') or '-'}`",
            f"- **Email:** `{p.get('email') or '-'}` | **Ngày nộp:** `{p.get('submitted_date') or '-'}`",
            f"- **Địa chỉ:** {p.get('address') or '-'}",
        ]
        if applicant:
            default_row = self.X_test.iloc[0].to_dict()
            lines.append(
                "- **Khoản vay đề nghị:** "
                f"{self._format_value_vi('credit_amount', applicant.get('credit_amount', default_row['credit_amount']))} DM | "
                f"Thời hạn {self._format_value_vi('duration', applicant.get('duration', default_row['duration']))} tháng | "
                f"Mục đích: {self._format_value_vi('purpose', applicant.get('purpose', default_row['purpose']))} | "
                f"Tuổi: {self._format_value_vi('age', applicant.get('age', default_row['age']))}"
            )
        lines.append(
            f"- **Kết quả thẩm định ({model_name}):** **{base_res['decision']}** "
            f"(`P(bad)={base_res['prob_bad']:.2%}`, Điểm tín dụng `{base_res['credit_score']}/850`, Mức rủi ro: {base_res['risk_level']})."
        )
        lines.append(
            "*(Lưu ý Fairness AI: Thông tin định danh cá nhân chỉ dùng cho nghiệp vụ quản lý & in phiếu, không đưa vào mô hình ML để tránh thiên vị.)*"
        )
        return "\n".join(lines)

    def _local_chat_reply(
        self, msg_l: str, base_res: Dict[str, Any], model_name: str, profile: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, List[int]]:
        """Bộ trả lời XAI nội bộ thông minh: truy vấn dữ liệu, kiến thức đề tài và giải thích cục bộ."""
        # 0. Hỏi thời gian thực tế hiện tại (fallback nội bộ)
        if any(k in msg_l for k in ["hôm nay", "ngày mấy", "mấy giờ", "thời gian hiện tại", "bây giờ là", "năm nào", "thời gian thực"]):
            rt = get_realtime_info()
            return (
                f"**Thời gian thực tế hiện tại (đã đồng bộ):**\n"
                f"- **{rt['formatted_vi']}**\n"
                f"- Ngày ISO: `{rt['date_iso']}` | Múi giờ: `{rt['timezone']}`\n"
                f"- Nguồn đồng bộ: `{rt['source']}` ({rt['synced_from']})",
                [],
            )

        # 0a. Hỏi thông tin người nộp của hồ sơ hiện tại
        if self._is_profile_question(msg_l):
            return self._profile_info_reply(base_res, model_name, profile), []

        # 0b. Hỏi kiến thức đề tài / quy trình huấn luyện / lý do dùng XAI & metric (dành cho trả lời bài môn học)
        if any(k in msg_l for k in ["đề tài", "mục tiêu", "bài toán này", "giới thiệu hệ thống", "tổng quan"]):
            return (
                "**Tổng quan Đề tài: Đánh giá Rủi ro Tín dụng bằng Học máy Có khả năng Giải thích (XAI)**\n"
                "- **Bài toán:** Dự báo xác suất khách hàng vỡ nợ/nợ xấu (`bad = 1`, 30%) so với tín dụng tốt (`good = 0`, 70%) trên bộ chuẩn **Statlog German Credit (`1.000` hồ sơ, `20` đặc trưng)**.\n"
                "- **Điểm nhấn khoa học:** Giải quyết bài toán đánh đổi giữa mô hình hộp trắng (*Logistic Regression, Decision Tree*) và mô hình hộp đen hiệu năng cao (*Random Forest, XGBoost*) bằng hệ sinh thái **XAI toàn diện**:\n"
                "  • **Global XAI:** Odds Ratio, Decision Tree Rules, Permutation Importance, Partial Dependence Plot (PDP), SHAP Beeswarm.\n"
                "  • **Local XAI:** SHAP Waterfall cộng dồn, LIME Local Surrogate và mô phỏng **What-If Counterfactual**.\n"
                "- **Fairness (Công bằng AI):** Tách riêng thông tin định danh người nộp (Họ tên, CCCD, SĐT, Địa chỉ) khỏi tập đặc trưng huấn luyện.",
                [],
            )

        if any(k in msg_l for k in ["quy trình", "huấn luyện", "train", "tiền xử lý", "chia tập", "pipeline"]):
            return (
                "**Quy trình Tiền xử lý & Huấn luyện Mô hình trong Hệ thống:**\n"
                "1. **Nạp & làm sạch dữ liệu:** Tập `german_credit.csv` (`1.000` mẫu, `20` đặc trưng đầu vào, `0` giá trị thiếu), ánh xạ `bad -> 1`, `good -> 0`.\n"
                "2. **Chia tập phân tầng (`Stratified Split 80/20`):** `800` mẫu Train và `200` mẫu Test giữ nguyên tỷ lệ `70/30`.\n"
                "3. **Tiền xử lý theo kiến trúc mô hình (`ColumnTransformer`):**\n"
                "   • Biến phân loại (`13` cột): `OneHotEncoder(handle_unknown='ignore')`.\n"
                "   • Biến số (`7` cột): `StandardScaler` cho *Logistic Regression*; giữ nguyên đơn vị gốc (`passthrough`) cho các mô hình cây (*Decision Tree, Random Forest, XGBoost*) để luật cây và SHAP/LIME đọc trực tiếp bằng tháng/DM.\n"
                "4. **Xử lý mất cân bằng lớp:** Dùng `class_weight='balanced'` và `scale_pos_weight = 700/300`.\n"
                "5. **Đánh giá:** 5-fold Stratified Cross-Validation + Test Set theo `ROC-AUC`, `PR-AUC`, `F1`, `Recall`, `Brier Score`.",
                [],
            )

        if any(k in msg_l for k in ["tại sao dùng xai", "vì sao dùng xai", "fairness", "thiên vị", "hộp đen", "bảo mật", "phân biệt", "tại sao dùng roc", "sao không dùng accuracy"]):
            return (
                "**Lý do chọn Chỉ số Đánh giá & Học máy Có khả năng Giải thích (XAI):**\n"
                "- **Vì sao không chỉ nhìn Accuracy?** Dữ liệu mất cân bằng (`70%` tốt / `30%` xấu). Một mô hình đoán tất cả đều tốt vẫn đạt Accuracy `70%` nhưng bỏ sót 100% nợ xấu (`Recall = 0`). Do đó cần **ROC-AUC**, **PR-AUC** và **Recall (Bad)** (Logistic Regression đạt Recall `80.0%`).\n"
                "- **Vì sao cần XAI trong ngân hàng?** Theo chuẩn quản trị rủi ro tín dụng, nhân viên phải giải thích được *tại sao từ chối* cho khách hàng và kiểm tra xem mô hình có thiên vị theo tuổi tác/giới tính không (Fairness AI).",
                [],
            )

        # 1. Truy vấn danh sách / thống kê trên tập 1.000 hồ sơ
        ds_ans = self._query_dataset_from_text(msg_l, model_name)
        if ds_ans is not None:
            return ds_ans

        # 2. Yếu tố ảnh hưởng mạnh nhất (Global XAI) — bắt linh hoạt mọi cách hỏi tiếng Việt
        asks_global_factors = (
            any(k in msg_l for k in ["quan trọng nhất", "ảnh hưởng mạnh", "tác động mạnh", "chi phối", "toàn cục", "global", "permutation", "odds"])
            or (
                any(k in msg_l for k in ["yếu tố", "đặc trưng", "tiêu chí", "biến nào"])
                and any(k in msg_l for k in ["ảnh hưởng", "tác động", "quan trọng", "mạnh", "chính", "gây rủi ro", "quyết định"])
            )
        )
        if asks_global_factors and "hồ sơ này" not in msg_l:
            top_perm = "\n".join(
                f"  {i}. **{p['label_vi']}** (`{p['feature']}`): giảm ROC-AUC `{p['importance']:.4f}`"
                for i, p in enumerate(self.perm_table[:5], 1)
            )
            chk_bad = (self.df[self.df["checking_status"] == "<0"]["class"] == "bad").mean() * 100
            chk_no = (self.df[self.df["checking_status"] == "no checking"]["class"] == "bad").mean() * 100
            dur_bad = self.df[self.df["class"] == "bad"]["duration"].mean()
            dur_good = self.df[self.df["class"] == "good"]["duration"].mean()
            return (
                "**Những yếu tố ảnh hưởng mạnh nhất đến rủi ro tín dụng (Global XAI trên 1.000 hồ sơ):**\n"
                f"- **Xếp hạng theo Permutation Importance (mức giảm ROC-AUC khi xáo trộn biến):**\n{top_perm}\n"
                "- **Ý nghĩa thực tế từ dữ liệu & Logistic Odds Ratio:**\n"
                f"  • **Tài khoản thanh toán (`checking_status`)** mạnh nhất: nhóm số dư âm `<0` có tỷ lệ nợ xấu **`{chk_bad:.1f}%`** (OR=`1.86`), trong khi `no checking` chỉ **`{chk_no:.1f}%`** (OR=`0.37`).\n"
                f"  • **Thời hạn vay (`duration`) & Khoản vay (`credit_amount`)**: nhóm nợ xấu vay trung bình **`{dur_bad:.1f} tháng`** so với `{dur_good:.1f} tháng` ở nhóm tốt.\n"
                "  • **Mục đích học tập (`purpose_education`, OR=`2.61`)** và **Tiết kiệm `<100` (OR=`1.79`)** làm tăng mạnh xác suất rủi ro.",
                [],
            )

        # 3. Hỏi chi tiết theo từng đặc trưng (mục đích vay, tuổi, tài khoản...)
        if any(k in msg_l for k in ["ảnh hưởng", "tác động", "thế nào", "rủi ro nhất", "quan trọng không"]) and "hồ sơ này" not in msg_l:
            feat_ans = self._explain_feature_insight(msg_l)
            if feat_ans:
                return feat_ans, []

        # 4. Đề xuất cải thiện hồ sơ hiện tại (Counterfactual)
        if any(k in msg_l for k in ["làm sao", "cách nào", "cải thiện", "được duyệt", "gợi ý", "khắc phục", "what-if", "what if"]):
            wf = base_res["what_if"]
            if not wf:
                return (
                    f"Hồ sơ hiện tại đã có xác suất rủi ro thấp (**{base_res['prob_bad']:.1%}**, "
                    f"khuyến nghị: **{base_res['decision']}**) nên không cần điều chỉnh thêm.",
                    [],
                )
            lines = [
                f"Để giảm rủi ro từ **{base_res['prob_bad']:.1%}** (mô hình **{model_name}**), dưới đây là các phương án What-If hiệu quả nhất:"
            ]
            for idx, item in enumerate(wf, 1):
                flip = " ✅ *(Đủ điều kiện xem xét duyệt)*" if item["flips_to_approve"] else ""
                lines.append(
                    f"{idx}. **{item['action']}** → P(bad) còn **{item['new_prob_bad']:.1%}** "
                    f"(giảm {abs(item['delta']*100):.1f}%){flip}"
                )
            return "\n".join(lines), []

        # 5. So sánh SHAP vs LIME
        if any(k in msg_l for k in ["shap", "lime", "khác nhau", "xai là gì", "khớp"]):
            top_shap = base_res["shap_features"][:3]
            top_lime = base_res["lime_features"][:3]
            shap_txt = ", ".join(
                f"`{d['label_vi']}` ({'+' if d['shap_value']>0 else ''}{d['shap_value']:.4f})"
                for d in top_shap
            )
            lime_txt = ", ".join(
                f"`{d['condition']}` ({'+' if d['weight']>0 else ''}{d['weight']:.4f})"
                for d in top_lime
            )
            return (
                f"**Đối chiếu SHAP và LIME trên hồ sơ hiện tại ({model_name}):**\n"
                f"- **SHAP (Shapley Values):** Tính đóng góp chính xác theo lý thuyết trò chơi từ mức nền `{base_res['base_prob']:.1%}` lên `{base_res['prob_bad']:.1%}`. "
                f"Top 3 yếu tố theo SHAP: {shap_txt}.\n"
                f"- **LIME (Local Surrogate):** Xấp xỉ mô hình bằng hồi quy tuyến tính cục bộ quanh lân cận hồ sơ. "
                f"Top 3 điều kiện theo LIME: {lime_txt}.\n"
                f"👉 Khi cả SHAP và LIME cùng chỉ ra chung nhóm nguyên nhân, độ tin cậy của lời giải thích cho khách hàng rất cao.",
                [],
            )

        # 6. So sánh các mô hình
        if any(k in msg_l for k in ["so sánh", "mô hình nào", "tốt nhất", "hiệu năng", "roc", "auc", "accuracy"]):
            lines = ["**Kết quả đánh giá 4 mô hình trên bộ German Credit (800 train / 200 test):**"]
            for r in self.results_df.to_dict(orient="records"):
                lines.append(
                    f"- **{r['Model']}**: Test ROC-AUC = `{r['Test ROC-AUC']:.4f}`, "
                    f"CV 5-fold = `{r['CV ROC-AUC (mean)']:.4f}`, Recall(Bad) = `{r['Recall (Bad)']:.1%}`"
                )
            lines.append(
                "\n💡 *Nhận xét:* **Logistic Regression** đạt Test ROC-AUC cao nhất (`0.8058`) và giải thích trực tiếp qua Odds Ratio; "
                "**Random Forest** (`0.7927`) và **XGBoost** (`0.7902`) ổn định nhất trên Cross-Validation và được giải thích bằng SHAP/LIME."
            )
            return "\n".join(lines), []

        # 7. Giải thích hồ sơ hiện tại (chỉ kích hoạt khi hỏi rõ về hồ sơ đang mở / tại sao / vì sao)
        if any(k in msg_l for k in ["tại sao", "vì sao", "nguyên nhân", "giải thích", "hồ sơ này", "hiện tại", "đánh giá như vậy", "bị từ chối", "được duyệt", "phân tích"]):
            up_lines = [
                f"  • **{d['label_vi']}** = `{d['value_vi']}` (SHAP `{d['shap_value']:+.4f}`)"
                for d in base_res["risk_up"]
            ] or ["  • Không có yếu tố đẩy rủi ro đáng kể."]
            down_lines = [
                f"  • **{d['label_vi']}** = `{d['value_vi']}` (SHAP `{d['shap_value']:+.4f}`)"
                for d in base_res["risk_down"]
            ] or ["  • Không có yếu tố kéo giảm rủi ro đáng kể."]
            lime_top = base_res["lime_features"][0] if base_res["lime_features"] else None
            lime_note = (
                f"\n- **Kiểm chứng chéo bằng LIME:** Điều kiện nổi bật nhất là `{lime_top['condition']}` (trọng số `{lime_top['weight']:+.4f}`)."
                if lime_top
                else ""
            )
            return (
                f"**Giải thích chi tiết hồ sơ hiện tại ({model_name}):**\n"
                f"- **Kết luận:** {base_res['decision']} — Xác suất vỡ nợ **{base_res['prob_bad']:.2%}** (Điểm tín dụng **{base_res['credit_score']}/850**, mức nền `{base_res['base_prob']:.1%}`).\n"
                f"- **Các yếu tố làm TĂNG rủi ro (SHAP dương):**\n" + "\n".join(up_lines) + "\n"
                f"- **Các yếu tố giúp GIẢM rủi ro (SHAP âm):**\n" + "\n".join(down_lines) + lime_note,
                [],
            )

        return (
            f"Tôi chưa nhận diện đúng câu hỏi cụ thể của bạn, nhưng có thể trả lời chính xác theo dữ liệu thật cho các nhóm câu hỏi sau "
            f"(đang xét mô hình **{model_name}**, hồ sơ hiện tại P(bad)=**{base_res['prob_bad']:.2%}**):\n"
            f"- **Thông tin người nộp:** *\"Thông tin người nộp hồ sơ này là ai?\"*, *\"Khoản vay đề nghị của khách hàng này?\"*\n"
            f"- **Truy vấn dữ liệu & thống kê:** *\"Thống kê hồ sơ phê duyệt và từ chối\"*, *\"Danh sách hồ sơ được phê duyệt\"*, *\"Danh sách các hồ sơ nợ xấu\"*, *\"Hồ sơ nào đã trả đúng hạn\"*, *\"Bao nhiêu hồ sơ vay trên 10000\"*, *\"Xem #832\"*\n"
            f"- **Phân tích toàn cục:** *\"Những yếu tố nào ảnh hưởng mạnh nhất đến rủi ro tín dụng?\"*, *\"Mục đích vay nào rủi ro nhất?\"*\n"
            f"- **Giải thích & What-If hồ sơ hiện tại:** *\"Tại sao hồ sơ này bị từ chối?\"*, *\"Nếu giảm thời hạn xuống 12 tháng?\"*",
            [],
        )

    def chat_explain(
        self,
        message: str,
        applicant: Dict[str, Any],
        model_name: str = None,
        profile: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Xử lý hội thoại Chatbot XAI: kết hợp What-If nội bộ, truy vấn người nộp và API mở."""
        msg = (message or "").strip()
        msg_l = msg.lower()
        if not model_name or model_name not in self.fitted_pipelines:
            model_name = self.default_model

        switched_model = None
        for m in self.fitted_pipelines.keys():
            if m.lower() in msg_l and any(k in msg_l for k in ["chuyển", "dùng", "đổi", "thử mô hình", "chọn"]):
                model_name = m
                switched_model = m
                break

        idx_match = re.search(r"#(\d+)", msg_l)
        loaded_sample = None
        if idx_match:
            req_id = int(idx_match.group(1))
            if req_id in self.X.index:
                row = self.X.loc[req_id].to_dict()
                for k in self.num_cols:
                    row[k] = float(row[k])
                applicant = row
                profile = self.applicant_profiles.get(req_id, {})
                actual_lbl = "Rủi ro (bad)" if self.y.loc[req_id] == 1 else "Tốt (good)"
                loaded_sample = {
                    "index": req_id,
                    "actual": actual_lbl,
                    "data": row,
                    "profile": profile,
                }

        # Tìm hồ sơ theo tên người nộp nếu người dùng nhắc tên khách hàng
        if loaded_sample is None and any(k in msg_l for k in ["tìm ", "hồ sơ của", "khách hàng ", "xem hồ sơ"]):
            for rid, prof in self.applicant_profiles.items():
                if prof["full_name"].lower() in msg_l or prof["cccd"] in msg_l or prof["phone"] in msg_l:
                    row = self.X.loc[rid].to_dict()
                    for k in self.num_cols:
                        row[k] = float(row[k])
                    applicant = row
                    profile = prof
                    actual_lbl = "Rủi ro (bad)" if self.y.loc[rid] == 1 else "Tốt (good)"
                    loaded_sample = {"index": rid, "actual": actual_lbl, "data": row, "profile": prof}
                    break

        base_res = self.predict_and_explain(applicant, model_name=model_name, include_lime=True)
        suggestions = [
            "Tại sao hồ sơ này được đánh giá như vậy?",
            "Thông tin người nộp hồ sơ này là ai?",
            "Thống kê hồ sơ phê duyệt và từ chối",
            "Danh sách hồ sơ được phê duyệt",
            "Danh sách hồ sơ nợ xấu",
            "Những yếu tố nào ảnh hưởng mạnh nhất đến rủi ro?",
            "Quy trình huấn luyện và lý do dùng XAI?",
        ]

        # Ưu tiên xử lý trực tiếp lệnh mô phỏng What-If để trả kèm nút Áp dụng
        whatif_updates = self._parse_what_if_from_text(msg_l)
        if whatif_updates and any(k in msg_l for k in ["nếu", "giả sử", "thử", "giảm", "tăng", "sửa", "xuống", "lên", "bổ sung"]):
            mod_applicant = dict(applicant)
            mod_applicant.update(whatif_updates)
            new_res = self.predict_and_explain(mod_applicant, model_name=model_name, include_lime=False)
            delta_p = (new_res["prob_bad"] - base_res["prob_bad"]) * 100
            change_desc = ", ".join(
                f"{FEATURE_LABELS_VI.get(k, k)} → {self._format_value_vi(k, v)}"
                for k, v in whatif_updates.items()
            )
            trend = "giảm" if delta_p < 0 else "tăng"
            reply = (
                f"**Kết quả mô phỏng What-If ({model_name}):**\n"
                f"- Thay đổi giả định: **{change_desc}**\n"
                f"- Xác suất rủi ro P(bad): **{base_res['prob_bad']:.1%}** → **{new_res['prob_bad']:.1%}** "
                f"({trend} **{abs(delta_p):.2f}** điểm %)\n"
                f"- Điểm tín dụng: **{base_res['credit_score']}** → **{new_res['credit_score']}/850**\n"
                f"- Khuyến nghị mới: **{new_res['decision']}** (Mức rủi ro: **{new_res['risk_level']}**)."
            )
            return {
                "reply": reply,
                "suggestions": suggestions,
                "proposed_data": mod_applicant,
                "switched_model": switched_model,
                "loaded_sample": loaded_sample,
                "source": "Local What-If Simulator",
            }

        if loaded_sample and len(msg_l) < 35:
            p = loaded_sample.get("profile") or {}
            who = f" — **{p.get('full_name', '')}** (CCCD `{p.get('cccd', '-')}`, SĐT `{p.get('phone', '-')}`)" if p.get("full_name") else ""
            reply = (
                f"Đã nạp **Hồ sơ #{loaded_sample['index']}**{who}\n"
                f"- Nhãn thực tế: *{loaded_sample['actual']}* | Mô hình: **{model_name}**\n"
                f"- Xác suất vỡ nợ: **{base_res['prob_bad']:.2%}** | Điểm tín dụng: **{base_res['credit_score']}/850**\n"
                f"- Kết luận: **{base_res['decision']}**.\n"
                f"Bạn có thể hỏi tiếp: *\"Tại sao hồ sơ này bị đánh giá như vậy?\"*"
            )
            return {
                "reply": reply,
                "suggestions": suggestions,
                "switched_model": switched_model,
                "loaded_sample": loaded_sample,
                "source": "Local Sample Loader",
            }

        # Hỏi thông tin người nộp / hồ sơ khách hàng: trả lời chính xác trực tiếp, không phụ thuộc API ngoài
        if self._is_profile_question(msg_l):
            return {
                "reply": self._profile_info_reply(base_res, model_name, profile, applicant),
                "suggestions": suggestions,
                "switched_model": switched_model,
                "loaded_sample": loaded_sample,
                "source": "Hồ sơ Người nộp (Nội bộ)",
            }

        # Ưu tiên xử lý trực tiếp truy vấn dữ liệu (tránh bịa số liệu) và lệnh What-If
        ds_direct = self._query_dataset_from_text(msg_l, model_name)
        if ds_direct is not None:
            ds_reply, quick_ids = ds_direct
            return {
                "reply": ds_reply,
                "suggestions": suggestions,
                "quick_ids": quick_ids,
                "switched_model": switched_model,
                "loaded_sample": loaded_sample,
                "source": "Truy vấn Dữ liệu & Mô hình",
            }

        # Thử gọi API mở (ưu tiên Google Gemini / xAI Grok / OpenRouter / Groq / Ollama) nếu đã bật và có key
        active_model_before = self.llm_model
        api_reply, api_err = self._call_open_llm_api(msg, base_res, applicant, model_name, profile=profile)
        if api_reply:
            used_model = self.llm_model or active_model_before
            src_label = (
                f"Gemini Manager ({used_model})"
                if self._is_gemini_base_url()
                else f"Open API ({used_model})"
            )
            return {
                "reply": api_reply,
                "suggestions": suggestions,
                "switched_model": switched_model,
                "loaded_sample": loaded_sample,
                "source": src_label,
            }

        # Fallback về bộ giải thích nội bộ nếu không dùng API ngoài hoặc API gặp lỗi (vd 403 hết credit)
        local_reply, quick_ids = self._local_chat_reply(msg_l, base_res, model_name, profile=profile)

        return {
            "reply": local_reply,
            "suggestions": suggestions,
            "quick_ids": quick_ids,
            "switched_model": switched_model,
            "loaded_sample": loaded_sample,
            "api_notice": api_err,
            "source": "XAI Nội bộ (Fallback)" if api_err else "XAI Nội bộ",
        }
