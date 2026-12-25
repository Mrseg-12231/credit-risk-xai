const PRIMARY_FEATURES = new Set([
  "checking_status",
  "duration",
  "credit_amount",
  "savings_status",
  "credit_history",
  "purpose",
  "employment",
  "age",
]);

const TAB_TITLES = {
  "tab-scoring": "Thẩm định Tín dụng & Giải thích XAI",
  "tab-chat": "Trợ lý Chatbot AI Thẩm định Rủi ro",
  "tab-global": "So sánh Mô hình & Giải thích Toàn cục",
  "tab-batch": "Thẩm định Danh mục & Xuất Báo cáo CSV",
};

let APP_META = null;
let CURRENT_BATCH = null;
let CURRENT_BATCH_FILTER = "all";
let SLIDER_TIMER = null;
let SERVER_TIME_OFFSET_MS = 0;
let SERVER_TODAY = "";
let SERVER_TIME_SOURCE = "system_clock";
let SERVER_TIME_HOST = "";
let CLOCK_TIMER = null;
let CLOCK_RESYNC_TIMER = null;

function formatVnClock(dateObj) {
  try {
    const weekday = new Intl.DateTimeFormat("vi-VN", {
      timeZone: "Asia/Ho_Chi_Minh",
      weekday: "long",
    }).format(dateObj);
    const parts = new Intl.DateTimeFormat("en-GB", {
      timeZone: "Asia/Ho_Chi_Minh",
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
      hour12: false,
    }).formatToParts(dateObj);
    const get = (t) => parts.find((p) => p.type === t)?.value || "00";
    const dd = get("day");
    const mm = get("month");
    const yyyy = get("year");
    const hh = get("hour");
    const mi = get("minute");
    const ss = get("second");
    return {
      dateIso: `${yyyy}-${mm}-${dd}`,
      dateVi: `${dd}/${mm}/${yyyy}`,
      timeHms: `${hh}:${mi}:${ss}`,
      formatted: `${weekday}, ${dd}/${mm}/${yyyy} ${hh}:${mi}:${ss} (UTC+7)`,
    };
  } catch {
    const vn = new Date(dateObj.getTime() + 7 * 3600 * 1000);
    const pad = (n) => String(n).padStart(2, "0");
    const dateIso = `${vn.getUTCFullYear()}-${pad(vn.getUTCMonth() + 1)}-${pad(vn.getUTCDate())}`;
    const dateVi = `${pad(vn.getUTCDate())}/${pad(vn.getUTCMonth() + 1)}/${vn.getUTCFullYear()}`;
    const timeHms = `${pad(vn.getUTCHours())}:${pad(vn.getUTCMinutes())}:${pad(vn.getUTCSeconds())}`;
    return { dateIso, dateVi, timeHms, formatted: `${dateVi} ${timeHms} (UTC+7)` };
  }
}

function updateLiveClockUi() {
  const nowSynced = new Date(Date.now() + SERVER_TIME_OFFSET_MS);
  const f = formatVnClock(nowSynced);
  SERVER_TODAY = f.dateIso;
  const pill = document.getElementById("liveClockPill");
  if (pill) {
    pill.textContent = f.formatted;
    const isNet = SERVER_TIME_SOURCE === "network_http_sync";
    pill.classList.toggle("offline", !isNet);
    pill.title = isNet
      ? `Đã đồng bộ thời gian chuẩn qua ${SERVER_TIME_HOST || "HTTP Date"}`
      : "Đang dùng đồng hồ hệ thống (chưa đồng bộ mạng)";
  }
  const sideClock = document.getElementById("sidebarClockMeta");
  if (sideClock) {
    const srcTag = SERVER_TIME_SOURCE === "network_http_sync" ? "Đồng bộ mạng" : "Giờ OS";
    sideClock.textContent = `${f.dateVi} ${f.timeHms} • ${srcTag}`;
  }
}

function applyServerTime(serverTime) {
  if (!serverTime || !serverTime.epoch_ms) return;
  SERVER_TIME_OFFSET_MS = Number(serverTime.epoch_ms) - Date.now();
  SERVER_TODAY = serverTime.date_iso || SERVER_TODAY;
  SERVER_TIME_SOURCE = serverTime.source || "system_clock";
  SERVER_TIME_HOST = serverTime.synced_from || "";
  updateLiveClockUi();
}

async function syncServerTime(force = false) {
  try {
    const r = await fetch(force ? "/api/time?sync=1" : "/api/time", { cache: "no-store" });
    if (r.ok) {
      applyServerTime(await r.json());
    }
  } catch {
    updateLiveClockUi();
  }
}

function startLiveClock(initialServerTime = null) {
  if (initialServerTime) applyServerTime(initialServerTime);
  else updateLiveClockUi();
  if (CLOCK_TIMER) clearInterval(CLOCK_TIMER);
  CLOCK_TIMER = setInterval(updateLiveClockUi, 1000);
  if (CLOCK_RESYNC_TIMER) clearInterval(CLOCK_RESYNC_TIMER);
  CLOCK_RESYNC_TIMER = setInterval(() => syncServerTime(true), 10 * 60 * 1000);
}

function switchTab(tabId) {
  document.querySelectorAll(".nav-item").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabId);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === tabId);
  });
  const titleEl = document.getElementById("pageTitle");
  if (titleEl && TAB_TITLES[tabId]) titleEl.textContent = TAB_TITLES[tabId];
}

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, String(v)));
  if (text !== null) el.textContent = text;
  return el;
}

function renderScoreGauge(score, badge) {
  const wrap = document.getElementById("scoreGaugeSvg");
  wrap.innerHTML = "";
  const svg = svgEl("svg", { viewBox: "0 0 240 135", width: "235", height: "130" });

  // Nền cung tròn bán nguyệt (180 độ)
  const cx = 120, cy = 112, r = 84;
  const bgPath = `M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`;
  svg.appendChild(svgEl("path", { d: bgPath, fill: "none", stroke: "#e2e8f0", "stroke-width": "16", "stroke-linecap": "round" }));

  // Cung điểm số thực tế (300..850 -> 0..1)
  const ratio = Math.max(0.02, Math.min(1, (score - 300) / 550));
  const angle = Math.PI * (1 - ratio);
  const ex = cx + r * Math.cos(angle);
  const ey = cy - r * Math.sin(angle);
  const color = badge === "approved" ? "#059669" : badge === "review" ? "#d97706" : "#dc2626";
  const fgPath = `M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${ex.toFixed(1)} ${ey.toFixed(1)}`;
  svg.appendChild(svgEl("path", { d: fgPath, fill: "none", stroke: color, "stroke-width": "16", "stroke-linecap": "round" }));

  // Kim chỉ & số điểm
  svg.appendChild(svgEl("circle", { cx: ex.toFixed(1), cy: ey.toFixed(1), r: "6", fill: "#fff", stroke: color, "stroke-width": "3" }));
  svg.appendChild(svgEl("text", { x: cx, y: 92, "text-anchor": "middle", "font-size": "32", "font-weight": "800", fill: "#0f172a" }, String(score)));
  svg.appendChild(svgEl("text", { x: cx, y: 112, "text-anchor": "middle", "font-size": "11.5", "font-weight": "600", fill: "#64748b" }, "Điểm tín dụng (300–850)"));
  svg.appendChild(svgEl("text", { x: 30, y: 129, "text-anchor": "middle", "font-size": "10", fill: "#94a3b8" }, "300"));
  svg.appendChild(svgEl("text", { x: 210, y: 129, "text-anchor": "middle", "font-size": "10", fill: "#94a3b8" }, "850"));

  wrap.appendChild(svg);
}

function renderRadarChart(profile) {
  const wrap = document.getElementById("radarSvgWrap");
  wrap.innerHTML = "";
  if (!profile || !profile.length) return;

  const size = 230, cx = 115, cy = 112, maxR = 76;
  const svg = svgEl("svg", { viewBox: `0 0 ${size} ${size}`, width: "225", height: "220" });
  const n = profile.length;
  const pt = (idx, val) => {
    const a = -Math.PI / 2 + (2 * Math.PI * idx) / n;
    const r = (val / 100) * maxR;
    return [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  };

  // Lưới đồng tâm
  [25, 50, 75, 100].forEach((lvl) => {
    const pts = profile.map((_, i) => pt(i, lvl).map((v) => v.toFixed(1)).join(",")).join(" ");
    svg.appendChild(svgEl("polygon", { points: pts, fill: "none", stroke: "#e2e8f0", "stroke-width": "1" }));
  });

  // Trục & Nhãn
  profile.forEach((d, i) => {
    const [x, y] = pt(i, 100);
    svg.appendChild(svgEl("line", { x1: cx, y1: cy, x2: x.toFixed(1), y2: y.toFixed(1), stroke: "#e2e8f0", "stroke-width": "1" }));
    const [lx, ly] = pt(i, 121);
    svg.appendChild(svgEl("text", { x: lx.toFixed(1), y: (ly + 3).toFixed(1), "text-anchor": "middle", "font-size": "10.5", "font-weight": "600", fill: "#475569" }, d.axis));
  });

  const drawPoly = (key, stroke, fill, dash = null) => {
    const pts = profile.map((d, i) => pt(i, d[key]).map((v) => v.toFixed(1)).join(",")).join(" ");
    const attrs = { points: pts, fill, stroke, "stroke-width": "2" };
    if (dash) attrs["stroke-dasharray"] = dash;
    svg.appendChild(svgEl("polygon", attrs));
  };

  drawPoly("bad_avg", "#ef4444", "rgba(239,68,68,0.08)", "3 3");
  drawPoly("good_avg", "#10b981", "rgba(16,185,129,0.08)", "5 3");
  drawPoly("applicant", "#2563eb", "rgba(37,99,235,0.22)");
  wrap.appendChild(svg);
}

function renderShapWaterfallSvg(steps, baseVal, shapSpace) {
  const wrap = document.getElementById("shapWaterfallSvg");
  wrap.innerHTML = "";
  if (!steps || !steps.length) return;

  const W = 580, rowH = 31, padL = 215, padR = 68, padT = 26, padB = 28;
  const H = padT + steps.length * rowH + padB;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, width: "100%", style: "min-width: 480px; height: auto;" });

  const allVals = [baseVal];
  steps.forEach((s) => { allVals.push(s.start, s.end); });
  let minV = Math.min(...allVals), maxV = Math.max(...allVals);
  const span = Math.max(0.05, maxV - minV);
  minV -= span * 0.14;
  maxV += span * 0.16;

  const toX = (v) => padL + ((v - minV) / (maxV - minV)) * (W - padL - padR);
  const baseX = toX(baseVal);

  // Đường nền E[f(X)]
  svg.appendChild(svgEl("line", { x1: baseX.toFixed(1), y1: padT - 6, x2: baseX.toFixed(1), y2: H - padB + 4, stroke: "#94a3b8", "stroke-dasharray": "4 3", "stroke-width": "1.2" }));
  const baseLbl = shapSpace === "Xác suất" ? `Nền: ${(baseVal * 100).toFixed(1)}%` : `Nền: ${baseVal.toFixed(2)}`;
  svg.appendChild(svgEl("text", { x: baseX.toFixed(1), y: 14, "text-anchor": "middle", "font-size": "10.5", "font-weight": "700", fill: "#64748b" }, baseLbl));

  steps.forEach((s, idx) => {
    const y = padT + idx * rowH;
    const x1 = toX(s.start);
    const x2 = toX(s.end);
    const left = Math.min(x1, x2);
    const width = Math.max(4, Math.abs(x2 - x1));
    const isPos = s.delta >= 0;
    const fill = isPos ? "#ef4444" : "#10b981";

    // Đường nối từ bước trước
    svg.appendChild(svgEl("line", { x1: padL, y1: y + 11, x2: W - padR, y2: y + 11, stroke: "#f1f5f9", "stroke-width": "1" }));
    if (idx > 0) {
      svg.appendChild(svgEl("line", { x1: x1.toFixed(1), y1: y - 5, x2: x1.toFixed(1), y2: y + 2, stroke: "#cbd5e1", "stroke-dasharray": "2 2" }));
    }

    // Nhãn đặc trưng
    const shortLbl = s.label.length > 30 ? s.label.slice(0, 29) + "…" : s.label;
    const lblNode = svgEl("text", { x: padL - 10, y: y + 15, "text-anchor": "end", "font-size": "11.5", "font-weight": "600", fill: "#1e293b" }, shortLbl);
    svg.appendChild(lblNode);

    // Thanh cascade
    svg.appendChild(svgEl("rect", { x: left.toFixed(1), y: y + 3, width: width.toFixed(1), height: "17", rx: "4", fill }));

    // Giá trị delta
    const valStr = `${isPos ? "+" : ""}${s.delta.toFixed(3)}`;
    const txtX = isPos ? left + width + 6 : left - 6;
    const anchor = isPos ? "start" : "end";
    svg.appendChild(svgEl("text", { x: txtX.toFixed(1), y: y + 15, "text-anchor": anchor, "font-size": "11", "font-weight": "700", fill }, valStr));
  });

  // Giá trị cuối cùng
  const lastEnd = steps[steps.length - 1].end;
  const endX = toX(lastEnd);
  const endLbl = shapSpace === "Xác suất" ? `Đầu ra f(x): ${(lastEnd * 100).toFixed(1)}%` : `Log-Odds f(x): ${lastEnd.toFixed(2)}`;
  svg.appendChild(svgEl("text", { x: endX.toFixed(1), y: H - 8, "text-anchor": "middle", "font-size": "11", "font-weight": "800", fill: "#0f172a" }, endLbl));

  wrap.appendChild(svg);
}

function buildFieldElement(field) {
  const wrap = document.createElement("div");
  wrap.className = "form-field";
  const label = document.createElement("label");
  label.htmlFor = `field_${field.name}`;
  label.textContent = field.label;
  wrap.appendChild(label);

  if (field.type === "number") {
    const input = document.createElement("input");
    input.type = "number";
    input.id = `field_${field.name}`;
    input.name = field.name;
    input.min = field.min;
    input.max = field.max;
    input.step = "any";
    input.value = field.default;
    wrap.appendChild(input);
  } else {
    const select = document.createElement("select");
    select.id = `field_${field.name}`;
    select.name = field.name;
    field.options.forEach((opt) => {
      const o = document.createElement("option");
      o.value = opt.value;
      o.textContent = opt.label;
      if (opt.value === field.default) o.selected = true;
      select.appendChild(o);
    });
    wrap.appendChild(select);
  }
  return wrap;
}

function syncSlidersFromForm() {
  const dur = document.getElementById("field_duration")?.value;
  const amt = document.getElementById("field_credit_amount")?.value;
  if (dur !== undefined) {
    document.getElementById("simDuration").value = dur;
    document.getElementById("simDurationVal").textContent = `${dur} tháng`;
  }
  if (amt !== undefined) {
    document.getElementById("simAmount").value = amt;
    document.getElementById("simAmountVal").textContent = `${Number(amt).toLocaleString()} DM`;
  }
}

function fillProfileData(profile) {
  const p = profile || {};
  const setVal = (id, v) => {
    const el = document.getElementById(id);
    if (el) el.value = v || "";
  };
  setVal("profCode", p.application_code || "HS-NEW");
  setVal("profName", p.full_name || "Khách hàng mới");
  setVal("profCccd", p.cccd || "");
  setVal("profPhone", p.phone || "");
  setVal("profEmail", p.email || "");
  setVal("profAddress", p.address || "");
  setVal("profDate", p.submitted_date || SERVER_TODAY || formatVnClock(new Date(Date.now() + SERVER_TIME_OFFSET_MS)).dateIso);
  const badge = document.getElementById("profCodeBadge");
  if (badge) badge.textContent = p.application_code || "HS-NEW";
  const ctxName = document.getElementById("chatCtxName");
  const ctxPhone = document.getElementById("chatCtxPhone");
  if (ctxName) ctxName.textContent = p.full_name || "Khách hàng mới";
  if (ctxPhone) ctxPhone.textContent = `${p.phone || "-"} (${p.application_code || "HS"})`;
}

function readProfileData() {
  const getVal = (id) => document.getElementById(id)?.value || "";
  return {
    application_code: getVal("profCode"),
    full_name: getVal("profName"),
    cccd: getVal("profCccd"),
    phone: getVal("profPhone"),
    email: getVal("profEmail"),
    address: getVal("profAddress"),
    submitted_date: getVal("profDate"),
  };
}

function fillFormWithData(data, profile = null) {
  APP_META.fields.forEach((field) => {
    const elem = document.getElementById(`field_${field.name}`);
    if (elem && data[field.name] !== undefined) {
      elem.value = data[field.name];
    }
  });
  if (profile) fillProfileData(profile);
  syncSlidersFromForm();
}

function readFormData() {
  const data = {};
  APP_META.fields.forEach((field) => {
    const elem = document.getElementById(`field_${field.name}`);
    if (elem) {
      data[field.name] = field.type === "number" ? Number(elem.value) : elem.value;
    }
  });
  return data;
}

function renderDivergentBars(containerId, items, labelKey, valueKey, maxItems = 8) {
  const container = document.getElementById(containerId);
  container.innerHTML = "";
  const slice = items.slice(0, maxItems);
  const maxAbs = Math.max(...slice.map((x) => Math.abs(x[valueKey])), 0.0001);

  slice.forEach((item) => {
    const val = item[valueKey];
    const pct = Math.min(50, (Math.abs(val) / maxAbs) * 50);
    const isPos = val >= 0;

    const row = document.createElement("div");
    row.className = "bar-item";
    const head = document.createElement("div");
    head.className = "bar-head";

    const nameEl = document.createElement("span");
    nameEl.className = "bar-name";
    nameEl.title = item[labelKey];
    nameEl.textContent = item[labelKey];

    const valEl = document.createElement("span");
    valEl.className = `bar-val ${isPos ? "pos" : "neg"}`;
    valEl.textContent = `${isPos ? "+" : ""}${val.toFixed(4)}`;

    head.appendChild(nameEl);
    head.appendChild(valEl);

    const track = document.createElement("div");
    track.className = "bar-track";
    track.appendChild(Object.assign(document.createElement("div"), { className: "bar-mid" }));
    const fill = document.createElement("div");
    fill.className = `bar-fill ${isPos ? "pos" : "neg"}`;
    fill.style.width = `${pct}%`;
    track.appendChild(fill);

    row.appendChild(head);
    row.appendChild(track);
    container.appendChild(row);
  });
}

function renderPrediction(res) {
  document.getElementById("activeModelTag").textContent = res.model;
  renderScoreGauge(res.credit_score, res.badge);
  renderRadarChart(res.radar_profile);
  renderShapWaterfallSvg(res.waterfall_steps, res.base_value, res.shap_space);

  const banner = document.getElementById("decisionBanner");
  banner.className = `decision-pill ${res.badge}`;
  document.getElementById("decisionText").textContent = res.decision;
  document.getElementById("riskBadge").textContent = `Rủi ro: ${res.risk_level}`;

  document.getElementById("kpiProbBad").textContent = `${(res.prob_bad * 100).toFixed(2)}%`;
  document.getElementById("kpiBase").textContent = `${(res.base_prob * 100).toFixed(1)}%`;
  document.getElementById("kpiProbGood").textContent = `${(res.prob_good * 100).toFixed(2)}%`;
  document.getElementById("shapSpaceTag").textContent = `Không gian: ${res.shap_space}`;

  document.getElementById("nlLead").textContent = res.summary_lead;
  const ul = document.getElementById("nlBullets");
  ul.innerHTML = "";
  if (res.risk_up.length) {
    const li = document.createElement("li");
    li.textContent = "Tăng rủi ro: " + res.risk_up.map((d) => `${d.label_vi} (${d.value_vi})`).join("; ") + ".";
    ul.appendChild(li);
  }
  if (res.risk_down.length) {
    const li = document.createElement("li");
    li.textContent = "Giảm rủi ro: " + res.risk_down.map((d) => `${d.label_vi} (${d.value_vi})`).join("; ") + ".";
    ul.appendChild(li);
  }

  const limeMapped = (res.lime_features || []).map((d) => ({ label: d.condition, value: d.weight }));
  renderDivergentBars("limeBars", limeMapped, "label", "value", 6);

  const wfGrid = document.getElementById("whatIfGrid");
  wfGrid.innerHTML = "";
  if (!res.what_if || res.what_if.length === 0) {
    const empty = document.createElement("div");
    empty.style.fontSize = "12.5px";
    empty.style.color = "var(--muted)";
    empty.textContent = "Hồ sơ đang ở mức tối ưu.";
    wfGrid.appendChild(empty);
  } else {
    res.what_if.forEach((w) => {
      const card = document.createElement("div");
      card.className = "whatif-card";
      const act = document.createElement("div");
      act.className = "whatif-action";
      act.textContent = w.action;
      const meta = document.createElement("div");
      meta.className = "whatif-meta";
      meta.textContent = `P(bad): ${(w.new_prob_bad * 100).toFixed(1)}% (giảm ${Math.abs(w.delta * 100).toFixed(1)}%)${w.flips_to_approve ? " • Đủ ĐK duyệt" : ""}`;
      card.appendChild(act);
      card.appendChild(meta);
      wfGrid.appendChild(card);
    });
  }

  // Đồng bộ khung ngữ cảnh ở Tab Chatbot
  document.getElementById("chatCtxModel").textContent = res.model;
  document.getElementById("chatCtxProb").textContent = `${(res.prob_bad * 100).toFixed(2)}%`;
  document.getElementById("chatCtxScore").textContent = `${res.credit_score}/850`;
  document.getElementById("chatCtxDecision").textContent = res.decision;
  const miniShap = document.getElementById("chatMiniShap");
  miniShap.innerHTML = "";
  res.shap_features.slice(0, 5).forEach((d) => {
    const row = document.createElement("div");
    row.className = "mini-shap-item";
    const lbl = document.createElement("span");
    lbl.textContent = `${d.label_vi}: ${d.value_vi}`;
    const val = document.createElement("strong");
    val.style.color = d.shap_value >= 0 ? "var(--danger)" : "var(--success)";
    val.textContent = `${d.shap_value >= 0 ? "+" : ""}${d.shap_value.toFixed(4)}`;
    row.appendChild(lbl);
    row.appendChild(val);
    miniShap.appendChild(row);
  });
}

async function runPrediction(includeLime = true) {
  const btn = document.getElementById("btnPredictTop");
  if (btn) { btn.disabled = true; btn.textContent = "Đang tính toán..."; }
  try {
    const model = document.getElementById("modelSelect").value;
    const data = readFormData();
    const resp = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model, data, include_lime: includeLime }),
    });
    const res = await resp.json();
    renderPrediction(res);
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = "Cập nhật Thẩm định"; }
  }
}

function renderGlobalTab(meta) {
  const ds = meta.dataset_info;
  document.getElementById("datasetStatsTag").textContent =
    `Tổng: ${ds.total} hồ sơ | Train: ${ds.train} | Test: ${ds.test} (Tốt: ${ds.good_count}, Rủi ro: ${ds.bad_count})`;
  document.getElementById("sidebarDatasetMeta").textContent = `German Credit • ${ds.total} hồ sơ`;

  // Highlight Winner Cards
  const rows = meta.metrics_table;
  const bestTest = [...rows].sort((a, b) => b["Test ROC-AUC"] - a["Test ROC-AUC"])[0];
  const bestCv = [...rows].sort((a, b) => b["CV ROC-AUC (mean)"] - a["CV ROC-AUC (mean)"])[0];
  const bestRecall = [...rows].sort((a, b) => b["Recall (Bad)"] - a["Recall (Bad)"])[0];
  const bestBrier = [...rows].sort((a, b) => a["Brier Score"] - b["Brier Score"])[0];

  const winnersWrap = document.getElementById("modelWinnerCards");
  winnersWrap.innerHTML = "";
  [
    { title: "Test ROC-AUC cao nhất", val: bestTest["Test ROC-AUC"].toFixed(4), sub: bestTest.Model },
    { title: "CV 5-fold ổn định nhất", val: bestCv["CV ROC-AUC (mean)"].toFixed(4), sub: bestCv.Model },
    { title: "Bắt nợ xấu tốt nhất (Recall)", val: `${(bestRecall["Recall (Bad)"] * 100).toFixed(1)}%`, sub: bestRecall.Model },
    { title: "Hiệu chỉnh xác suất (Brier)", val: bestBrier["Brier Score"].toFixed(4), sub: bestBrier.Model },
  ].forEach((c) => {
    const card = document.createElement("div");
    card.className = "winner-card";
    card.appendChild(Object.assign(document.createElement("span"), { textContent: c.title }));
    card.appendChild(Object.assign(document.createElement("strong"), { textContent: c.val }));
    card.appendChild(Object.assign(document.createElement("small"), { textContent: c.sub }));
    winnersWrap.appendChild(card);
  });

  const tbody = document.querySelector("#metricsTable tbody");
  tbody.innerHTML = "";
  rows.forEach((r) => {
    const tr = document.createElement("tr");
    [
      r.Model,
      `${r["CV ROC-AUC (mean)"].toFixed(4)} ± ${r["CV ROC-AUC (std)"].toFixed(3)}`,
      r["Test ROC-AUC"].toFixed(4),
      r["PR-AUC"].toFixed(4),
      r["F1-Score (Bad)"].toFixed(4),
      `${(r["Recall (Bad)"] * 100).toFixed(1)}%`,
      `${(r["Precision (Bad)"] * 100).toFixed(1)}%`,
      `${(r.Accuracy * 100).toFixed(1)}%`,
      r["Brier Score"].toFixed(4),
    ].forEach((c, idx) => {
      const td = document.createElement("td");
      td.textContent = c;
      if (idx === 0) td.style.fontWeight = "700";
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });

  const permBody = document.querySelector("#permTable tbody");
  permBody.innerHTML = "";
  meta.perm_table.forEach((p) => {
    const tr = document.createElement("tr");
    [p.feature, p.label_vi, `${p.importance.toFixed(4)} ± ${p.std.toFixed(4)}`].forEach((val) => {
      const td = document.createElement("td");
      td.textContent = val;
      tr.appendChild(td);
    });
    permBody.appendChild(tr);
  });

  document.getElementById("treeRulesBox").textContent = meta.tree_rules;
}

function renderBatchTableRows() {
  if (!CURRENT_BATCH) return;
  const tbody = document.querySelector("#batchTable tbody");
  tbody.innerHTML = "";
  const query = (document.getElementById("batchSearchInput")?.value || "").trim().toLowerCase();
  const filtered = CURRENT_BATCH.rows.filter((r) => {
    const matchDecision = CURRENT_BATCH_FILTER === "all" || r.decision === CURRENT_BATCH_FILTER;
    if (!matchDecision) return false;
    if (!query) return true;
    const hay = `${r.application_code} ${r.full_name} ${r.cccd} ${r.phone} ${r.purpose_vi} #${r.row_id}`.toLowerCase();
    return hay.includes(query);
  });
  filtered.forEach((row) => {
    const tr = document.createElement("tr");

    // Mã HS
    const tdCode = document.createElement("td");
    tdCode.style.fontWeight = "700";
    tdCode.textContent = row.application_code || `#${row.row_id}`;
    tr.appendChild(tdCode);

    // Người nộp (tên + địa chỉ phụ)
    const tdName = document.createElement("td");
    tdName.appendChild(Object.assign(document.createElement("div"), { textContent: row.full_name || `KH #${row.row_id}`, style: "font-weight:700; color:#0f172a;" }));
    tdName.appendChild(Object.assign(document.createElement("div"), { textContent: `${row.age} tuổi • ${row.address || ""}`, style: "font-size:11px; color:#64748b;" }));
    tr.appendChild(tdName);

    // CCCD / SĐT
    const tdContact = document.createElement("td");
    tdContact.appendChild(Object.assign(document.createElement("div"), { textContent: row.cccd || "-" }));
    tdContact.appendChild(Object.assign(document.createElement("div"), { textContent: row.phone || "-", style: "font-size:11px; color:#64748b;" }));
    tr.appendChild(tdContact);

    [
      row.purpose_vi || "-",
      `${row.duration} tháng`,
      `${Number(row.credit_amount).toLocaleString()} DM`,
      `${(row.prob_bad * 100).toFixed(1)}%`,
      row.credit_score,
      row.decision,
      row.actual,
    ].forEach((val, idx) => {
      const td = document.createElement("td");
      if (idx === 5) {
        const cls = row.prob_bad < 0.35 ? "approved" : row.prob_bad < 0.50 ? "review" : "rejected";
        const pill = document.createElement("span");
        pill.className = `pill pill-${cls}`;
        pill.textContent = val;
        td.appendChild(pill);
      } else {
        td.textContent = val;
      }
      tr.appendChild(td);
    });

    const actionTd = document.createElement("td");
    const btn = document.createElement("button");
    btn.className = "btn-outline";
    btn.textContent = "Giải thích XAI";
    btn.addEventListener("click", () => {
      document.getElementById("modelSelect").value = CURRENT_BATCH.model;
      fillFormWithData(row.raw_data, row.profile);
      document.getElementById("sampleActualHint").textContent =
        `${row.application_code} (${row.full_name}) • Thực tế: ${row.actual}`;
      switchTab("tab-scoring");
      runPrediction();
    });
    actionTd.appendChild(btn);
    tr.appendChild(actionTd);
    tbody.appendChild(tr);
  });
}

function renderBatchResult(batch) {
  CURRENT_BATCH = batch;
  document.getElementById("batchTotal").textContent = batch.total_scored;
  document.getElementById("batchApproved").textContent = batch.approved_count;
  document.getElementById("batchReview").textContent = batch.review_count;
  document.getElementById("batchHigh").textContent = batch.high_risk_count;
  renderBatchTableRows();
}

function exportBatchCsv() {
  if (!CURRENT_BATCH || !CURRENT_BATCH.rows.length) return;
  const headers = [
    "application_code", "full_name", "cccd", "phone", "email", "address", "submitted_date",
    "purpose_vi", "job_vi", "duration", "credit_amount", "age",
    "prob_bad", "credit_score", "decision", "actual",
  ];
  const lines = [headers.join(",")];
  CURRENT_BATCH.rows.forEach((r) => {
    lines.push(headers.map((h) => `"${String(r[h] ?? "").replace(/"/g, '""')}"`).join(","));
  });
  const blob = new Blob(["\ufeff" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `credit_risk_batch_${CURRENT_BATCH.model.replace(/\s+/g, "_")}.csv`;
  a.click();
}

async function loadBatchTest() {
  const model = document.getElementById("batchModelSelect").value;
  const resp = await fetch(`/api/batch-test?model=${encodeURIComponent(model)}`);
  const data = await resp.json();
  renderBatchResult(data);
}

function appendFormattedChatText(container, rawText) {
  const lines = String(rawText).split("\n");
  lines.forEach((line, lineIdx) => {
    if (lineIdx > 0) container.appendChild(document.createElement("br"));
    const tokens = line.split(/(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g);
    tokens.forEach((tok) => {
      if (!tok) return;
      if (tok.startsWith("**") && tok.endsWith("**") && tok.length > 4) {
        container.appendChild(Object.assign(document.createElement("strong"), { textContent: tok.slice(2, -2) }));
      } else if (tok.startsWith("*") && tok.endsWith("*") && tok.length > 2) {
        container.appendChild(Object.assign(document.createElement("em"), { textContent: tok.slice(1, -1) }));
      } else if (tok.startsWith("`") && tok.endsWith("`") && tok.length > 2) {
        const code = Object.assign(document.createElement("code"), { textContent: tok.slice(1, -1) });
        code.style.background = "#f1f5f9";
        code.style.padding = "1px 5px";
        code.style.borderRadius = "4px";
        code.style.fontSize = "12px";
        container.appendChild(code);
      } else {
        container.appendChild(document.createTextNode(tok));
      }
    });
  });
}

function addChatBubble(role, text, extra = {}) {
  const box = document.getElementById("chatMessages");
  const div = document.createElement("div");
  div.className = `chat-msg ${role}`;

  if (extra.api_notice) {
    const notice = document.createElement("div");
    notice.className = "chat-notice-pill";
    const visibleNotice = extra.api_notice.includes("HTTP 400")
      ? "API key không hợp lệ hoặc không thuộc nhà cung cấp hiện tại (HTTP 400)"
      : extra.api_notice;
    notice.textContent = `${visibleNotice} • Đang dùng XAI Nội bộ`;
    div.appendChild(notice);
    div.appendChild(document.createElement("br"));
  }

  appendFormattedChatText(div, text);

  if (extra.source) {
    const srcTag = document.createElement("div");
    srcTag.className = "chat-source-tag";
    srcTag.textContent = `Nguồn: ${extra.source}`;
    div.appendChild(srcTag);
  }

  if (extra.quick_ids && extra.quick_ids.length) {
    const idRow = document.createElement("div");
    idRow.style.display = "flex";
    idRow.style.flexWrap = "wrap";
    idRow.style.gap = "6px";
    idRow.style.marginTop = "8px";
    extra.quick_ids.forEach((id) => {
      const idBtn = document.createElement("button");
      idBtn.type = "button";
      idBtn.className = "chat-apply-btn";
      idBtn.style.marginTop = "0";
      idBtn.textContent = `Xem #${id}`;
      idBtn.addEventListener("click", () => sendChatMessage(`xem #${id}`));
      idRow.appendChild(idBtn);
    });
    div.appendChild(idRow);
  }

  if (extra.proposed_data) {
    const applyBtn = document.createElement("button");
    applyBtn.type = "button";
    applyBtn.className = "chat-apply-btn";
    applyBtn.textContent = "Áp dụng thay đổi này vào hồ sơ";
    applyBtn.addEventListener("click", () => {
      fillFormWithData(extra.proposed_data);
      document.getElementById("sampleActualHint").textContent = "Đã áp dụng giả định What-If từ Chatbot XAI";
      runPrediction();
    });
    div.appendChild(applyBtn);
  }

  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

function renderChatSuggestions(suggestions) {
  const row = document.getElementById("chatSuggestions");
  row.innerHTML = "";
  (suggestions || []).forEach((q) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chat-chip";
    chip.textContent = q;
    chip.addEventListener("click", () => sendChatMessage(q));
    row.appendChild(chip);
  });
}

async function sendChatMessage(text) {
  const clean = (text || "").trim();
  if (!clean) return;
  addChatBubble("user", clean);

  const input = document.getElementById("chatInput");
  const sendBtn = document.getElementById("btnSendChat");
  input.value = "";
  sendBtn.disabled = true;
  sendBtn.textContent = "Đang trả lời...";

  try {
    const model = document.getElementById("modelSelect").value;
    const data = readFormData();
    const profile = readProfileData();
    const resp = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: clean, model, data, profile }),
    });
    const res = await resp.json();

    if (res.switched_model) {
      document.getElementById("modelSelect").value = res.switched_model;
      await runPrediction();
    }
    if (res.loaded_sample) {
      fillFormWithData(res.loaded_sample.data, res.loaded_sample.profile);
      const pName = res.loaded_sample.profile?.full_name ? ` — ${res.loaded_sample.profile.full_name}` : "";
      document.getElementById("sampleActualHint").textContent =
        `Hồ sơ #${res.loaded_sample.index}${pName} (Thực tế: ${res.loaded_sample.actual})`;
      await runPrediction();
    }

    addChatBubble("bot", res.reply, {
      proposed_data: res.proposed_data,
      quick_ids: res.quick_ids,
      source: res.source,
      api_notice: res.api_notice,
    });
    if (res.api_notice) await loadLlmStatus();
    if (res.suggestions) renderChatSuggestions(res.suggestions);
  } finally {
    sendBtn.disabled = false;
    sendBtn.textContent = "Gửi câu hỏi";
  }
}

async function loadLlmStatus() {
  const r = await fetch("/api/llm-status");
  const s = await r.json();
  document.getElementById("llmBaseUrl").value = s.base_url || "";
  document.getElementById("llmModel").value = s.model || "";
  const badge = document.getElementById("llmStatusBadge");
  const sideMeta = document.getElementById("sidebarApiMeta");
  const testOut = document.getElementById("llmTestResult");
  const providerLabel = s.provider || "API";
  const saveTitle = s.auto_saved
    ? ` • Đã tự động lưu (${s.masked_key})`
    : "";
  if (s.configured) {
    if (s.last_error) {
      badge.className = "pill pill-rejected";
      badge.textContent = `${s.is_gemini ? "Gemini lỗi" : "API lỗi"}: ${s.model}`;
      badge.title = `${s.last_error}${saveTitle}`;
      sideMeta.textContent = `${providerLabel} lỗi • dùng XAI Nội bộ`;
    } else {
      badge.className = "pill pill-info";
      badge.textContent = s.is_gemini
        ? `Gemini Manager: ${s.model} (${s.masked_key})`
        : `API: ${s.model} (${s.masked_key})`;
      badge.title = `${providerLabel} (${s.base_url})${saveTitle}`;
      sideMeta.textContent = `${providerLabel}: ${s.model}`;
    }
    if (s.auto_saved && testOut && !testOut.textContent.trim()) {
      testOut.style.color = "var(--success)";
      testOut.textContent = `Đã tự động lưu (${s.masked_key})`;
      testOut.title = (s.saved_paths || []).join("\n") || s.primary_config_path || "";
    }
  } else {
    badge.className = "pill pill-neutral";
    badge.textContent = "Chế độ Nội bộ";
    sideMeta.textContent = "API: XAI Nội bộ";
  }
}

let LLM_AUTOSAVE_TIMER = null;

async function saveLlmConfig(options = {}) {
  const { testConnection = true, silent = false } = options;
  const btn = document.getElementById("btnSaveLlm");
  const out = document.getElementById("llmTestResult");
  const keyInput = document.getElementById("llmApiKey");
  const submittedKey = keyInput.value;
  if (!silent) btn.disabled = true;
  out.style.color = "var(--muted)";
  out.textContent = testConnection ? "Đang lưu & kiểm tra kết nối..." : "Đang tự động lưu cấu hình...";
  try {
    const resp = await fetch("/api/llm-config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        base_url: document.getElementById("llmBaseUrl").value,
        model: document.getElementById("llmModel").value,
        api_key: submittedKey,
        enabled: true,
        test_connection: testConnection,
      }),
    });
    const res = await resp.json();
    if (submittedKey.trim() && keyInput.value === submittedKey) {
      keyInput.value = "";
    }
    out.style.color = res.test_ok ? "var(--success)" : "var(--danger)";
    out.textContent = res.test_message || (res.saved ? "Đã tự động lưu cấu hình API." : "");
    if (res.saved_paths && res.saved_paths.length) {
      out.title = res.saved_paths.join("\n");
    }
    await loadLlmStatus();
  } finally {
    if (!silent) btn.disabled = false;
  }
}

async function retrainFromOpenML() {
  const btn = document.getElementById("btnRetrainOpenML");
  btn.disabled = true;
  btn.textContent = "Đang tải OpenML API & huấn luyện...";
  try {
    const resp = await fetch("/api/retrain-openml", { method: "POST" });
    const res = await resp.json();
    if (res.error) {
      alert("Lỗi tải OpenML: " + res.error);
    } else {
      const mResp = await fetch("/api/metadata");
      APP_META = await mResp.json();
      renderGlobalTab(APP_META);
      await runPrediction();
      alert(`Đã tải ${res.rows} hồ sơ từ ${res.source} và huấn luyện lại 4 mô hình thành công!`);
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "Tải OpenML API & Huấn luyện lại";
  }
}

function initChatWelcome() {
  const box = document.getElementById("chatMessages");
  box.innerHTML = "";
  addChatBubble(
    "bot",
    "Xin chào! Tôi là **Trợ lý AI Quản trị & Thẩm định Rủi ro CreditXAI** do **Google Gemini** phụ trách, kết hợp đồng bộ **thời gian thực tế (UTC+7)** và dữ liệu **SHAP/LIME/What-If** chính xác từ hệ thống. Hãy chọn câu hỏi gợi ý bên dưới hoặc nhập câu hỏi bất kỳ."
  );
  renderChatSuggestions([
    "Hôm nay là ngày mấy và tổng quan danh mục rủi ro hiện tại?",
    "Tại sao hồ sơ này được đánh giá như vậy?",
    "Thông tin người nộp hồ sơ này là ai?",
    "Thống kê hồ sơ phê duyệt và từ chối",
    "Danh sách hồ sơ được phê duyệt",
    "Danh sách hồ sơ nợ xấu",
    "Những yếu tố nào ảnh hưởng mạnh nhất đến rủi ro?",
  ]);
}

async function initApp() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  document.getElementById("btnOpenQuickChat").addEventListener("click", () => switchTab("tab-chat"));
  document.getElementById("btnPrintReport").addEventListener("click", () => window.print());

  const resp = await fetch("/api/metadata");
  APP_META = await resp.json();
  startLiveClock(APP_META.server_time);

  const modelSel = document.getElementById("modelSelect");
  const batchSel = document.getElementById("batchModelSelect");
  APP_META.models.forEach((m) => {
    const o1 = document.createElement("option");
    o1.value = m;
    o1.textContent = m === APP_META.default_model ? `${m} (Mặc định)` : m;
    if (m === APP_META.default_model) o1.selected = true;
    modelSel.appendChild(o1);

    const o2 = document.createElement("option");
    o2.value = m;
    o2.textContent = m;
    if (m === APP_META.default_model) o2.selected = true;
    batchSel.appendChild(o2);
  });

  const primaryContainer = document.getElementById("primaryFields");
  const secondaryContainer = document.getElementById("secondaryFields");
  APP_META.fields.forEach((f) => {
    const el = buildFieldElement(f);
    if (PRIMARY_FEATURES.has(f.name)) primaryContainer.appendChild(el);
    else secondaryContainer.appendChild(el);
  });

  const presetRow = document.getElementById("presetButtons");
  APP_META.presets.forEach((p) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `chip-btn ${p.id === "high_risk" ? "danger" : p.id === "low_risk" ? "success" : ""}`;
    b.textContent = p.name;
    b.title = p.desc;
    b.addEventListener("click", () => {
      fillFormWithData(p.data, p.profile);
      document.getElementById("sampleActualHint").textContent = p.desc;
      runPrediction();
    });
    presetRow.appendChild(b);
  });

  // Live What-If Sliders
  const onSliderInput = (sliderId, fieldId, lblId, suffix) => {
    document.getElementById(sliderId).addEventListener("input", (e) => {
      const v = Number(e.target.value);
      document.getElementById(lblId).textContent = `${v.toLocaleString()}${suffix}`;
      const f = document.getElementById(fieldId);
      if (f) f.value = v;
      clearTimeout(SLIDER_TIMER);
      SLIDER_TIMER = setTimeout(() => runPrediction(false), 180);
    });
  };
  onSliderInput("simDuration", "field_duration", "simDurationVal", " tháng");
  onSliderInput("simAmount", "field_credit_amount", "simAmountVal", " DM");

  document.getElementById("btnPredictTop").addEventListener("click", () => runPrediction(true));
  document.getElementById("modelSelect").addEventListener("change", () => runPrediction(true));

  document.getElementById("btnRandomSample").addEventListener("click", async () => {
    const r = await fetch("/api/random-sample");
    const sample = await r.json();
    fillFormWithData(sample.data, sample.profile);
    const pName = sample.profile?.full_name ? ` — ${sample.profile.full_name}` : "";
    document.getElementById("sampleActualHint").textContent =
      `Mẫu Test #${sample.index}${pName} — Thực tế: ${sample.actual}`;
    runPrediction(true);
  });

  // Chatbot & Provider Presets
  document.getElementById("chatForm").addEventListener("submit", (e) => {
    e.preventDefault();
    sendChatMessage(document.getElementById("chatInput").value);
  });
  document.getElementById("btnClearChat").addEventListener("click", initChatWelcome);
  document.getElementById("btnSaveLlm").addEventListener("click", () => saveLlmConfig({ testConnection: true }));
  const scheduleKeyAutoSave = () => {
    clearTimeout(LLM_AUTOSAVE_TIMER);
    const val = document.getElementById("llmApiKey").value.trim();
    if (val.length < 10) return;
    LLM_AUTOSAVE_TIMER = setTimeout(() => {
      saveLlmConfig({ testConnection: true, silent: true });
    }, 650);
  };
  document.getElementById("llmApiKey").addEventListener("input", scheduleKeyAutoSave);
  document.getElementById("llmApiKey").addEventListener("paste", () => setTimeout(scheduleKeyAutoSave, 0));
  document.getElementById("llmApiKey").addEventListener("change", scheduleKeyAutoSave);
  ["llmBaseUrl", "llmModel"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => {
      saveLlmConfig({ testConnection: false, silent: true });
    });
  });
  document.querySelectorAll(".provider-presets .chip-btn").forEach((b) => {
    b.addEventListener("click", () => {
      document.getElementById("llmBaseUrl").value = b.dataset.url;
      document.getElementById("llmModel").value = b.dataset.model;
      saveLlmConfig({ testConnection: false, silent: true });
    });
  });

  // Global Tab & Lightbox
  document.getElementById("btnRetrainOpenML").addEventListener("click", retrainFromOpenML);
  const modal = document.getElementById("plotModal");
  document.querySelectorAll(".plot-card").forEach((card) => {
    card.addEventListener("click", () => {
      document.getElementById("plotModalTitle").textContent = card.dataset.title || "Biểu đồ";
      document.getElementById("plotModalImg").src = card.querySelector("img").src;
      modal.classList.add("open");
    });
  });
  document.getElementById("btnCloseModal").addEventListener("click", () => modal.classList.remove("open"));
  modal.addEventListener("click", (e) => { if (e.target === modal) modal.classList.remove("open"); });

  // Batch Tab
  document.getElementById("btnLoadBatchTest").addEventListener("click", loadBatchTest);
  document.getElementById("batchModelSelect").addEventListener("change", loadBatchTest);
  document.getElementById("batchSearchInput").addEventListener("input", renderBatchTableRows);
  document.getElementById("btnExportBatchCsv").addEventListener("click", exportBatchCsv);
  document.querySelectorAll("#batchFilters .chip-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#batchFilters .chip-btn").forEach((x) => x.classList.remove("active"));
      btn.classList.add("active");
      CURRENT_BATCH_FILTER = btn.dataset.filter;
      renderBatchTableRows();
    });
  });
  document.getElementById("csvUploadInput").addEventListener("change", async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    fd.append("model", document.getElementById("batchModelSelect").value);
    const r = await fetch("/api/batch-upload", { method: "POST", body: fd });
    const res = await r.json();
    if (res.error) alert(res.error);
    else renderBatchResult(res);
  });

  renderGlobalTab(APP_META);
  await loadLlmStatus();
  initChatWelcome();

  const firstPreset = APP_META.presets[0];
  fillFormWithData(firstPreset.data, firstPreset.profile);
  document.getElementById("sampleActualHint").textContent = firstPreset.desc;
  await runPrediction(true);
  await loadBatchTest();
}

window.addEventListener("DOMContentLoaded", initApp);
