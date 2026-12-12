"use strict";

// Strictly in-memory session state (ZERO persistent browser storage for secrets/tokens)
const FETCH_SAME_ORIGIN = "same-origin";

const state = {
  csrf: null,
  username: "",
  authenticated: false,
  activeTab: "dashboard",
  killSwitch: false,
  pluginKindFilter: "all",
  plugins: [],
  pluginsHealth: {},
  brandKits: [],
  adCampaigns: [],
  overlayPresets: {},
  projects: [],
  selectedProjectId: null,
  pronEntries: [],
  studio: {
    catalogLoaded: false,
    themes: [],
    capsules: [],
    scenes: [],
    tones: [],
    safeZones: {},
    aspectRatios: [],
    selectedThemeId: "blueprint_puppet",
    selectedAspect: "9:16",
    selectedSafeZone: "youtube_shorts",
    selectedCapsuleId: "persian_explainer",
    selectedToneId: "fast_viral_explainer",
    captionPresetId: "bold_gold_pill",
    activeBrandKitId: null,
    beats: [],
    activeBeatIndex: 0,
    scrubberMs: 0,
    totalDurationMs: 10000,
    playing: false,
    playTimerId: null,
    drawerOpen: false,
  },
};

const PLUGIN_KINDS = [
  { key: "all", label: "همه (9x)" },
  { key: "director", label: "کارگردان (director)" },
  { key: "voice", label: "صدا (voice)" },
  { key: "aligner", label: "ترازبندی (aligner)" },
  { key: "media", label: "مدیا (media)" },
  { key: "overlay", label: "لایه (overlay)" },
  { key: "audio_master", label: "مسترینگ (audio_master)" },
  { key: "render", label: "رندر (render)" },
  { key: "qa_critic", label: "لینتر (qa_critic)" },
  { key: "export", label: "خروجی (export)" },
];

function parseFiniteNumber(raw, defaultVal) {
  const v = Number.parseFloat(String(raw ?? ""));
  return Number.isFinite(v) ? v : defaultVal;
}

function parseFiniteInt(raw, defaultVal) {
  const v = Number.parseInt(String(raw ?? ""), 10);
  return Number.isFinite(v) ? v : defaultVal;
}

function createApiError(message, status) {
  const err = new Error(message);
  err.status = status;
  return err;
}

function decodeBasicHtmlEntities(text) {
  return String(text ?? "")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&amp;/g, "&");
}

// Safe DOM construction helpers (strictly textContent, zero HTML string injection)
function el(tag, attrs, children) {
  const node = document.createElement(tag);
  if (attrs) {
    for (const [key, val] of Object.entries(attrs)) {
      if (val === undefined || val === null) {
        continue;
      }
      if (key === "className") {
        node.className = String(val);
      } else if (key === "text") {
        node.textContent = String(val);
      } else if (key === "style" && typeof val === "object") {
        for (const [sk, sv] of Object.entries(val)) {
          node.style[sk] = String(sv);
        }
      } else if (key === "dataset" && typeof val === "object") {
        for (const [dk, dv] of Object.entries(val)) {
          node.dataset[dk] = String(dv);
        }
      } else if (key.startsWith("on") && typeof val === "function") {
        node.addEventListener(key.slice(2).toLowerCase(), val);
      } else {
        node.setAttribute(key, String(val));
      }
    }
  }
  if (children !== undefined && children !== null) {
    const list = Array.isArray(children) ? children : [children];
    for (const child of list) {
      if (child === undefined || child === null) {
        continue;
      }
      if (typeof child === "string" || typeof child === "number") {
        node.appendChild(document.createTextNode(String(child)));
      } else {
        node.appendChild(child);
      }
    }
  }
  return node;
}

function setChildren(container, nodes) {
  const list = Array.isArray(nodes) ? nodes : [nodes];
  container.replaceChildren(...list.filter(Boolean));
}

function showToast(message, tone) {
  const host = document.getElementById("toast-host");
  const toast = el("div", { className: "toast " + (tone || "info"), text: message });
  host.appendChild(toast);
  window.setTimeout(() => {
    if (toast.parentNode) {
      toast.parentNode.removeChild(toast);
    }
  }, 3600);
}

function setAuthStatus(authenticated, label) {
  state.authenticated = authenticated;
  const badge = document.getElementById("hdr-auth");
  badge.textContent = label;
  badge.className = "badge " + (authenticated ? "ok" : "warn");
  document.getElementById("btn-logout").hidden = !authenticated;
}

function openLoginModal() {
  document.getElementById("auth-modal").classList.add("open");
  document.getElementById("login-pass").focus();
}

function closeLoginModal() {
  document.getElementById("auth-modal").classList.remove("open");
}

// Restore existing HttpOnly cookie session + in-memory CSRF token on page boot/reload
async function restoreSession() {
  try {
    const init = {
      method: "GET",
      headers: { Accept: "application/json" },
    };
    init.credentials = FETCH_SAME_ORIGIN;
    const resp = await fetch("/api/v1/auth/session", init);
    if (!resp.ok) {
      return false;
    }
    const contentType = resp.headers.get("content-type") || "";
    const data = contentType.includes("application/json") ? await resp.json() : null;
    if (data && data.authenticated) {
      state.csrf = data.csrf_token || null;
      state.username = data.username || "";
      setAuthStatus(true, state.username ? "اپراتور: " + state.username : "اپراتور فعال");
      return true;
    }
  } catch {
    // Silent failure when unauthenticated or offline during boot
  }
  return false;
}

// Unified Same-Origin API Client with CSRF Header on Mutating Calls
async function apiFetch(path, options) {
  const opts = options ? Object.assign({}, options) : {};
  const method = (opts.method || "GET").toUpperCase();
  const headers = Object.assign({ Accept: "application/json" }, opts.headers || {});

  if (opts.body !== undefined && typeof opts.body !== "string") {
    headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(opts.body);
  }

  if (["POST", "PUT", "PATCH", "DELETE"].includes(method) && state.csrf) {
    headers["X-CSRF-Token"] = state.csrf;
  }

  const fetchInit = {
    method: method,
    headers: headers,
    body: opts.body,
  };
  fetchInit.credentials = FETCH_SAME_ORIGIN;

  const resp = await fetch(path, fetchInit);

  const contentType = resp.headers.get("content-type") || "";
  const payload = contentType.includes("application/json") ? await resp.json() : null;

  if (resp.status === 401) {
    setAuthStatus(false, "نیاز به ورود اپراتور");
    openLoginModal();
    throw createApiError(
      (payload && payload.detail) || "احراز هویت لازم است (401)",
      resp.status,
    );
  }
  if (resp.status === 403) {
    openLoginModal();
    throw createApiError(
      (payload && payload.detail) || "توکن CSRF نامعتبر یا منقضی است (403)",
      resp.status,
    );
  }
  if (!resp.ok) {
    const detail =
      payload && payload.detail
        ? typeof payload.detail === "string"
          ? payload.detail
          : JSON.stringify(payload.detail)
        : "خطای سرور (" + resp.status + ")";
    throw createApiError(detail, resp.status);
  }
  return payload;
}

// Safe tokenizer for backend <bdi dir="ltr">...</bdi> preview without HTML parsing
function buildSafeBdiLineNode(htmlLine) {
  const p = el("div", { className: "caption-line" });
  const source = String(htmlLine ?? "");
  const regex = /<bdi dir="ltr">([\s\S]*?)<\/bdi>/g;
  let cursor = 0;
  let match;
  while ((match = regex.exec(source)) !== null) {
    if (match.index > cursor) {
      p.appendChild(
        document.createTextNode(decodeBasicHtmlEntities(source.slice(cursor, match.index))),
      );
    }
    p.appendChild(el("bdi", { dir: "ltr", text: decodeBasicHtmlEntities(match[1]) }));
    cursor = regex.lastIndex;
  }
  if (cursor < source.length) {
    p.appendChild(document.createTextNode(decodeBasicHtmlEntities(source.slice(cursor))));
  }
  return p;
}

// -------------------------------------------------------------------------
// TAB 1: Dashboard & Health
// -------------------------------------------------------------------------
async function loadDashboard() {
  try {
    const health = await apiFetch("/api/v1/health");
    document.getElementById("hdr-profile").textContent = health.runtime_profile || "studio";
    const hdrHealth = document.getElementById("hdr-health");
    hdrHealth.textContent =
      health.status === "ok" ? "سالم • " + health.plugin_count + " پلاگین" : "خطا";
    hdrHealth.className = "badge " + (health.status === "ok" ? "ok" : "danger");

    document.getElementById("kpi-status").textContent =
      health.status === "ok" ? "آنلاین (OK)" : String(health.status);
    document.getElementById("kpi-schema").textContent =
      "اسکیما v" + health.schema_version + " • " + health.plugin_count + " ماژول فعال";
    updateKillSwitchUI(Boolean(health.kill_switch));
  } catch (err) {
    showToast("خطا در دریافت سلامت سرویس: " + err.message, "err");
  }

  try {
    const [res, cred] = await Promise.all([
      apiFetch("/api/v1/system/resources"),
      apiFetch("/api/v1/credits/summary"),
    ]);
    if (!state.authenticated) {
      setAuthStatus(true, state.username ? "اپراتور: " + state.username : "دسترسی آزاد / محلی");
    }

    const snap = res.snapshot || {};
    document.getElementById("kpi-ram").textContent =
      Math.round(snap.free_ram_mib || 0) + " / " + Math.round(snap.total_ram_mib || 0) + " MiB";
    const biEl = document.getElementById("kpi-birefnet");
    biEl.textContent = res.birefnet_allowed
      ? "گیت BiRefNet: مجاز (" + Number(snap.free_ram_gib || 0).toFixed(2) + " GiB آزاد)"
      : "گیت BiRefNet: مسدود (رم آزاد ناکافی)";

    document.getElementById("kpi-disk").textContent =
      Number(snap.free_disk_gib || 0).toFixed(1) +
      " / " +
      Number(snap.total_disk_gib || 0).toFixed(1) +
      " GiB";
    document.getElementById("kpi-disk-path").textContent = snap.probed_path || "—";

    const used = Number(cred.daily_used_or_reserved || 0);
    const cap = Number(cred.daily_cap || 1);
    const pct = Math.min(100, Math.round((used / Math.max(1, cap)) * 100));
    document.getElementById("kpi-credits").textContent = used + " / " + cap;
    document.getElementById("kpi-credits-bar").style.width = pct + "%";
    document.getElementById("kpi-credits-meta").textContent =
      "باقیمانده: " +
      cred.daily_remaining +
      " • سقف هر جاب: " +
      cred.max_credits_per_job +
      " • حداکثر کاراکتر: " +
      cred.max_chars_per_request;
    updateKillSwitchUI(Boolean(cred.kill_switch));
  } catch (err) {
    if (err.status !== 401) {
      showToast("خطا در خواندن منابع سیستم: " + err.message, "err");
    }
  }
}

function updateKillSwitchUI(active) {
  state.killSwitch = active;
  const badge = document.getElementById("ks-badge");
  const btn = document.getElementById("btn-kill-toggle");
  if (active) {
    badge.textContent = "فعال — سنتز ابری متوقف است";
    badge.className = "badge danger";
    btn.textContent = "غیرفعال‌سازی Kill-Switch";
    btn.className = "btn-ok";
  } else {
    badge.textContent = "غیرفعال — سنتز مجاز است";
    badge.className = "badge ok";
    btn.textContent = "فعال‌سازی فوری Kill-Switch";
    btn.className = "btn-danger";
  }
}

async function toggleKillSwitch() {
  try {
    const res = await apiFetch("/api/v1/system/kill-switch", {
      method: "POST",
      body: { enabled: !state.killSwitch },
    });
    updateKillSwitchUI(Boolean(res.kill_switch));
    showToast(res.kill_switch ? "Kill-Switch فعال شد." : "Kill-Switch غیرفعال شد.", "ok");
  } catch (err) {
    showToast("خطا در تغییر Kill-Switch: " + err.message, "err");
  }
}

async function triggerBackup() {
  const out = document.getElementById("backup-result");
  out.textContent = "در حال تهیه بکاپ...";
  try {
    const res = await apiFetch("/api/v1/system/backup", { method: "POST" });
    out.textContent = res.backup_file + " (" + res.size_bytes + " bytes)";
    showToast("بکاپ آنلاین با موفقیت ساخته شد.", "ok");
  } catch (err) {
    out.textContent = "خطا در بکاپ";
    showToast("خطا در بکاپ آنلاین: " + err.message, "err");
  }
}

// -------------------------------------------------------------------------
// TAB 2: Plugins 9x
// -------------------------------------------------------------------------
function renderPluginChips() {
  const host = document.getElementById("plugin-kind-chips");
  const nodes = PLUGIN_KINDS.map((item) =>
    el("button", {
      type: "button",
      className: "chip" + (state.pluginKindFilter === item.key ? " active" : ""),
      text: item.label,
      onClick: () => {
        state.pluginKindFilter = item.key;
        renderPluginChips();
        loadPlugins();
      },
    }),
  );
  setChildren(host, nodes);
}

async function loadPlugins(withHealth) {
  try {
    const q =
      state.pluginKindFilter === "all"
        ? ""
        : "?kind=" + encodeURIComponent(state.pluginKindFilter);
    const [data, healthData] = await Promise.all([
      apiFetch("/api/v1/plugins" + q),
      withHealth || Object.keys(state.pluginsHealth).length === 0
        ? apiFetch("/api/v1/plugins/health")
        : Promise.resolve({ health: state.pluginsHealth }),
    ]);
    state.plugins = data.plugins || [];
    state.pluginsHealth = (healthData && healthData.health) || {};
    renderPluginsList();
  } catch (err) {
    if (err.status !== 401) {
      showToast("خطا در بارگذاری پلاگین‌ها: " + err.message, "err");
    }
  }
}

function renderPluginsList() {
  const list = document.getElementById("plugins-list");
  document.getElementById("plugins-count-badge").textContent = state.plugins.length + " ماژول";

  if (state.plugins.length === 0) {
    setChildren(
      list,
      el("div", { className: "empty", text: "هیچ پلاگینی در این دسته یافت نشد." }),
    );
    return;
  }

  const rows = state.plugins.map((p) => {
    const h = state.pluginsHealth[p.id];
    const healthBadge = h
      ? el("span", {
          className: "badge " + (h.ok ? "ok" : "danger"),
          text: h.ok ? "Health: OK" : "Health: " + (h.error || "ERR"),
        })
      : el("span", { className: "badge", text: "Health: —" });

    const prioInput = el("input", {
      type: "number",
      min: "0",
      max: "1000",
      value: String(p.priority),
      className: "priority-input mono",
      "aria-label": "اولویت " + p.id,
    });

    const btnSavePrio = el("button", {
      type: "button",
      className: "btn-sm",
      text: "ثبت اولویت",
      onClick: async () => {
        const val = Number.parseInt(prioInput.value, 10);
        if (!Number.isFinite(val) || val < 0 || val > 1000) {
          showToast("اولویت باید بین ۰ تا ۱۰۰۰ باشد.", "err");
          return;
        }
        try {
          await apiFetch("/api/v1/plugins/" + encodeURIComponent(p.id), {
            method: "PATCH",
            body: { priority: val },
          });
          showToast("اولویت " + p.id + " به " + val + " تغییر یافت.", "ok");
          loadPlugins(true);
        } catch (err) {
          showToast("خطا در ذخیره اولویت: " + err.message, "err");
        }
      },
    });

    const btnToggle = el("button", {
      type: "button",
      className: "btn-sm switch-btn " + (p.enabled ? "btn-ok" : "btn-danger"),
      text: p.enabled ? "فعال" : "غیرفعال",
      onClick: async () => {
        try {
          await apiFetch("/api/v1/plugins/" + encodeURIComponent(p.id), {
            method: "PATCH",
            body: { enabled: !p.enabled },
          });
          showToast("وضعیت " + p.id + " به‌روزرسانی شد.", "ok");
          loadPlugins(true);
        } catch (err) {
          showToast("خطا در تغییر وضعیت پلاگین: " + err.message, "err");
        }
      },
    });

    const caps = (p.capabilities || []).slice(0, 4).join(" • ");
    return el("div", { className: "item-row" }, [
      el("div", { className: "item-main" }, [
        el("div", { className: "item-title" }, [
          el("span", { text: p.name || p.id }),
          el("span", { className: "badge mono", text: p.id }),
          el("span", { className: "badge accent mono", text: p.kind }),
          healthBadge,
        ]),
        el("div", {
          className: "item-meta",
          text:
            (p.description || "") +
            " | RAM: " +
            p.ram_budget_mb +
            "MB" +
            (p.requires_network ? " | Net" : " | Offline") +
            (caps ? " | " + caps : ""),
        }),
      ]),
      el("div", { className: "row-actions" }, [
        el("span", { className: "muted", text: "اولویت:" }),
        prioInput,
        btnSavePrio,
        btnToggle,
      ]),
    ]);
  });
  setChildren(list, rows);
}

// -------------------------------------------------------------------------
// TAB 3: BrandKits, AdCampaigns & Overlay Presets
// -------------------------------------------------------------------------
async function loadBrandAndAds() {
  try {
    const [bkRes, adRes, presetRes] = await Promise.all([
      apiFetch("/api/v1/brand-kits"),
      apiFetch("/api/v1/ad-campaigns"),
      apiFetch("/api/v1/overlay-presets"),
    ]);
    state.brandKits = bkRes.brand_kits || [];
    state.adCampaigns = adRes.ad_campaigns || [];
    state.overlayPresets = (presetRes && presetRes.presets) || {};
    renderBrandKits();
    renderAdCampaigns();
    renderOverlayPresets();
  } catch (err) {
    if (err.status !== 401) {
      showToast("خطا در بارگذاری برند و تبلیغات: " + err.message, "err");
    }
  }
}

function renderBrandKits() {
  const list = document.getElementById("brand-kits-list");
  document.getElementById("bk-count").textContent = state.brandKits.length + " کیت";
  if (state.brandKits.length === 0) {
    setChildren(list, el("div", { className: "empty", text: "هنوز BrandKit ثبت نشده است." }));
    return;
  }
  const rows = state.brandKits.map((bk) => {
    const wm = bk.watermark_layer;
    const wmText = wm
      ? "واترمارک: " + wm.anchor + " (opacity " + wm.opacity + ", " + (wm.asset_ref || "بدون فایل") + ")"
      : "بدون واترمارک";
    return el("div", { className: "item-row" }, [
      el("div", { className: "item-main" }, [
        el("div", { className: "item-title" }, [
          el("span", { text: bk.name }),
          el("span", { className: "badge mono", text: bk.id }),
          el("span", { className: "badge cyan mono", text: bk.safe_zone_profile }),
        ]),
        el("div", { className: "item-meta", text: wmText + " • زبان: " + bk.default_lang }),
      ]),
      el("div", { className: "row-actions" }, [
        el("button", {
          type: "button",
          className: "btn-sm",
          text: "ویرایش",
          onClick: () => {
            document.getElementById("bk-id").value = bk.id;
            document.getElementById("bk-name").value = bk.name;
            document.getElementById("bk-lang").value = bk.default_lang || "fa";
            document.getElementById("bk-safe-zone").value = bk.safe_zone_profile || "universal";
            if (wm) {
              document.getElementById("bk-wm-anchor").value = wm.anchor || "top_left";
              document.getElementById("bk-wm-opacity").value = String(wm.opacity ?? 0.75);
              document.getElementById("bk-wm-opacity-val").textContent = String(wm.opacity ?? 0.75);
              document.getElementById("bk-wm-mx").value = String(wm.margin_x ?? 64);
              document.getElementById("bk-wm-my").value = String(wm.margin_y ?? 260);
              document.getElementById("bk-wm-asset").value = wm.asset_ref || "";
            }
          },
        }),
        el("button", {
          type: "button",
          className: "btn-sm btn-danger",
          text: "حذف",
          onClick: async () => {
            try {
              await apiFetch("/api/v1/brand-kits/" + encodeURIComponent(bk.id), {
                method: "DELETE",
              });
              showToast("BrandKit حذف شد.", "ok");
              loadBrandAndAds();
            } catch (err) {
              showToast("خطا در حذف BrandKit: " + err.message, "err");
            }
          },
        }),
      ]),
    ]);
  });
  setChildren(list, rows);
}

function renderAdCampaigns() {
  const list = document.getElementById("ad-campaigns-list");
  document.getElementById("ad-count").textContent = state.adCampaigns.length + " کمپین";
  if (state.adCampaigns.length === 0) {
    setChildren(
      list,
      el("div", { className: "empty", text: "هنوز کمپین تبلیغاتی ثبت نشده است." }),
    );
    return;
  }
  const rows = state.adCampaigns.map((ad) =>
    el("div", { className: "item-row" }, [
      el("div", { className: "item-main" }, [
        el("div", { className: "item-title" }, [
          el("span", { text: ad.name }),
          el("span", { className: "badge mono", text: ad.id }),
          el("span", {
            className: "badge " + (ad.enabled ? "ok" : "danger"),
            text: ad.enabled ? "فعال" : "متوقف",
          }),
          ad.sets_paid_product_placement
            ? el("span", { className: "badge warn", text: "Paid Placement" })
            : null,
        ]),
        el("div", {
          className: "item-meta",
          text:
            "اسپانسر: " +
            ad.sponsor_name +
            " • جایگاه: " +
            ad.placement +
            " • داکینگ: " +
            ad.audio_duck_db +
            "dB" +
            (ad.promo_code ? " • کد: " + ad.promo_code : ""),
        }),
      ]),
      el("div", { className: "row-actions" }, [
        el("button", {
          type: "button",
          className: "btn-sm",
          text: "ویرایش",
          onClick: () => {
            document.getElementById("ad-id").value = ad.id;
            document.getElementById("ad-name").value = ad.name;
            document.getElementById("ad-sponsor").value = ad.sponsor_name;
            document.getElementById("ad-placement").value = ad.placement || "lower_third";
            document.getElementById("ad-promo").value = ad.promo_code || "";
            document.getElementById("ad-duck").value = String(ad.audio_duck_db ?? -6);
            document.getElementById("ad-cta").value = ad.cta_text || "";
            document.getElementById("ad-qr").value = ad.qr_target_url || "";
            document.getElementById("ad-enabled").checked = Boolean(ad.enabled);
            document.getElementById("ad-paid").checked = Boolean(ad.sets_paid_product_placement);
          },
        }),
        el("button", {
          type: "button",
          className: "btn-sm btn-danger",
          text: "حذف",
          onClick: async () => {
            try {
              await apiFetch("/api/v1/ad-campaigns/" + encodeURIComponent(ad.id), {
                method: "DELETE",
              });
              showToast("کمپین حذف شد.", "ok");
              loadBrandAndAds();
            } catch (err) {
              showToast("خطا در حذف کمپین: " + err.message, "err");
            }
          },
        }),
      ]),
    ]),
  );
  setChildren(list, rows);
}

function renderOverlayPresets() {
  const grid = document.getElementById("overlay-presets-grid");
  const entries = Object.entries(state.overlayPresets);
  if (entries.length === 0) {
    setChildren(grid, el("div", { className: "empty", text: "پریستی یافت نشد." }));
    return;
  }
  const cards = entries.map(([key, preset]) =>
    el("div", { className: "item-row" }, [
      el("div", { className: "item-main" }, [
        el("div", { className: "item-title" }, [
          el("span", { className: "mono", text: key }),
          el("span", { className: "badge accent mono", text: preset.layer_type }),
        ]),
        el("div", {
          className: "item-meta",
          text:
            "anchor: " +
            preset.anchor +
            " • opacity: " +
            preset.opacity +
            " • z: " +
            preset.z_index +
            (preset.audio_duck_db !== undefined ? " • duck: " + preset.audio_duck_db + "dB" : ""),
        }),
      ]),
      el("div", { className: "row-actions" }, [
        el("button", {
          type: "button",
          className: "btn-sm btn-cyan",
          text: preset.layer_type === "watermark" ? "اعمال به فرم واترمارک" : "اعمال به فرم کمپین",
          onClick: () => {
            if (preset.layer_type === "watermark") {
              document.getElementById("bk-wm-anchor").value = preset.anchor || "top_left";
              document.getElementById("bk-wm-opacity").value = String(preset.opacity ?? 0.72);
              document.getElementById("bk-wm-opacity-val").textContent = String(
                preset.opacity ?? 0.72,
              );
              document.getElementById("bk-wm-mx").value = String(preset.margin_x ?? 64);
              document.getElementById("bk-wm-my").value = String(preset.margin_y ?? 260);
              showToast("پریست واترمارک " + key + " در فرم بارگذاری شد.", "info");
            } else {
              const placementMap = {
                sponsor_banner: "lower_third",
                midroll_ad: "midroll",
                qr_promo: "persistent_badge",
                cta_endcard: "endcard",
              };
              document.getElementById("ad-id").value = "camp_" + key;
              document.getElementById("ad-name").value = "کمپین " + key;
              document.getElementById("ad-sponsor").value =
                (preset.props && preset.props.sponsor_name) || "Sponsor";
              document.getElementById("ad-placement").value =
                placementMap[preset.layer_type] || "lower_third";
              document.getElementById("ad-cta").value =
                (preset.props && preset.props.cta_text) || "";
              document.getElementById("ad-promo").value =
                (preset.props && preset.props.promo_code) || "";
              document.getElementById("ad-qr").value =
                (preset.props && preset.props.qr_target_url) || "";
              if (preset.audio_duck_db !== undefined) {
                document.getElementById("ad-duck").value = String(preset.audio_duck_db);
              }
              document.getElementById("ad-paid").checked = Boolean(preset.is_paid_promotion);
              showToast("پریست " + key + " در فرم کمپین بارگذاری شد.", "info");
            }
          },
        }),
      ]),
    ]),
  );
  setChildren(grid, cards);
}

// -------------------------------------------------------------------------
// TAB 4: Projects & Compositor
// -------------------------------------------------------------------------
async function loadProjects() {
  try {
    const res = await apiFetch("/api/v1/projects");
    state.projects = res.projects || [];
    renderProjectsList();
  } catch (err) {
    if (err.status !== 401) {
      showToast("خطا در بارگذاری پروژه‌ها: " + err.message, "err");
    }
  }
}

function selectProject(projectId) {
  state.selectedProjectId = projectId;
  const proj = state.projects.find((p) => p.project_meta && p.project_meta.id === projectId);
  const hasSel = Boolean(proj);

  document.getElementById("btn-proj-compose").disabled = !hasSel;
  document.getElementById("btn-proj-lint").disabled = !hasSel;
  document.getElementById("btn-proj-preflight").disabled = !hasSel;
  document.getElementById("btn-proj-export").disabled = !hasSel;

  if (proj) {
    const m = proj.project_meta;
    document.getElementById("selected-proj-title").textContent = m.title;
    document.getElementById("selected-proj-meta").textContent =
      m.id +
      " | " +
      m.fps +
      "fps | " +
      m.safe_zone_profile +
      " | BrandKit: " +
      (m.brand_kit_id || "none") +
      " | Ad: " +
      (m.ad_campaign_id || "none") +
      " | Beats: " +
      (proj.beats ? proj.beats.length : 0);
  } else {
    document.getElementById("selected-proj-title").textContent = "یک پروژه انتخاب کنید";
    document.getElementById("selected-proj-meta").textContent = "—";
  }
  renderProjectsList();
}

function renderProjectsList() {
  const list = document.getElementById("projects-list");
  document.getElementById("proj-count").textContent = state.projects.length + " پروژه";
  if (state.projects.length === 0) {
    setChildren(
      list,
      el("div", {
        className: "empty",
        text: "هیچ پروژه‌ای ثبت نشده است. برای تست روی «ساخت پروژه نمونه» بزنید.",
      }),
    );
    return;
  }

  const rows = state.projects.map((p) => {
    const m = p.project_meta;
    const isSel = m.id === state.selectedProjectId;
    return el(
      "div",
      {
        className: "item-row" + (isSel ? " selected" : ""),
        onClick: () => selectProject(m.id),
      },
      [
        el("div", { className: "item-main" }, [
          el("div", { className: "item-title" }, [
            el("span", { text: m.title }),
            el("span", { className: "badge mono", text: m.id }),
            el("span", { className: "badge cyan mono", text: m.status || "DRAFT" }),
          ]),
          el("div", {
            className: "item-meta",
            text:
              "تعداد بیت: " +
              (p.beats ? p.beats.length : 0) +
              " • BrandKit: " +
              (m.brand_kit_id || "—") +
              " • کمپین: " +
              (m.ad_campaign_id || "—"),
          }),
        ]),
        el("button", {
          type: "button",
          className: "btn-sm " + (isSel ? "btn-primary" : ""),
          text: isSel ? "انتخاب‌شده" : "انتخاب",
        }),
      ],
    );
  });
  setChildren(list, rows);
}

async function createSampleProject() {
  const id = "proj_demo_" + String(Date.now()).slice(-4);
  const bkId = state.brandKits.length > 0 ? state.brandKits[0].id : null;
  const adId = state.adCampaigns.length > 0 ? state.adCampaigns[0].id : null;
  const payload = {
    schema_version: "1.0",
    project_meta: {
      id: id,
      title: "راز رندر ۶۰ فریم بدون افت حافظه",
      lang: "fa",
      brand_kit_id: bkId,
      ad_campaign_id: adId,
      style_pack_id: "blueprint_puppet",
      typography_pack_id: "fa_bold_lalezar",
      safe_zone_profile: "universal",
      fps: 60,
    },
    beats: [
      {
        id: "b0",
        index: 0,
        is_hook: true,
        display_text: "چرا ۲ گیگ رم اضافی همه‌چیز را عوض می‌کند؟",
        tts_text: "[excited] چرا دو گیگ رم اضافی همه‌چیز را عوض می‌کند؟",
        target_duration_ms: 2600,
        visual_mode: "vector_motion",
      },
      {
        id: "b1",
        index: 1,
        is_hook: false,
        display_text: "با معماری ماژولار PersianCraft بدون OOM خروجی ۶۰ فریم بگیرید.",
        tts_text: "با معماری ماژولار شورت‌کرفت بدون او او ام خروجی شصت فریم بگیرید.",
        target_duration_ms: 3000,
        visual_mode: "vector_motion",
      },
    ],
    audio_config: {
      voice_provider: "elevenlabs_rest",
      voice_id: "fa_demo_clone",
      model_id: "eleven_v4_turbo",
    },
    disclosure: {
      voice_provenance: "own_clone",
      realistic_synthetic_visuals: false,
      has_paid_product_placement: Boolean(adId),
    },
  };

  try {
    await apiFetch("/api/v1/projects/" + encodeURIComponent(id), {
      method: "PUT",
      body: payload,
    });
    showToast("پروژه نمونه " + id + " ساخته شد.", "ok");
    await loadProjects();
    selectProject(id);
  } catch (err) {
    showToast("خطا در ساخت پروژه نمونه: " + err.message, "err");
  }
}

async function runProjectCompose() {
  if (!state.selectedProjectId) {
    return;
  }
  try {
    const res = await apiFetch(
      "/api/v1/projects/" + encodeURIComponent(state.selectedProjectId) + "/compose",
      { method: "POST" },
    );
    const g = res.composition_graph;
    renderCompositionGraph(g);
    const out = document.getElementById("project-inspector-output");
    setChildren(out, [
      el("div", { className: "item-row" }, [
        el("span", { text: "کامپوزیت با موفقیت انجام شد: " + g.layers.length + " لایه" }),
        el("span", {
          className: "badge " + (g.auto_paid_placement_triggered ? "warn" : "ok"),
          text: g.auto_paid_placement_triggered ? "Auto Paid Placement: ON" : "Organic (No Ad)",
        }),
      ]),
    ]);
    showToast("گراف لایه‌ها (9:16) کامپوزیت شد.", "ok");
  } catch (err) {
    showToast("خطا در Compose: " + err.message, "err");
  }
}

function renderCompositionGraph(graph) {
  const card = document.getElementById("composer-card");
  card.hidden = false;

  document.getElementById("composer-summary").textContent =
    "پروفایل: " +
    graph.safe_zone_profile +
    " • مدت: " +
    graph.total_duration_ms +
    "ms" +
    " • " +
    graph.width +
    "×" +
    graph.height +
    "@" +
    graph.fps +
    "fps" +
    " • پنجره داکینگ صدا: " +
    (graph.audio_duck_windows ? graph.audio_duck_windows.length : 0);

  setChildren(document.getElementById("composer-badges"), [
    el("span", { className: "badge accent", text: graph.layers.length + " لایه" }),
    el("span", {
      className: "badge " + (graph.auto_paid_placement_triggered ? "warn" : "ok"),
      text: graph.auto_paid_placement_triggered ? "Paid Placement Triggered" : "بدون تبلیغ پولی",
    }),
  ]);

  const stage = document.getElementById("stage-916");
  const stageNodes = [];

  // Safe-area box
  const sa = graph.safe_area;
  if (sa) {
    stageNodes.push(
      el(
        "div",
        {
          className: "stage-safe",
          style: {
            left: (sa.x / graph.width) * 100 + "%",
            top: (sa.y / graph.height) * 100 + "%",
            width: (sa.width / graph.width) * 100 + "%",
            height: (sa.height / graph.height) * 100 + "%",
          },
        },
        [el("span", { className: "stage-safe-label", text: "SAFE AREA" })],
      ),
    );
  }

  // Layer bounding boxes sorted by z_index
  const sorted = [...(graph.layers || [])].sort((a, b) => a.z_index - b.z_index);
  for (const layer of sorted) {
    const r = layer.rect;
    if (!r) {
      continue;
    }
    const cls = "stage-layer type-" + layer.layer_type + (layer.safe_zone_ok ? "" : " violation");
    stageNodes.push(
      el(
        "div",
        {
          className: cls,
          style: {
            left: (r.x / graph.width) * 100 + "%",
            top: (r.y / graph.height) * 100 + "%",
            width: (r.width / graph.width) * 100 + "%",
            height: (r.height / graph.height) * 100 + "%",
            zIndex: String(layer.z_index),
            opacity: String(Math.max(0.35, layer.opacity)),
          },
        },
        [el("span", { text: layer.layer_type }), el("span", { text: "z:" + layer.z_index })],
      ),
    );
  }
  setChildren(stage, stageNodes);

  const listNodes = sorted.map((layer) =>
    el("div", { className: "item-row" }, [
      el("div", { className: "item-main" }, [
        el("div", { className: "item-title" }, [
          el("span", { className: "mono", text: layer.id }),
          el("span", { className: "badge accent mono", text: layer.layer_type }),
          el("span", { className: "badge mono", text: layer.source }),
          el("span", {
            className: "badge " + (layer.safe_zone_ok ? "ok" : "danger"),
            text: layer.safe_zone_ok ? "Safe-Zone OK" : "نقض Safe-Zone",
          }),
        ]),
        el("div", {
          className: "item-meta mono",
          text:
            "rect(" +
            layer.rect.x +
            "," +
            layer.rect.y +
            " " +
            layer.rect.width +
            "x" +
            layer.rect.height +
            ")" +
            " | z=" +
            layer.z_index +
            " | opacity=" +
            layer.opacity +
            (layer.safe_zone_violations && layer.safe_zone_violations.length
              ? " | " + layer.safe_zone_violations.join(", ")
              : ""),
        }),
      ]),
    ]),
  );
  setChildren(document.getElementById("composer-layers-list"), listNodes);
}

async function runProjectLint() {
  if (!state.selectedProjectId) {
    return;
  }
  try {
    const res = await apiFetch(
      "/api/v1/projects/" + encodeURIComponent(state.selectedProjectId) + "/lint",
      { method: "POST" },
    );
    const rpt = res.qa_report;
    const nodes = [
      el("div", { className: "item-row" }, [
        el("strong", {
          text: rpt.passed
            ? "لینت ۱۶ قانونی: تایید شد (PASS)"
            : "لینت ۱۶ قانونی: دارای خطا (FAIL)",
        }),
        el("div", { className: "row-actions" }, [
          el("span", {
            className: "badge " + (rpt.error_count === 0 ? "ok" : "danger"),
            text: "Errors: " + rpt.error_count,
          }),
          el("span", {
            className: "badge " + (rpt.warn_count === 0 ? "ok" : "warn"),
            text: "Warnings: " + rpt.warn_count,
          }),
        ]),
      ]),
    ];
    for (const issue of rpt.issues || []) {
      const tone =
        issue.severity === "ERROR" ? "danger" : issue.severity === "WARN" ? "warn" : "cyan";
      nodes.push(
        el("div", { className: "item-row" }, [
          el("div", { className: "item-main" }, [
            el("div", { className: "item-title" }, [
              el("span", { className: "badge " + tone + " mono", text: issue.severity }),
              el("span", { className: "badge mono", text: issue.rule_id }),
            ]),
            el("div", { className: "item-meta", text: issue.message }),
          ]),
        ]),
      );
    }
    setChildren(document.getElementById("project-inspector-output"), nodes);
  } catch (err) {
    showToast("خطا در Lint: " + err.message, "err");
  }
}

async function runProjectPreflight() {
  if (!state.selectedProjectId) {
    return;
  }
  try {
    const res = await apiFetch(
      "/api/v1/projects/" + encodeURIComponent(state.selectedProjectId) + "/preflight",
      { method: "POST" },
    );
    const pf = res.preflight;
    const nodes = [
      el("div", { className: "item-row" }, [
        el("strong", {
          text: pf.can_proceed
            ? "برآورد پیش‌ازپرواز: مجاز به اجرا"
            : "برآورد پیش‌ازپرواز: مسدود",
        }),
        el("div", { className: "row-actions" }, [
          el("span", {
            className: "badge accent mono",
            text: "هزینه: " + pf.total_estimated_credits + " cr",
          }),
          el("span", {
            className: "badge ok mono",
            text: "صرفه‌جویی CAS: " + pf.saved_credits + " cr",
          }),
          el("span", {
            className: "badge cyan mono",
            text: "بلاک‌ها: " + pf.total_blocks,
          }),
        ]),
      ]),
    ];
    if (pf.reasons && pf.reasons.length > 0) {
      nodes.push(
        el("div", { className: "item-row" }, [
          el("span", {
            className: "badge danger",
            text: "دلایل مسدودی: " + pf.reasons.join(" | "),
          }),
        ]),
      );
    }
    for (const blk of res.blocks || []) {
      nodes.push(
        el("div", { className: "item-row" }, [
          el("div", { className: "item-main" }, [
            el("div", { className: "item-title" }, [
              el("span", {
                text: blk.is_hook_block ? "Block 0 (Hook)" : "Block " + blk.block_index,
              }),
              el("span", { className: "badge mono", text: blk.model_id }),
              el("span", {
                className: "badge mono",
                text: (blk.cache_key || "").slice(0, 12),
              }),
            ]),
            el("div", { className: "item-meta", text: blk.combined_tts_text }),
          ]),
        ]),
      );
    }
    setChildren(document.getElementById("project-inspector-output"), nodes);
  } catch (err) {
    showToast("خطا در Pre-Flight: " + err.message, "err");
  }
}

async function runProjectExportPlan() {
  if (!state.selectedProjectId) {
    return;
  }
  try {
    const res = await apiFetch(
      "/api/v1/projects/" + encodeURIComponent(state.selectedProjectId) + "/export-plan",
      { method: "POST" },
    );
    const m = res.export_manifest;
    const yt = m.youtube_shorts || {};
    const ig = m.instagram_reels || {};
    const tt = m.tiktok || {};

    const checklistItems = (yt.publish_checklist || []).map((line) => el("li", { text: line }));
    const nodes = [
      el("div", { className: "item-row" }, [
        el("div", { className: "item-main" }, [
          el("div", { className: "item-title" }, [
            el("span", { text: "YouTube Shorts Disclosure Gate" }),
            el("span", { className: "badge cyan mono", text: "privacy: " + yt.privacyStatus }),
            el("span", {
              className: "badge " + (yt.hasPaidProductPlacement ? "warn" : "ok"),
              text: yt.hasPaidProductPlacement ? "Paid Placement: YES" : "Paid Placement: NO",
            }),
            el("span", {
              className: "badge " + (yt.requires_synthetic_disclosure ? "danger" : "ok"),
              text: yt.requires_synthetic_disclosure
                ? "نیازمند تیک Synthetic در YT Studio"
                : "Synthetic Gate: آزاد",
            }),
          ]),
          el("div", {
            className: "item-meta",
            text:
              "Reels caption: " +
              ig.caption_char_count +
              "/" +
              ig.caption_max_chars +
              " • TikTok caption: " +
              tt.caption_char_count +
              "/" +
              tt.caption_max_chars +
              " • All Limits Valid: " +
              (m.all_char_limits_valid ? "YES" : "NO"),
          }),
        ]),
      ]),
      el("div", { className: "card" }, [
        el("div", { className: "kpi-label", text: "چک‌لیست انتشار یوتیوب استودیو:" }),
        el(
          "ul",
          { style: { margin: "6px 0 0", paddingRight: "18px", fontSize: "13px" } },
          checklistItems,
        ),
        yt.studio_deep_link
          ? el("div", { style: { marginTop: "10px" } }, [
              el("a", {
                href: yt.studio_deep_link,
                target: "_blank",
                rel: "noopener noreferrer",
                className: "badge accent mono",
                text: "باز کردن YouTube Studio Disclosure",
              }),
            ])
          : null,
      ]),
    ];
    setChildren(document.getElementById("project-inspector-output"), nodes);
  } catch (err) {
    showToast("خطا در Export Plan: " + err.message, "err");
  }
}

// -------------------------------------------------------------------------
// TAB 5: Persian Studio & Pronunciation Dictionary
// -------------------------------------------------------------------------
async function runPersianPreview(evt) {
  if (evt) {
    evt.preventDefault();
  }
  const displayText = document.getElementById("fa-display").value.trim();
  const ttsText = document.getElementById("fa-tts").value.trim();
  const maxChars = parseFiniteInt(document.getElementById("fa-max-chars").value, 22);
  const maxLines = parseFiniteInt(document.getElementById("fa-max-lines").value, 2);
  if (!displayText) {
    return;
  }

  try {
    const res = await apiFetch("/api/v1/projects/persian-preview", {
      method: "POST",
      body: {
        display_text: displayText,
        tts_text: ttsText || null,
        max_chars_per_line: maxChars,
        max_lines: maxLines,
      },
    });

    const host = document.getElementById("persian-preview-results");
    const tagBadges =
      (res.stripped_tags || []).length > 0
        ? res.stripped_tags.map((t) =>
            el("span", {
              className: "badge warn mono",
              text: typeof t === "string" ? t : JSON.stringify(t),
            }),
          )
        : [el("span", { className: "badge ok", text: "بدون تگ صوتی" })];

    const nbspVisual = String(res.orphan_bound || "").replace(/\u00a0/g, "⍽");
    const liveBdiLines = (res.bidi_html_lines || []).map((line) => buildSafeBdiLineNode(line));

    const cwRows = (res.token_crosswalk || []).slice(0, 12).map((row) => {
      const ttsJoined = Array.isArray(row.tts_tokens)
        ? row.tts_tokens.join(" ")
        : String(row.tts_token ?? row.tts ?? "");
      const displayIdx = row.display_index ?? "—";
      return el("tr", {}, [
        el("td", { text: String(row.display_token ?? row.display ?? "") }),
        el("td", { text: ttsJoined }),
        el("td", { className: "mono", text: String(displayIdx) }),
      ]);
    });

    setChildren(host, [
      el("div", { className: "caption-preview-box" }, liveBdiLines),
      el("div", { className: "spacer" }),
      el("div", { className: "list" }, [
        el("div", { className: "item-row" }, [
          el("div", { className: "item-main" }, [
            el("div", { className: "item-title", text: "تگ‌های صوتی حذف‌شده (Caption-Safe)" }),
            el("div", { className: "item-meta", text: res.caption_safe }),
          ]),
          el("div", { className: "row-actions" }, tagBadges),
        ]),
        el("div", { className: "item-row" }, [
          el("div", { className: "item-main" }, [
            el("div", { className: "item-title", text: "متن چسبانده‌شده با NBSP (⍽ = U+00A0)" }),
            el("div", { className: "item-meta", text: nbspVisual }),
          ]),
        ]),
        el("div", { className: "item-row" }, [
          el("div", { className: "item-main" }, [
            el("div", { className: "item-title", text: 'کد خروجی BiDi HTML (<bdi dir="ltr">)' }),
            el("pre", { className: "code-box", text: (res.bidi_html_lines || []).join("\n") }),
          ]),
        ]),
        cwRows.length > 0
          ? el("div", { className: "table-wrap" }, [
              el("table", {}, [
                el("thead", {}, [
                  el("tr", {}, [
                    el("th", { text: "توکن نمایشی" }),
                    el("th", { text: "توکن TTS" }),
                    el("th", { text: "#" }),
                  ]),
                ]),
                el("tbody", {}, cwRows),
              ]),
            ])
          : null,
      ]),
    ]);
  } catch (err) {
    showToast("خطا در پیش‌نمایش فارسی: " + err.message, "err");
  }
}

async function loadPronDict() {
  try {
    const res = await apiFetch("/api/v1/pronunciation-dict");
    state.pronEntries = res.entries || [];
    renderPronList();
  } catch (err) {
    if (err.status !== 401) {
      showToast("خطا در خواندن دیکشنری تلفظ: " + err.message, "err");
    }
  }
}

function renderPronList() {
  const list = document.getElementById("pron-list");
  document.getElementById("pron-count").textContent = state.pronEntries.length + " مدخل";
  if (state.pronEntries.length === 0) {
    setChildren(list, el("div", { className: "empty", text: "دیکشنری تلفظ خالی است." }));
    return;
  }
  const rows = state.pronEntries.map((entry) =>
    el("div", { className: "item-row" }, [
      el("div", { className: "item-main" }, [
        el("div", { className: "item-title" }, [
          el("span", { className: "mono", text: entry.term }),
          el("span", { text: "→" }),
          el("span", { text: entry.replacement }),
          el("span", { className: "badge accent mono", text: entry.rule_type }),
          el("span", { className: "badge mono", text: entry.lang }),
        ]),
        entry.notes || entry.alphabet
          ? el("div", {
              className: "item-meta",
              text:
                (entry.alphabet ? "الفبا: " + entry.alphabet + " • " : "") + (entry.notes || ""),
            })
          : null,
      ]),
      el("button", {
        type: "button",
        className: "btn-sm btn-danger",
        text: "حذف",
        onClick: async () => {
          try {
            await apiFetch("/api/v1/pronunciation-dict/" + encodeURIComponent(entry.term), {
              method: "DELETE",
            });
            showToast("مدخل «" + entry.term + "» حذف شد.", "ok");
            loadPronDict();
          } catch (err) {
            showToast("خطا در حذف مدخل: " + err.message, "err");
          }
        },
      }),
    ]),
  );
  setChildren(list, rows);
}

// -------------------------------------------------------------------------
// TAB 6: Visual Studio v2.0 (6 Mobbin-Verified UX Patterns)
// -------------------------------------------------------------------------
const STUDIO_CAPTION_PRESETS = [
  {
    id: "bold_gold_pill",
    label: "طلایی پرکنتراست",
    sampleGlyph: "ابج",
    sampleWord: "پرشین‌کرفت",
  },
  {
    id: "swiss_ink_box",
    label: "جوهر سوئیسی",
    sampleGlyph: "ابج",
    sampleWord: "پرشین‌کرفت",
  },
  {
    id: "neon_outline",
    label: "نئون سایبری",
    sampleGlyph: "ابج",
    sampleWord: "پرشین‌کرفت",
  },
  {
    id: "clean_glass",
    label: "شیشه‌ای شفاف",
    sampleGlyph: "ابج",
    sampleWord: "پرشین‌کرفت",
  },
  {
    id: "comic_pop",
    label: "کمیک پاپ",
    sampleGlyph: "ابج",
    sampleWord: "پرشین‌کرفت",
  },
];

const STUDIO_DEFAULT_ASPECTS = [
  { id: "9:16", width: 1080, height: 1920, label: "۹:۱۶ عمودی (Shorts/Reels)" },
  { id: "16:9", width: 1920, height: 1080, label: "۱۶:۹ افقی (YouTube/Aparat)" },
  { id: "1:1", width: 1080, height: 1080, label: "۱:۱ مربعی (Telegram/Feed)" },
  { id: "4:5", width: 1080, height: 1350, label: "۴:۵ فید اینستاگرام" },
];

const STUDIO_ASPECT_DEFAULT_SAFEZONE = {
  "9:16": "youtube_shorts",
  "16:9": "youtube_16x9",
  "1:1": "square_1x1",
  "4:5": "instagram_feed_4x5",
};

const STUDIO_SAFEZONE_ASPECT_MAP = {
  youtube_shorts: "9:16",
  instagram_reels: "9:16",
  tiktok: "9:16",
  triple_safe: "9:16",
  universal: "9:16",
  youtube_16x9: "16:9",
  aparat_16x9: "16:9",
  square_1x1: "1:1",
  instagram_feed_4x5: "4:5",
};

const STUDIO_FALLBACK_SAFEZONES = {
  youtube_shorts: {
    canvas: { width: 1080, height: 1920 },
    safe_area: { x: 48, y: 220, width: 884, height: 1240 },
  },
  instagram_reels: {
    canvas: { width: 1080, height: 1920 },
    safe_area: { x: 54, y: 240, width: 866, height: 1200 },
  },
  tiktok: {
    canvas: { width: 1080, height: 1920 },
    safe_area: { x: 60, y: 250, width: 840, height: 1120 },
  },
  triple_safe: {
    canvas: { width: 1080, height: 1920 },
    safe_area: { x: 50, y: 380, width: 840, height: 1040 },
  },
  universal: {
    canvas: { width: 1080, height: 1920 },
    safe_area: { x: 60, y: 250, width: 840, height: 1120 },
  },
  youtube_16x9: {
    canvas: { width: 1920, height: 1080 },
    safe_area: { x: 96, y: 64, width: 1728, height: 860 },
  },
  aparat_16x9: {
    canvas: { width: 1920, height: 1080 },
    safe_area: { x: 96, y: 72, width: 1728, height: 848 },
  },
  square_1x1: {
    canvas: { width: 1080, height: 1080 },
    safe_area: { x: 54, y: 72, width: 972, height: 880 },
  },
  instagram_feed_4x5: {
    canvas: { width: 1080, height: 1350 },
    safe_area: { x: 54, y: 90, width: 972, height: 1110 },
  },
};

const STUDIO_FALLBACK_THEMES = [
  {
    id: "blueprint_puppet",
    name: "Blueprint Puppet Studio",
    family: "blueprint_technical",
    palette: {
      background: "#0B1F3A",
      background_end: "#051226",
      surface: "#122C50",
      primary: "#38BDF8",
      accent: "#F97316",
      text_primary: "#F8FAFC",
      text_muted: "#94A3B8",
      active_word: "#38BDF8",
      active_ink: "#090D16",
    },
    css_vars: {
      "--sc-bg": "#0B1F3A",
      "--sc-bg-end": "#051226",
      "--sc-surface": "#122C50",
      "--sc-primary": "#38BDF8",
      "--sc-accent": "#F97316",
      "--sc-text-color": "#F8FAFC",
      "--sc-text-muted": "#94A3B8",
      "--sc-active-word": "#38BDF8",
      "--sc-active-ink": "#090D16",
      "--sc-radius-md": "14px",
    },
  },
];

const STUDIO_DEFAULT_VIDEOMD = [
  "---",
  "id: studio_v2_preview",
  "title: معرفی استودیو بصری PersianCraft v2.0",
  "lang: fa",
  "capsule: persian_explainer",
  "aspect_ratio: 9:16",
  "style_pack_id: blueprint_puppet",
  "safe_zone_profile: youtube_shorts",
  "fps: 60",
  "---",
  "",
  "## Beat b0 [hook]",
  "- scene_type: blueprint_puppet",
  "- duration_ms: 2800",
  "- transition_in: cut",
  "Display: چرا معماری ماژولار PersianCraft رندر ۶۰ فریم پایدار می‌دهد؟",
  "",
  "## Beat b1",
  "- scene_type: data_kpi_chart",
  "- duration_ms: 3600",
  "- transition_in: slide_left",
  "Display: با ۸ تم DTCG و ۵ کپسول ژانر، کل ویدیو در چند ثانیه آماده می‌شود.",
  "",
  "## Beat b2",
  "- scene_type: kinetic_typo",
  "- duration_ms: 3600",
  "- transition_in: crossfade",
  "Display: همین حالا کپسول دلخواه را انتخاب و پیش‌نمایش Safe-Zone را بررسی کنید.",
].join("\n");

function isSafeStudioCssValue(value) {
  const raw = String(value ?? "").trim();
  if (!raw || raw.length > 220) {
    return false;
  }
  return !/[<>;{}\r\n\0]|url\s*\(|javascript\s*:|expression\s*\(|@import/i.test(raw);
}

function formatStudioTimecode(ms) {
  const clamped = Math.max(0, Math.round(Number(ms) || 0));
  const totalSeconds = Math.floor(clamped / 1000);
  const minutes = Math.floor(totalSeconds / 60);
  const seconds = totalSeconds % 60;
  const centis = Math.floor((clamped % 1000) / 10);
  return (
    String(minutes).padStart(2, "0") +
    ":" +
    String(seconds).padStart(2, "0") +
    "." +
    String(centis).padStart(2, "0")
  );
}

function decodeStudioVideoMdScalar(rawValue) {
  const trimmed = String(rawValue || "").trim();
  if (!trimmed) {
    return "";
  }
  if (trimmed.length >= 2 && trimmed.startsWith('"') && trimmed.endsWith('"')) {
    try {
      const parsed = JSON.parse(trimmed);
      if (typeof parsed === "string") {
        return parsed;
      }
    } catch {
      return trimmed.slice(1, -1);
    }
  }
  if (trimmed.length >= 2 && trimmed.startsWith("'") && trimmed.endsWith("'")) {
    return trimmed.slice(1, -1);
  }
  return trimmed;
}

function parseStudioVideoMd(rawText) {
  const lines = String(rawText ?? "").split(/\r?\n/);
  const beats = [];
  let inFrontmatter = false;
  let seenContent = false;
  let current = null;

  function flushCurrent() {
    if (!current) {
      return;
    }
    const text = current.displayLines.join(" ").trim() || "صحنه " + current.id;
    beats.push({
      id: current.id,
      is_hook: current.is_hook,
      scene_type: current.scene_type || "blueprint_puppet",
      transition_in: current.transition_in || "cut",
      target_duration_ms: Math.max(400, current.target_duration_ms || 2600),
      display_text: text,
    });
    current = null;
  }

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    if (!seenContent && trimmed === "---") {
      inFrontmatter = true;
      seenContent = true;
      continue;
    }
    if (inFrontmatter) {
      if (trimmed === "---") {
        inFrontmatter = false;
      }
      continue;
    }
    if (trimmed) {
      seenContent = true;
    }

    const beatMatch = /^##\s+Beat\s+([A-Za-z0-9_-]+)(?:\s+(\[hook\]))?/i.exec(trimmed);
    if (beatMatch) {
      flushCurrent();
      current = {
        id: beatMatch[1],
        is_hook: Boolean(beatMatch[2]),
        scene_type: "blueprint_puppet",
        transition_in: "cut",
        target_duration_ms: 2600,
        displayLines: [],
      };
      continue;
    }

    if (!current) {
      continue;
    }

    if (trimmed.startsWith("- scene_type:")) {
      current.scene_type =
        decodeStudioVideoMdScalar(trimmed.slice("- scene_type:".length)) || current.scene_type;
    } else if (trimmed.startsWith("- transition_in:")) {
      current.transition_in =
        decodeStudioVideoMdScalar(trimmed.slice("- transition_in:".length)) ||
        current.transition_in;
    } else if (trimmed.startsWith("- duration_ms:") || trimmed.startsWith("- target_duration_ms:")) {
      const idx = trimmed.indexOf(":");
      current.target_duration_ms = parseFiniteInt(trimmed.slice(idx + 1).trim(), 2600);
    } else if (/^(?:-\s*)?(?:display|display_text)\s*:/i.test(trimmed)) {
      const idx = trimmed.indexOf(":");
      const text = decodeStudioVideoMdScalar(trimmed.slice(idx + 1));
      if (text) {
        current.displayLines.push(text);
      }
    } else if (
      trimmed &&
      !trimmed.startsWith("-") &&
      !/^(?:TTS|Audio|Notes)\s*:/i.test(trimmed)
    ) {
      current.displayLines.push(trimmed);
    }
  }
  flushCurrent();

  if (beats.length === 0) {
    beats.push({
      id: "b0",
      is_hook: true,
      scene_type: "blueprint_puppet",
      transition_in: "cut",
      target_duration_ms: 3000,
      display_text: "متن اسکریپت VIDEO.md را در پنل چپ وارد کنید.",
    });
  }

  let cursorMs = 0;
  for (const beat of beats) {
    beat.start_ms = cursorMs;
    cursorMs += beat.target_duration_ms;
    beat.end_ms = cursorMs;
  }
  return { beats: beats, totalDurationMs: Math.max(1000, cursorMs) };
}

function getStudioThemes() {
  return state.studio.themes.length > 0 ? state.studio.themes : STUDIO_FALLBACK_THEMES;
}

function applyStudioTheme(themeId) {
  const themes = getStudioThemes();
  const pack = themes.find((t) => t.id === themeId) || themes[0];
  if (!pack) {
    return;
  }
  state.studio.selectedThemeId = pack.id;

  const stage = document.getElementById("studio-live-stage");
  const cssVars = pack.css_vars || {};
  const allowedKeys = [
    "--sc-bg",
    "--sc-bg-end",
    "--sc-surface",
    "--sc-primary",
    "--sc-accent",
    "--sc-text-color",
    "--sc-text-muted",
    "--sc-active-word",
    "--sc-active-ink",
    "--sc-radius-md",
    "--sc-font-headline",
    "--sc-font-caption",
    "--sc-motion-ease",
  ];
  for (const key of allowedKeys) {
    if (cssVars[key] && isSafeStudioCssValue(cssVars[key])) {
      stage.style.setProperty(key, String(cssVars[key]));
    }
  }
  if (pack.palette) {
    if (pack.palette.background && isSafeStudioCssValue(pack.palette.background)) {
      stage.style.setProperty("--sc-bg", pack.palette.background);
    }
    if (pack.palette.background_end && isSafeStudioCssValue(pack.palette.background_end)) {
      stage.style.setProperty("--sc-bg-end", pack.palette.background_end);
    }
  }

  const badge = document.getElementById("studio-active-theme-badge");
  if (badge) {
    badge.textContent = pack.id;
  }
  renderStudioThemeGrid();
  updateStudioBrandPackCmd();
}

function renderStudioThemeGrid() {
  const host = document.getElementById("studio-theme-grid");
  if (!host) {
    return;
  }
  const themes = getStudioThemes();
  const countEl = document.getElementById("studio-themes-count");
  if (countEl) {
    countEl.textContent = themes.length + " تم";
  }

  const cards = themes.map((pack) => {
    const pal = pack.palette || {};
    const bg = isSafeStudioCssValue(pal.background) ? pal.background : "#0B1F3A";
    const bgEnd = isSafeStudioCssValue(pal.background_end) ? pal.background_end : bg;
    const primary = isSafeStudioCssValue(pal.primary) ? pal.primary : "#38BDF8";
    const accent = isSafeStudioCssValue(pal.accent) ? pal.accent : "#F97316";
    const textCol = isSafeStudioCssValue(pal.text_primary) ? pal.text_primary : "#F8FAFC";
    const isActive = pack.id === state.studio.selectedThemeId;

    return el(
      "button",
      {
        type: "button",
        className: "theme-mini-card",
        "aria-pressed": isActive ? "true" : "false",
        dataset: { themeId: pack.id },
        onClick: () => applyStudioTheme(pack.id),
      },
      [
        el(
          "span",
          {
            className: "theme-swatch-box",
            style: { background: "linear-gradient(135deg, " + bg + ", " + bgEnd + ")" },
          },
          [
            el("span", {
              className: "theme-swatch-bar",
              style: { background: textCol },
            }),
            el("span", { className: "theme-swatch-dots" }, [
              el("span", {
                className: "swatch-dot",
                style: { background: primary },
                title: "primary",
              }),
              el("span", {
                className: "swatch-dot",
                style: { background: accent },
                title: "accent",
              }),
              el("span", {
                className: "swatch-dot",
                style: { background: textCol },
                title: "text",
              }),
            ]),
          ],
        ),
        el("span", { className: "theme-card-name", text: pack.name || pack.id }),
        el("span", {
          className: "theme-card-family mono",
          text: (pack.family || "theme_v2") + " • " + pack.id,
        }),
      ],
    );
  });
  setChildren(host, cards);
}

function getSafeZoneProfileData(profileId) {
  const raw = state.studio.safeZones || {};
  const profiles = raw.profiles && typeof raw.profiles === "object" ? raw.profiles : raw;
  const fallbackCanvas =
    raw.canvas && typeof raw.canvas === "object" ? raw.canvas : { width: 1080, height: 1920 };
  const found = profiles[profileId] || STUDIO_FALLBACK_SAFEZONES[profileId];
  if (!found) {
    return {
      canvas: fallbackCanvas,
      safe_area: { x: 60, y: 250, width: 840, height: 1120 },
    };
  }
  return {
    canvas: found.canvas || fallbackCanvas,
    safe_area: found.safe_area || { x: 60, y: 250, width: 840, height: 1120 },
  };
}

function renderStudioAspectAndSafeZone() {
  const aspect = state.studio.selectedAspect || "9:16";
  const profileId = state.studio.selectedSafeZone || "youtube_shorts";

  // Update aspect pill buttons
  const switcher = document.getElementById("studio-aspect-switcher");
  if (switcher) {
    const aspects =
      state.studio.aspectRatios.length > 0 ? state.studio.aspectRatios : STUDIO_DEFAULT_ASPECTS;
    const pills = aspects.map((item) =>
      el("button", {
        type: "button",
        className: "aspect-pill",
        dataset: { aspect: item.id },
        "aria-pressed": item.id === aspect ? "true" : "false",
        text: item.label || item.id,
        onClick: () => setStudioAspect(item.id),
      }),
    );
    setChildren(switcher, pills);
  }

  const selectEl = document.getElementById("studio-safezone-select");
  if (selectEl && selectEl.value !== profileId) {
    selectEl.value = profileId;
  }

  const stage = document.getElementById("studio-live-stage");
  if (stage) {
    stage.classList.remove("aspect-9-16", "aspect-16-9", "aspect-1-1", "aspect-4-5");
    stage.classList.add("aspect-" + aspect.replace(":", "-"));
  }

  const data = getSafeZoneProfileData(profileId);
  const cw = Math.max(1, Number(data.canvas.width || 1080));
  const ch = Math.max(1, Number(data.canvas.height || 1920));
  const sa = data.safe_area;

  const box = document.getElementById("studio-stage-safezone");
  if (box && sa) {
    box.style.left = (sa.x / cw) * 100 + "%";
    box.style.top = (sa.y / ch) * 100 + "%";
    box.style.width = (sa.width / cw) * 100 + "%";
    box.style.height = (sa.height / ch) * 100 + "%";
  }

  const szLabel = document.getElementById("studio-safezone-label");
  if (szLabel) {
    szLabel.textContent = "SAFE • " + profileId;
  }

  const metaEl = document.getElementById("studio-stage-meta");
  if (metaEl) {
    metaEl.textContent = aspect + " • " + cw + "×" + ch + " • " + profileId;
  }

  renderStudioPlatformChrome(aspect, profileId);
}

function renderStudioPlatformChrome(aspect, profileId) {
  const chrome = document.getElementById("studio-stage-chrome");
  if (!chrome) {
    return;
  }
  if (aspect === "9:16") {
    setChildren(chrome, [
      el("div", { className: "chrome-vertical-actions" }, [
        el("span", { className: "chrome-dot-btn", text: "♥" }),
        el("span", { className: "chrome-dot-btn", text: "💬" }),
        el("span", { className: "chrome-dot-btn", text: "↗" }),
        el("span", { className: "chrome-dot-btn", text: "♫" }),
      ]),
      el("div", { className: "chrome-bottom-meta" }, [
        el("span", { className: "chrome-meta-bar", style: { width: "44%" } }),
        el("span", { className: "chrome-meta-bar", style: { width: "78%" } }),
      ]),
    ]);
  } else if (aspect === "16:9") {
    const platLabel = profileId === "aparat_16x9" ? "Aparat 16:9" : "YouTube 16:9";
    setChildren(chrome, [
      el("div", { className: "chrome-landscape-bar" }, [
        el("span", { text: "▶  " + platLabel }),
        el("span", { text: "HD 60fps" }),
      ]),
    ]);
  } else {
    const feedLabel = aspect === "4:5" ? "Instagram Feed 4:5" : "Square Feed 1:1";
    setChildren(chrome, [
      el("div", { className: "chrome-feed-bar" }, [
        el("span", { text: "♥  💬  ✈" }),
        el("span", { text: feedLabel }),
      ]),
    ]);
  }
}

function setStudioAspect(aspectId) {
  state.studio.selectedAspect = aspectId;
  const currentSzAspect = STUDIO_SAFEZONE_ASPECT_MAP[state.studio.selectedSafeZone];
  if (currentSzAspect !== aspectId) {
    state.studio.selectedSafeZone = STUDIO_ASPECT_DEFAULT_SAFEZONE[aspectId] || "youtube_shorts";
  }
  renderStudioAspectAndSafeZone();
}

function setStudioSafeZone(profileId) {
  state.studio.selectedSafeZone = profileId;
  const mappedAspect = STUDIO_SAFEZONE_ASPECT_MAP[profileId];
  if (mappedAspect && mappedAspect !== state.studio.selectedAspect) {
    state.studio.selectedAspect = mappedAspect;
  }
  renderStudioAspectAndSafeZone();
}

function applyStudioCaptionPreset(presetId) {
  state.studio.captionPresetId = presetId;
  const captionEl = document.getElementById("studio-stage-caption");
  if (captionEl) {
    for (const item of STUDIO_CAPTION_PRESETS) {
      captionEl.classList.remove("cap-preset-" + item.id);
    }
    captionEl.classList.add("cap-preset-" + presetId);
  }
  const badge = document.getElementById("studio-active-caption-badge");
  if (badge) {
    badge.textContent = presetId;
  }
  renderStudioCaptionPresets();
}

function renderStudioCaptionPresets() {
  const host = document.getElementById("studio-caption-presets");
  if (!host) {
    return;
  }
  const nodes = STUDIO_CAPTION_PRESETS.map((preset) => {
    const isActive = preset.id === state.studio.captionPresetId;
    return el(
      "button",
      {
        type: "button",
        className: "caption-preset-card",
        dataset: { captionPreset: preset.id },
        "aria-pressed": isActive ? "true" : "false",
        onClick: () => applyStudioCaptionPreset(preset.id),
      },
      [
        el("span", { className: "caption-abj-sample cap-preset-" + preset.id }, [
          el("span", { className: "caption-abj-glyph", text: preset.sampleGlyph }),
          el("span", { className: "caption-abj-word", text: preset.sampleWord }),
        ]),
        el("span", { className: "theme-card-name", text: preset.label }),
        el("span", { className: "theme-card-family mono", text: preset.id }),
      ],
    );
  });
  setChildren(host, nodes);
}

function renderStudioCapsuleSelectors() {
  const capSel = document.getElementById("studio-capsule-select");
  if (capSel) {
    const capsules =
      state.studio.capsules.length > 0
        ? state.studio.capsules
        : [
            {
              id: "persian_explainer",
              name: "Persian Explainer",
              default_aspect_ratio: "9:16",
              default_style_pack_id: "blueprint_puppet",
              default_scene_type: "blueprint_puppet",
              recommended_scene_types: ["blueprint_puppet", "data_kpi_chart", "kinetic_typo"],
              default_tone_id: "fast_viral_explainer",
            },
          ];
    const opts = capsules.map((cap) =>
      el("option", {
        value: cap.id,
        text: (cap.name || cap.id) + " (" + (cap.default_aspect_ratio || "9:16") + ")",
      }),
    );
    setChildren(capSel, opts);
    if (capsules.some((c) => c.id === state.studio.selectedCapsuleId)) {
      capSel.value = state.studio.selectedCapsuleId;
    } else if (capsules[0]) {
      state.studio.selectedCapsuleId = capsules[0].id;
      capSel.value = capsules[0].id;
    }
  }

  const toneSel = document.getElementById("studio-tone-select");
  if (toneSel) {
    const tones =
      state.studio.tones.length > 0
        ? state.studio.tones
        : [
            { id: "fast_viral_explainer", name_fa: "توضیحی سریع وایرال" },
            { id: "conversational_tehrani", name_fa: "محاوره‌ای تهرانی" },
          ];
    const toneOpts = tones.map((t) =>
      el("option", {
        value: t.id,
        text: (t.name_fa || t.name_en || t.id) + " (" + t.id + ")",
      }),
    );
    setChildren(toneSel, toneOpts);
    if (tones.some((t) => t.id === state.studio.selectedToneId)) {
      toneSel.value = state.studio.selectedToneId;
    }
  }

  const scenesBadge = document.getElementById("studio-scenes-count-badge");
  if (scenesBadge) {
    const cnt = state.studio.scenes.length || 7;
    scenesBadge.textContent = cnt + " scenes";
  }
}

function applySelectedCapsuleTemplate() {
  const capId = state.studio.selectedCapsuleId;
  const cap = state.studio.capsules.find((c) => c.id === capId);
  if (!cap) {
    return;
  }
  const recScenes =
    Array.isArray(cap.recommended_scene_types) && cap.recommended_scene_types.length > 0
      ? cap.recommended_scene_types
      : [cap.default_scene_type || "blueprint_puppet"];
  const scene0 = cap.default_scene_type || recScenes[0];
  const scene1 = recScenes[1] || scene0;
  const scene2 = recScenes[2] || recScenes[0];
  const aspect = cap.default_aspect_ratio || "9:16";
  const safeZone = STUDIO_ASPECT_DEFAULT_SAFEZONE[aspect] || "youtube_shorts";
  const themeId = cap.default_style_pack_id || state.studio.selectedThemeId;
  const toneId = cap.default_tone_id || state.studio.selectedToneId;

  state.studio.selectedToneId = toneId;
  const toneSel = document.getElementById("studio-tone-select");
  if (toneSel && toneId) {
    toneSel.value = toneId;
  }

  const templateMd = [
    "---",
    "id: " + cap.id + "_draft",
    "title: " + (cap.name || cap.id),
    "lang: fa",
    "capsule: " + cap.id,
    "aspect_ratio: " + aspect,
    "style_pack_id: " + themeId,
    "safe_zone_profile: " + safeZone,
    "tone_id: " + toneId,
    "fps: 60",
    "---",
    "",
    "## Beat b0 [hook]",
    "- scene_type: " + scene0,
    "- duration_ms: 2600",
    "- transition_in: cut",
    "Display: قلاب آغازین کپسول " + (cap.name || cap.id) + " برای جذب سریع مخاطب!",
    "",
    "## Beat b1",
    "- scene_type: " + scene1,
    "- duration_ms: 3400",
    "- transition_in: slide_left",
    "Display: نمایش بصری نکته کلیدی با هماهنگی کامل تم و فونت فارسی.",
    "",
    "## Beat b2",
    "- scene_type: " + scene2,
    "- duration_ms: 3000",
    "- transition_in: crossfade",
    "Display: جمع‌بندی سریع و دعوت به اقدام شفاف در کادر ایمن پلتفرم.",
  ].join("\n");

  const editor = document.getElementById("studio-videomd-editor");
  if (editor) {
    editor.value = templateMd;
  }
  applyStudioTheme(themeId);
  setStudioAspect(aspect);
  syncStudioFromVideoMd();
  updateStudioBrandPackCmd();
  showToast("الگوی کپسول «" + (cap.name || cap.id) + "» بارگذاری شد.", "ok");
}

function syncStudioFromVideoMd() {
  const editor = document.getElementById("studio-videomd-editor");
  if (!editor) {
    return;
  }
  const parsed = parseStudioVideoMd(editor.value);
  state.studio.beats = parsed.beats;
  state.studio.totalDurationMs = parsed.totalDurationMs;

  const scrubber = document.getElementById("studio-frame-scrubber");
  if (scrubber) {
    scrubber.max = String(parsed.totalDurationMs);
    if (state.studio.scrubberMs > parsed.totalDurationMs) {
      state.studio.scrubberMs = 0;
    }
    scrubber.value = String(state.studio.scrubberMs);
  }
  renderStudioStageAtTime(state.studio.scrubberMs);
}

function renderStudioStoryboard() {
  const host = document.getElementById("studio-storyboard-cards");
  if (!host) {
    return;
  }
  const beats = state.studio.beats;
  const countBadge = document.getElementById("studio-storyboard-count");
  if (countBadge) {
    countBadge.textContent = beats.length + " بیت";
  }

  const cards = beats.map((beat, idx) => {
    const isActive = idx === state.studio.activeBeatIndex;
    const secStr = (beat.target_duration_ms / 1000).toFixed(1) + "s";
    return el(
      "button",
      {
        type: "button",
        role: "listitem",
        className: "storyboard-card" + (isActive ? " active" : ""),
        dataset: { beatId: beat.id },
        onClick: () => {
          state.studio.scrubberMs = beat.start_ms;
          const scrubber = document.getElementById("studio-frame-scrubber");
          if (scrubber) {
            scrubber.value = String(beat.start_ms);
          }
          renderStudioStageAtTime(beat.start_ms);
        },
      },
      [
        el("div", { className: "storyboard-card-head" }, [
          el("div", { className: "row-actions" }, [
            el("span", { className: "badge mono", text: beat.id }),
            beat.is_hook ? el("span", { className: "badge warn mono", text: "[HOOK]" }) : null,
            el("span", { className: "badge accent mono", text: beat.scene_type }),
          ]),
          el("div", { className: "row-actions" }, [
            el("span", { className: "badge cyan mono", text: beat.transition_in }),
            el("span", { className: "badge ok mono", text: secStr }),
          ]),
        ]),
        el("div", { className: "storyboard-card-text", text: beat.display_text }),
      ],
    );
  });
  setChildren(host, cards);
}

function renderStudioStageAtTime(ms) {
  const total = Math.max(1000, state.studio.totalDurationMs || 10000);
  const clampedMs = Math.max(0, Math.min(total, Number(ms) || 0));
  state.studio.scrubberMs = clampedMs;

  const beats = state.studio.beats;
  let activeIdx = 0;
  for (let i = 0; i < beats.length; i += 1) {
    if (clampedMs >= beats[i].start_ms && clampedMs <= beats[i].end_ms) {
      activeIdx = i;
      break;
    }
  }
  state.studio.activeBeatIndex = activeIdx;
  const activeBeat = beats[activeIdx] || {
    id: "b0",
    is_hook: true,
    scene_type: "blueprint_puppet",
    start_ms: 0,
    target_duration_ms: 3000,
    display_text: "پرشین‌کرفت استودیو",
  };

  const scenePill = document.getElementById("studio-stage-scene-type");
  if (scenePill) {
    scenePill.textContent =
      (activeBeat.is_hook ? "[HOOK] " : "") + activeBeat.scene_type + " • " + activeBeat.id;
  }

  const headline = document.getElementById("studio-stage-headline");
  if (headline) {
    headline.textContent = activeBeat.display_text;
  }

  // Deterministic active-word highlight inside the live Persian caption bar
  const captionHost = document.getElementById("studio-stage-caption");
  if (captionHost) {
    const words = String(activeBeat.display_text || "ابج پرشین‌کرفت")
      .split(/\s+/)
      .filter(Boolean);
    const localProgress = Math.max(
      0,
      Math.min(0.999, (clampedMs - activeBeat.start_ms) / Math.max(1, activeBeat.target_duration_ms)),
    );
    const activeWordIdx = words.length > 0 ? Math.floor(localProgress * words.length) : 0;
    const windowStart = Math.max(0, Math.min(activeWordIdx - 2, Math.max(0, words.length - 5)));
    const slice = words.slice(windowStart, windowStart + 5);
    const captionNodes = [];
    for (let i = 0; i < slice.length; i += 1) {
      const globalIdx = windowStart + i;
      if (i > 0) {
        captionNodes.push(document.createTextNode(" "));
      }
      if (globalIdx === activeWordIdx) {
        captionNodes.push(el("span", { className: "caption-active-token", text: slice[i] }));
      } else {
        captionNodes.push(el("span", { text: slice[i] }));
      }
    }
    setChildren(captionHost, captionNodes);
  }

  const pct = Math.min(100, Math.max(0, (clampedMs / total) * 100));
  const fill = document.getElementById("studio-stage-progress");
  if (fill) {
    fill.style.width = pct.toFixed(1) + "%";
  }

  const tc = document.getElementById("studio-timecode-readout");
  if (tc) {
    tc.textContent = formatStudioTimecode(clampedMs) + " / " + formatStudioTimecode(total);
  }

  const frameNum = Math.round((clampedMs / 1000) * 60);
  const frameEl = document.getElementById("studio-frame-readout");
  if (frameEl) {
    frameEl.textContent = "Beat " + activeBeat.id + " • f" + frameNum;
  }

  renderStudioStoryboard();
}

function stopStudioPlayback() {
  if (state.studio.playTimerId !== null) {
    window.clearInterval(state.studio.playTimerId);
    state.studio.playTimerId = null;
  }
  state.studio.playing = false;
  const btn = document.getElementById("btn-studio-play-toggle");
  if (btn) {
    btn.textContent = "پخش";
    btn.setAttribute("aria-pressed", "false");
  }
}

function toggleStudioPlayback() {
  if (state.studio.playing) {
    stopStudioPlayback();
    return;
  }
  state.studio.playing = true;
  const btn = document.getElementById("btn-studio-play-toggle");
  if (btn) {
    btn.textContent = "توقف";
    btn.setAttribute("aria-pressed", "true");
  }
  state.studio.playTimerId = window.setInterval(() => {
    const total = Math.max(1000, state.studio.totalDurationMs || 10000);
    let nextMs = state.studio.scrubberMs + 50;
    if (nextMs > total) {
      nextMs = 0;
    }
    const scrubber = document.getElementById("studio-frame-scrubber");
    if (scrubber) {
      scrubber.value = String(nextMs);
    }
    renderStudioStageAtTime(nextMs);
  }, 50);
}

function updateStudioBrandPackCmd() {
  const pre = document.getElementById("studio-brandpack-cmd");
  if (!pre) {
    return;
  }
  const themeId = state.studio.selectedThemeId || "blueprint_puppet";
  const capId = state.studio.selectedCapsuleId || "persian_explainer";
  const activeKitId = state.studio.activeBrandKitId || "";
  const safePackId = (activeKitId || "channel_brand_pack")
    .replace(/[^a-z0-9_-]/gi, "_")
    .toLowerCase();
  const safeKitLiteral = activeKitId.replace(/[^a-z0-9_-]/gi, "_");
  const lines = [
    "python -c \"from pathlib import Path;",
    "from persiancraft.core.brand_pack import export_brand_pack_zip;",
  ];
  if (safeKitLiteral) {
    lines.push(
      "from persiancraft.core.container import build_container;",
      "from persiancraft.core.domain import BrandKitSpec;",
      "c = build_container();",
      "row = c.db.get_brand_kit('" + safeKitLiteral + "');",
      "kit = BrandKitSpec.model_validate_json(row['spec_json']) if row else None;",
    );
  }
  lines.push(
    "export_brand_pack_zip(",
    "  Path('exports/" + safePackId + ".zip'),",
    "  pack_id='" + safePackId + "',",
    "  name='" + safePackId + "',",
    "  theme_pack='" + themeId + "',",
    "  genre_capsule='" + capId + "',",
    ...(safeKitLiteral ? ["  brand_kit=kit,"] : []),
    ")\"",
  );
  pre.textContent = lines.join("\n");
}

function applyBrandKitToStudio(kit) {
  state.studio.activeBrandKitId = kit.id;
  const badge = document.getElementById("studio-active-brandkit-badge");
  if (badge) {
    badge.textContent = "BrandKit: " + kit.id;
  }
  const wmEl = document.getElementById("studio-stage-watermark");
  if (wmEl) {
    wmEl.textContent = "@" + kit.id;
  }
  if (kit.safe_zone_profile && STUDIO_SAFEZONE_ASPECT_MAP[kit.safe_zone_profile]) {
    setStudioSafeZone(kit.safe_zone_profile);
  }
  if (kit.style_pack_id && getStudioThemes().some((t) => t.id === kit.style_pack_id)) {
    applyStudioTheme(kit.style_pack_id);
  }
  renderStudioBrandDrawerList();
  updateStudioBrandPackCmd();
  showToast("کیت برند «" + kit.name + "» روی استودیو اعمال شد.", "ok");
}

function renderStudioBrandDrawerList() {
  const host = document.getElementById("studio-drawer-brandkits-list");
  if (!host) {
    return;
  }
  if (state.brandKits.length === 0) {
    setChildren(
      host,
      el("div", {
        className: "empty",
        text: "کیت برندی ثبت نشده است. از تب «برند، واترمارک و تبلیغات» یک BrandKit بسازید.",
      }),
    );
    return;
  }

  const rows = state.brandKits.map((bk) => {
    const isSel = bk.id === state.studio.activeBrandKitId;
    return el("div", { className: "item-row" + (isSel ? " selected" : "") }, [
      el("div", { className: "item-main" }, [
        el("div", { className: "item-title" }, [
          el("span", { text: bk.name || bk.id }),
          el("span", { className: "badge mono", text: bk.id }),
        ]),
        el("div", {
          className: "item-meta",
          text:
            "Safe-Zone: " +
            (bk.safe_zone_profile || "universal") +
            " • زبان: " +
            (bk.default_lang || "fa"),
        }),
      ]),
      el("button", {
        type: "button",
        className: "btn-sm " + (isSel ? "btn-ok" : "btn-primary"),
        text: isSel ? "اعمال‌شده" : "اعمال به استودیو",
        onClick: () => applyBrandKitToStudio(bk),
      }),
    ]);
  });
  setChildren(host, rows);
}

function openStudioBrandDrawer() {
  state.studio.drawerOpen = true;
  const drawer = document.getElementById("studio-brand-drawer");
  const backdrop = document.getElementById("studio-brand-drawer-backdrop");
  const trigger = document.getElementById("btn-open-brand-drawer");
  if (backdrop) {
    backdrop.hidden = false;
  }
  if (drawer) {
    drawer.classList.add("open");
    drawer.setAttribute("aria-hidden", "false");
  }
  if (trigger) {
    trigger.setAttribute("aria-expanded", "true");
  }
  renderStudioBrandDrawerList();
  updateStudioBrandPackCmd();
  const closeBtn = document.getElementById("btn-close-brand-drawer");
  if (closeBtn) {
    closeBtn.focus();
  }
}

function closeStudioBrandDrawer() {
  state.studio.drawerOpen = false;
  const drawer = document.getElementById("studio-brand-drawer");
  const backdrop = document.getElementById("studio-brand-drawer-backdrop");
  const trigger = document.getElementById("btn-open-brand-drawer");
  if (drawer) {
    drawer.classList.remove("open");
    drawer.setAttribute("aria-hidden", "true");
  }
  if (backdrop) {
    backdrop.hidden = true;
  }
  if (trigger) {
    trigger.setAttribute("aria-expanded", "false");
  }
}

function initStudioV2Defaults() {
  const editor = document.getElementById("studio-videomd-editor");
  if (editor && !editor.value.trim()) {
    editor.value = STUDIO_DEFAULT_VIDEOMD;
  }
  renderStudioThemeGrid();
  renderStudioCaptionPresets();
  renderStudioCapsuleSelectors();
  renderStudioAspectAndSafeZone();
  syncStudioFromVideoMd();
  updateStudioBrandPackCmd();
}

async function loadStudioV2() {
  try {
    const [catalog, bkRes] = await Promise.all([
      apiFetch("/api/v1/plugins/catalog"),
      apiFetch("/api/v1/brand-kits").catch(() => ({ brand_kits: state.brandKits })),
    ]);
    state.studio.catalogLoaded = true;
    state.studio.themes = Array.isArray(catalog.themes) ? catalog.themes : [];
    state.studio.capsules = Array.isArray(catalog.capsules) ? catalog.capsules : [];
    state.studio.scenes = Array.isArray(catalog.scenes) ? catalog.scenes : [];
    state.studio.tones = Array.isArray(catalog.tones) ? catalog.tones : [];
    state.studio.safeZones =
      catalog.safe_zones && typeof catalog.safe_zones === "object" ? catalog.safe_zones : {};
    state.studio.aspectRatios = Array.isArray(catalog.aspect_ratios) ? catalog.aspect_ratios : [];
    if (bkRes && Array.isArray(bkRes.brand_kits)) {
      state.brandKits = bkRes.brand_kits;
    }

    renderStudioCapsuleSelectors();
    applyStudioTheme(state.studio.selectedThemeId);
    renderStudioAspectAndSafeZone();
    renderStudioCaptionPresets();
    syncStudioFromVideoMd();
    renderStudioBrandDrawerList();
    updateStudioBrandPackCmd();
  } catch (err) {
    if (err.status !== 401) {
      showToast("خطا در بارگذاری کاتالوگ استودیو: " + err.message, "err");
    }
  }
}

function bindStudioV2Events() {
  const reloadBtn = document.getElementById("btn-studio-reload");
  if (reloadBtn) {
    reloadBtn.addEventListener("click", loadStudioV2);
  }

  const szSelect = document.getElementById("studio-safezone-select");
  if (szSelect) {
    szSelect.addEventListener("change", (e) => setStudioSafeZone(e.target.value));
  }

  const capSelect = document.getElementById("studio-capsule-select");
  if (capSelect) {
    capSelect.addEventListener("change", (e) => {
      state.studio.selectedCapsuleId = e.target.value;
      updateStudioBrandPackCmd();
    });
  }

  const toneSelect = document.getElementById("studio-tone-select");
  if (toneSelect) {
    toneSelect.addEventListener("change", (e) => {
      state.studio.selectedToneId = e.target.value;
    });
  }

  const applyCapBtn = document.getElementById("btn-studio-apply-capsule");
  if (applyCapBtn) {
    applyCapBtn.addEventListener("click", applySelectedCapsuleTemplate);
  }

  const editor = document.getElementById("studio-videomd-editor");
  if (editor) {
    editor.addEventListener("input", syncStudioFromVideoMd);
  }

  const scrubber = document.getElementById("studio-frame-scrubber");
  if (scrubber) {
    scrubber.addEventListener("input", (e) => {
      stopStudioPlayback();
      renderStudioStageAtTime(parseFiniteInt(e.target.value, 0));
    });
  }

  const playBtn = document.getElementById("btn-studio-play-toggle");
  if (playBtn) {
    playBtn.addEventListener("click", toggleStudioPlayback);
  }

  const openDrawerBtn = document.getElementById("btn-open-brand-drawer");
  if (openDrawerBtn) {
    openDrawerBtn.addEventListener("click", openStudioBrandDrawer);
  }

  const closeDrawerBtn = document.getElementById("btn-close-brand-drawer");
  if (closeDrawerBtn) {
    closeDrawerBtn.addEventListener("click", closeStudioBrandDrawer);
  }

  const backdrop = document.getElementById("studio-brand-drawer-backdrop");
  if (backdrop) {
    backdrop.addEventListener("click", closeStudioBrandDrawer);
  }

  const copyBtn = document.getElementById("btn-copy-brandpack-cmd");
  if (copyBtn) {
    copyBtn.addEventListener("click", async () => {
      const pre = document.getElementById("studio-brandpack-cmd");
      const text = pre ? pre.textContent || "" : "";
      if (!text) {
        return;
      }
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
          showToast("دستور خروجی پک .zip کپی شد.", "ok");
        } else {
          showToast("کپی خودکار در این مرورگر در دسترس نیست؛ متن را دستی انتخاب کنید.", "info");
        }
      } catch {
        showToast("کپی خودکار انجام نشد؛ متن را دستی انتخاب کنید.", "info");
      }
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && state.studio.drawerOpen) {
      closeStudioBrandDrawer();
    }
  });
}

// -------------------------------------------------------------------------
// Tab Switching, Auth & Form Bindings
// -------------------------------------------------------------------------
function switchTab(tabName) {
  state.activeTab = tabName;
  if (tabName !== "studio-v2") {
    stopStudioPlayback();
  }
  for (const btn of document.querySelectorAll(".tab-btn")) {
    const active = btn.dataset.tab === tabName;
    btn.setAttribute("aria-selected", active ? "true" : "false");
  }
  for (const panel of document.querySelectorAll(".panel")) {
    panel.classList.toggle("active", panel.id === "panel-" + tabName);
  }

  if (tabName === "dashboard") {
    loadDashboard();
  }
  if (tabName === "plugins") {
    loadPlugins(false);
  }
  if (tabName === "brand") {
    loadBrandAndAds();
  }
  if (tabName === "projects") {
    loadProjects();
  }
  if (tabName === "persian") {
    loadPronDict();
  }
  if (tabName === "studio-v2") {
    loadStudioV2();
  }
}

function bindEvents() {
  for (const btn of document.querySelectorAll(".tab-btn")) {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  }

  document.getElementById("btn-theme").addEventListener("click", () => {
    const root = document.documentElement;
    const next = root.dataset.theme === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    document.getElementById("btn-theme").textContent = next === "dark" ? "تم روشن" : "تم تاریک";
  });

  document.getElementById("btn-refresh-all").addEventListener("click", () => {
    switchTab(state.activeTab);
  });

  document.getElementById("btn-dashboard-refresh").addEventListener("click", loadDashboard);
  document.getElementById("btn-kill-toggle").addEventListener("click", toggleKillSwitch);
  document.getElementById("btn-backup-now").addEventListener("click", triggerBackup);
  document.getElementById("btn-plugins-health").addEventListener("click", () => loadPlugins(true));
  document.getElementById("btn-load-presets").addEventListener("click", loadBrandAndAds);

  document.getElementById("bk-wm-opacity").addEventListener("input", (e) => {
    document.getElementById("bk-wm-opacity-val").textContent = e.target.value;
  });

  document.getElementById("form-brand-kit").addEventListener("submit", async (e) => {
    e.preventDefault();
    const id = document.getElementById("bk-id").value.trim();
    const existing = state.brandKits.find((item) => item.id === id) || {};
    const existingWm =
      existing.watermark_layer && typeof existing.watermark_layer === "object"
        ? existing.watermark_layer
        : {};

    const payload = Object.assign({}, existing, {
      id: id,
      name: document.getElementById("bk-name").value.trim(),
      default_lang: document.getElementById("bk-lang").value,
      safe_zone_profile: document.getElementById("bk-safe-zone").value,
      watermark_layer: Object.assign({}, existingWm, {
        id: existingWm.id || id + "_wm",
        layer_type: "watermark",
        anchor: document.getElementById("bk-wm-anchor").value,
        margin_x: parseFiniteInt(document.getElementById("bk-wm-mx").value, 64),
        margin_y: parseFiniteInt(document.getElementById("bk-wm-my").value, 260),
        opacity: parseFiniteNumber(document.getElementById("bk-wm-opacity").value, 0.75),
        safe_zone_policy: existingWm.safe_zone_policy || "strict",
        asset_ref: document.getElementById("bk-wm-asset").value.trim() || null,
      }),
    });

    try {
      await apiFetch("/api/v1/brand-kits/" + encodeURIComponent(id), {
        method: "PUT",
        body: payload,
      });
      showToast("BrandKit «" + id + "» ذخیره شد.", "ok");
      loadBrandAndAds();
    } catch (err) {
      showToast("خطا در ذخیره BrandKit: " + err.message, "err");
    }
  });

  document.getElementById("form-ad-campaign").addEventListener("submit", async (e) => {
    e.preventDefault();
    const id = document.getElementById("ad-id").value.trim();
    const existing = state.adCampaigns.find((item) => item.id === id) || {};

    const payload = Object.assign({}, existing, {
      id: id,
      name: document.getElementById("ad-name").value.trim(),
      sponsor_name: document.getElementById("ad-sponsor").value.trim(),
      enabled: document.getElementById("ad-enabled").checked,
      placement: document.getElementById("ad-placement").value,
      cta_text: document.getElementById("ad-cta").value.trim(),
      promo_code: document.getElementById("ad-promo").value.trim() || null,
      qr_target_url: document.getElementById("ad-qr").value.trim() || null,
      audio_duck_db: parseFiniteNumber(document.getElementById("ad-duck").value, -6),
      sets_paid_product_placement: document.getElementById("ad-paid").checked,
    });

    try {
      await apiFetch("/api/v1/ad-campaigns/" + encodeURIComponent(id), {
        method: "PUT",
        body: payload,
      });
      showToast("کمپین «" + id + "» ذخیره شد.", "ok");
      loadBrandAndAds();
    } catch (err) {
      showToast("خطا در ذخیره کمپین: " + err.message, "err");
    }
  });

  document.getElementById("btn-create-sample-proj").addEventListener("click", createSampleProject);
  document.getElementById("btn-proj-compose").addEventListener("click", runProjectCompose);
  document.getElementById("btn-proj-lint").addEventListener("click", runProjectLint);
  document.getElementById("btn-proj-preflight").addEventListener("click", runProjectPreflight);
  document.getElementById("btn-proj-export").addEventListener("click", runProjectExportPlan);

  document.getElementById("form-persian-preview").addEventListener("submit", runPersianPreview);

  document.getElementById("form-pron-dict").addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      term: document.getElementById("pron-term").value.trim(),
      replacement: document.getElementById("pron-replacement").value.trim(),
      rule_type: document.getElementById("pron-type").value,
      alphabet: document.getElementById("pron-alphabet").value || null,
      lang: document.getElementById("pron-lang").value,
      notes: document.getElementById("pron-notes").value.trim() || null,
    };
    try {
      await apiFetch("/api/v1/pronunciation-dict", {
        method: "POST",
        body: payload,
      });
      showToast("مدخل «" + payload.term + "» ثبت شد.", "ok");
      document.getElementById("pron-term").value = "";
      document.getElementById("pron-replacement").value = "";
      document.getElementById("pron-notes").value = "";
      loadPronDict();
    } catch (err) {
      showToast("خطا در ثبت دیکشنری: " + err.message, "err");
    }
  });

  // Auth modal controls
  document.getElementById("btn-login-open").addEventListener("click", openLoginModal);
  document.getElementById("btn-login-cancel").addEventListener("click", closeLoginModal);
  document.getElementById("form-login").addEventListener("submit", async (e) => {
    e.preventDefault();
    const username = document.getElementById("login-user").value.trim();
    const pwdInput = document.getElementById("login-pass");
    const secretVal = pwdInput.value;
    try {
      const res = await apiFetch("/api/v1/auth/login", {
        method: "POST",
        body: { username: username, password: secretVal },
      });
      state.csrf = res.csrf_token || null;
      state.username = res.username || username;
      pwdInput.value = "";
      setAuthStatus(true, "اپراتور: " + state.username);
      closeLoginModal();
      showToast("ورود با موفقیت انجام شد.", "ok");
      switchTab(state.activeTab);
    } catch (err) {
      showToast("ورود ناموفق: " + err.message, "err");
    }
  });

  document.getElementById("btn-logout").addEventListener("click", async () => {
    try {
      await apiFetch("/api/v1/auth/logout", { method: "POST" });
    } finally {
      state.csrf = null;
      state.username = "";
      setAuthStatus(false, "خارج شدید");
      showToast("از نشست خارج شدید.", "info");
    }
  });

  bindStudioV2Events();
}

// Boot
async function bootApp() {
  renderPluginChips();
  initStudioV2Defaults();
  bindEvents();
  await restoreSession();
  await loadDashboard();
}

bootApp();
