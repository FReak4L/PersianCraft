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
// Tab Switching, Auth & Form Bindings
// -------------------------------------------------------------------------
function switchTab(tabName) {
  state.activeTab = tabName;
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
}

// Boot
async function bootApp() {
  renderPluginChips();
  bindEvents();
  await restoreSession();
  await loadDashboard();
}

bootApp();
