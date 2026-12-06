/*
 * HiveServingPanel — residency pins/eviction and alias editing (v0.3 slice 1).
 *
 * APIs (proxied by dev_server to live Hive /v1):
 *   GET    /api/v1/residency
 *   POST   /api/v1/models/{key}/pin
 *   POST   /api/v1/models/{key}/unpin
 *   POST   /api/v1/residency/evict        {target_gb, exclude, dry_run}
 *   POST   /api/v1/aliases                {name, targets, strategy, pin}
 *   DELETE /api/v1/aliases/{name}
 */
(function (global) {
  "use strict";
  var BASE = "/api/v1";

  function esc(value) {
    return String(value == null ? "" : value)
      .replaceAll("&", "&amp;").replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;").replaceAll('"', "&quot;");
  }
  function errText(err) { return String(err && err.message ? err.message : err); }
  function num(value) { var n = Number(value); return isFinite(n) ? n : 0; }

  function createPanel(root, opts) {
    opts = opts || {};
    var base = String(opts.base || BASE).replace(/\/+$/, "");
    var fetchImpl = opts.fetch || (typeof global.fetch === "function" ? global.fetch.bind(global) : null);
    var confirmFn = opts.confirm || (typeof global.confirm === "function" ? global.confirm.bind(global) : function () { return false; });
    var state = { instances: [], aliases: [], audit: [], message: null, busy: "" };
    var el = {};

    function h(tag, cls, text) {
      var node = document.createElement(tag);
      if (cls) node.className = cls;
      if (text != null) node.textContent = String(text);
      return node;
    }
    function api(path, init) {
      if (!fetchImpl) return Promise.reject(new Error("fetch unavailable"));
      return fetchImpl(base + path, init || {}).then(function (res) {
        return res.json().catch(function () { return {}; }).then(function (data) {
          if (!res.ok) throw new Error(data.detail || data.error || (res.status + " " + path));
          return data;
        });
      });
    }
    function setMessage(text, bad) {
      state.message = text ? { text: text, bad: !!bad } : null;
      renderMessage();
    }
    function build() {
      root.innerHTML = "";
      var wrap = h("div", "hive-serving");
      wrap.innerHTML = [
        '<div class="hs-head"><div><h2 class="hs-title">Serving residency</h2>',
        '<p class="hs-sub">Loaded models, pins, idle state and application aliases. ',
        'Pinned, active and stack-owned models are never evicted.</p></div>',
        '<button class="hs-btn" type="button" data-hs="refresh">Refresh</button></div>',
        '<div class="hs-message" hidden></div>',
        '<div class="hs-panel"><div class="hs-panel-head"><h3>Loaded models</h3>',
        '<span class="hs-count"></span></div>',
        '<div class="hs-table-wrap"><table class="hs-table"><thead><tr>',
        '<th>model</th><th>health</th><th>pin</th><th>owner</th>',
        '<th>idle</th><th>size</th><th>active</th><th></th>',
        '</tr></thead><tbody class="hs-instances"></tbody></table></div></div>',
        '<div class="hs-panel"><div class="hs-panel-head"><h3>Aliases</h3>',
        '<span class="hs-note">stable names over concrete model keys</span></div>',
        '<div class="hs-alias-form">',
        '<input class="hs-input hs-alias-name" placeholder="alias name" spellcheck="false">',
        '<input class="hs-input hs-alias-targets" placeholder="targets, first wins (comma-separated)" spellcheck="false">',
        '<select class="hs-input hs-alias-strategy"><option value="failover">failover</option>',
        '<option value="single">single</option></select>',
        '<label class="hs-check"><input type="checkbox" class="hs-alias-pin"> pin</label>',
        '<button class="hs-btn hs-primary" type="button" data-hs="save-alias">Save alias</button>',
        '<button class="hs-btn" type="button" data-hs="clear-alias">Clear</button>',
        '</div><div class="hs-alias-list"></div></div>',
        '<div class="hs-panel"><div class="hs-panel-head"><h3>Audit trail</h3>',
        '<span class="hs-note">recent pins, evictions, alias edits and failover</span></div>',
        '<div class="hs-table-wrap"><table class="hs-table"><thead><tr>',
        '<th>time</th><th>event</th><th>detail</th></tr></thead>',
        '<tbody class="hs-audit"></tbody></table></div></div>',
      ].join("");
      root.appendChild(wrap);
      el = {
        message: wrap.querySelector(".hs-message"),
        count: wrap.querySelector(".hs-count"),
        instances: wrap.querySelector(".hs-instances"),
        aliases: wrap.querySelector(".hs-alias-list"),
        audit: wrap.querySelector(".hs-audit"),
        aliasName: wrap.querySelector(".hs-alias-name"),
        aliasTargets: wrap.querySelector(".hs-alias-targets"),
        aliasStrategy: wrap.querySelector(".hs-alias-strategy"),
        aliasPin: wrap.querySelector(".hs-alias-pin"),
      };
      wrap.addEventListener("click", onClick);
      renderAll();
    }
    function renderMessage() {
      if (!el.message) return;
      el.message.hidden = !state.message;
      el.message.className = "hs-message" + (state.message && state.message.bad ? " bad" : "");
      el.message.textContent = state.message ? state.message.text : "";
    }
    function renderInstances() {
      el.count.textContent = state.instances.length + " loaded";
      el.instances.innerHTML = state.instances.map(function (row) {
        var key = String(row.key || "");
        var pinned = !!row.pinned;
        var owner = row.owner || "manual";
        var active = num(row.active_requests);
        var healthy = row.healthy !== false;
        var blocked = pinned ? "pinned" : active ? "active request" : owner === "stack" ? "stack-owned" : "";
        var canEvict = !blocked;
        var health = healthy
          ? '<span class="hs-tag ok">healthy</span>'
          : '<span class="hs-tag bad">failed</span>';
        var error = row.last_error
          ? '<div class="hs-err">' + esc(row.last_error) + '</div>' : "";
        return '<tr><td class="hs-strong">' + esc(row.model || key) +
          '<div class="hs-mono">' + esc(key) + '</div></td>' +
          '<td>' + health + error + '</td>' +
          '<td>' + (pinned ? '<span class="hs-tag">pinned</span>' : '<span class="hs-muted">—</span>') + '</td>' +
          '<td>' + esc(owner) + '</td>' +
          '<td class="hs-mono">' + num(row.idle_s).toFixed(0) + 's</td>' +
          '<td class="hs-mono">' + num(row.size_gb).toFixed(1) + 'G</td>' +
          '<td class="hs-mono">' + active + '</td>' +
          '<td class="hs-actions">' +
          '<button class="hs-btn" type="button" data-hs="pin" data-key="' + esc(key) + '">' +
          (pinned ? "Unpin" : "Pin") + '</button>' +
          '<button class="hs-btn" type="button" data-hs="evict" data-key="' + esc(key) + '"' +
          (canEvict ? "" : ' disabled title="' + esc(blocked) + '"') + '>Evict</button>' +
          '</td></tr>';
      }).join("") || '<tr><td colspan="8" class="hs-empty">No models loaded.</td></tr>';
    }
    function renderAliases() {
      el.aliases.innerHTML = (state.aliases || []).map(function (row) {
        var name = String(row.name || "");
        var targets = (row.targets || []).join(" → ");
        return '<div class="hs-alias"><div class="hs-alias-main"><b>' + esc(name) + '</b>' +
          '<span class="hs-mono">' + esc(targets) + '</span>' +
          '<span class="hs-note">' + esc(row.strategy || "failover") +
          (row.pin ? " · pinned" : "") + '</span></div>' +
          '<div class="hs-actions">' +
          '<button class="hs-btn" type="button" data-hs="edit-alias" data-name="' + esc(name) + '">Edit</button>' +
          '<button class="hs-btn hs-danger" type="button" data-hs="delete-alias" data-name="' + esc(name) + '">Delete</button>' +
          '</div></div>';
      }).join("") || '<p class="hs-empty">No aliases yet.</p>';
    }
    function auditDetail(row) {
      var event = String(row.event || "");
      if (event === "residency.pin") {
        return "pinned " + (row.key || "");
      }
      if (event === "residency.unpin") {
        return "unpinned " + (row.key || "");
      }
      if (event === "residency.evict") {
        var keys = (row.evicted || []).join(", ") || "nothing";
        return (row.dry_run ? "plan: " : "") + keys +
          " · target " + num(row.target_gb).toFixed(1) + "G";
      }
      if (event === "alias.set") {
        return (row.name || "") + " → " + (row.targets || []).join(", ") +
          " [" + (row.strategy || "") + "]";
      }
      if (event === "alias.delete") return String(row.name || "");
      if (event === "alias.failover") {
        return (row.alias || "") + ": " + (row.from_target || "?") +
          " → " + (row.to_target || "?") + " (" + (row.reason || "") + ")";
      }
      return JSON.stringify(row);
    }
    function renderAudit() {
      if (!el.audit) return;
      el.audit.innerHTML = (state.audit || []).map(function (row) {
        var stamp = String(row.ts || "").replace("T", " ").replace("Z", "");
        return '<tr><td class="hs-mono">' + esc(stamp) + '</td>' +
          '<td><span class="hs-tag">' + esc(row.event || "event") + '</span></td>' +
          '<td>' + esc(auditDetail(row)) + '</td></tr>';
      }).join("") || '<tr><td colspan="3" class="hs-empty">No serving decisions recorded yet.</td></tr>';
    }
    function renderAll() {
      renderMessage();
      if (el.count) renderInstances();
      if (el.aliases) renderAliases();
      if (el.audit) renderAudit();
    }
    function refresh() {
      state.busy = "refresh"; renderAll();
      return Promise.all([
        api("/residency"),
        api("/residency/audit?limit=30").catch(function () {
          return { records: [] };
        })
      ]).then(function (res) {
        var data = res[0];
        state.instances = Array.isArray(data.instances) ? data.instances : [];
        state.aliases = Array.isArray(data.aliases) ? data.aliases : [];
        state.audit = Array.isArray(res[1].records) ? res[1].records : [];
        state.busy = ""; renderAll();
      }).catch(function (err) {
        state.busy = "";
        setMessage("Residency unavailable: " + errText(err), true);
        renderAll();
      });
    }
    function togglePin(row) {
      var action = row.pinned ? "unpin" : "pin";
      api("/models/" + encodeURIComponent(row.key) + "/" + action, { method: "POST" })
        .then(function () {
          setMessage((action === "pin" ? "Pinned " : "Unpinned ") + row.key);
          return refresh();
        })
        .catch(function (err) { setMessage("Pin change failed: " + errText(err), true); });
    }
    function evict(row) {
      if (!confirmFn('Evict "' + row.key + '"? The model is unloaded.')) return;
      var exclude = state.instances
        .filter(function (item) { return item.key !== row.key; })
        .map(function (item) { return item.key; });
      api("/residency/evict", {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({
          target_gb: Math.max(num(row.size_gb), 0.01),
          exclude: exclude, dry_run: false
        })
      }).then(function (data) {
        var keys = (data.evicted || []).map(function (item) { return item.key; });
        setMessage(keys.length ? "Evicted " + keys.join(", ")
          : "Nothing evicted (model is pinned, active, or stack-owned).", !keys.length);
        return refresh();
      }).catch(function (err) { setMessage("Evict failed: " + errText(err), true); });
    }
    function saveAlias() {
      var name = (el.aliasName.value || "").trim();
      var targets = (el.aliasTargets.value || "").split(",")
        .map(function (item) { return item.trim(); })
        .filter(function (item) { return !!item; });
      if (!name || !targets.length) {
        setMessage("Alias name and at least one target are required.", true);
        return;
      }
      api("/aliases", {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({
          name: name, targets: targets,
          strategy: el.aliasStrategy.value || "failover",
          pin: !!el.aliasPin.checked
        })
      }).then(function () {
        setMessage("Saved alias " + name);
        clearAlias();
        return refresh();
      }).catch(function (err) { setMessage("Alias save failed: " + errText(err), true); });
    }
    function clearAlias() {
      el.aliasName.value = "";
      el.aliasTargets.value = "";
      el.aliasStrategy.value = "failover";
      el.aliasPin.checked = false;
    }
    function editAlias(name) {
      var row = (state.aliases || []).find(function (item) { return item.name === name; });
      if (!row) return;
      el.aliasName.value = row.name || "";
      el.aliasTargets.value = (row.targets || []).join(", ");
      el.aliasStrategy.value = row.strategy || "failover";
      el.aliasPin.checked = !!row.pin;
      setMessage("Editing alias " + name);
    }
    function deleteAlias(name) {
      if (!confirmFn('Delete alias "' + name + '"?')) return;
      api("/aliases/" + encodeURIComponent(name), { method: "DELETE" })
        .then(function () {
          setMessage("Deleted alias " + name);
          return refresh();
        })
        .catch(function (err) { setMessage("Alias delete failed: " + errText(err), true); });
    }
    function onClick(ev) {
      var target = ev.target;
      if (!target || !target.getAttribute) return;
      var action = target.getAttribute("data-hs");
      if (action === "refresh") { refresh(); return; }
      if (action === "clear-alias") { clearAlias(); return; }
      if (action === "save-alias") { saveAlias(); return; }
      if (action === "pin" || action === "evict") {
        var key = target.getAttribute("data-key");
        var row = state.instances.find(function (item) { return item.key === key; });
        if (!row) return;
        if (action === "pin") togglePin(row);
        else evict(row);
        return;
      }
      if (action === "edit-alias") { editAlias(target.getAttribute("data-name")); return; }
      if (action === "delete-alias") { deleteAlias(target.getAttribute("data-name")); }
    }

    build();
    refresh();
    return { refresh: refresh, state: state };
  }

  global.HiveServingPanel = {
    mount: function (el, opts) {
      if (!el) throw new Error("HiveServingPanel.mount: element required");
      return createPanel(el, opts);
    },
    version: "1.0.0"
  };
})(typeof window !== "undefined" ? window : globalThis);
