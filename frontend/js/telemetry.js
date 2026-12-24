/**
 * R-MAP Telemetry & Console Controller
 * Manages Mode A (Offline Video Upload & Pipeline) and Mode B (Live Robot Sensor Stream).
 *
 * STATE RULES:
 *   - this.activeSceneId is the SINGLE SOURCE OF TRUTH for the loaded scene.
 *   - Every UI element (dropdown, metrics panel, viewer) is derived from activeSceneId.
 *   - loadScene() is atomic: uses a request-token to discard stale responses.
 *   - All scene fetches include a cache-busting ?t= timestamp.
 */

class RMapConsoleController {
  constructor() {
    this.currentMode        = "offline";
    this.eventSource        = null;
    this.lastAlertMsg       = "";

    // ─── Single source of truth ───────────────────────────────────
    this.activeSceneId      = null;   // The scene currently displayed
    this.sceneLoadRequestId = 0;      // Monotonic token to abort stale loads
    // ──────────────────────────────────────────────────────────────

    this.initElements();
    this.initThermalGrid();
    this.bindEvents();
    this.populateSceneSelector();  // Fills dropdown, does NOT auto-load
  }

  initElements() {
    this.btnOffline     = document.getElementById("btn-mode-offline");
    this.btnLive        = document.getElementById("btn-mode-live");
    this.btnDemo        = document.getElementById("btn-run-demo");
    this.videoInput     = document.getElementById("video-upload-input");
    this.sceneSelector  = document.getElementById("scene-selector");

    this.modal          = document.getElementById("processing-modal");
    this.procStageTitle = document.getElementById("proc-stage-title");
    this.procStageDesc  = document.getElementById("proc-stage-desc");
    this.procFill       = document.getElementById("proc-progress-fill");
    this.procPct        = document.getElementById("proc-progress-pct");

    this.telemetryBadge = document.getElementById("telemetry-status-badge");
    this.rosNodeVal     = document.getElementById("ros-node-val");
    this.headingVal     = document.getElementById("heading-val");
    this.batteryVal     = document.getElementById("battery-val");

    this.gasBadge       = document.getElementById("gas-status-badge");
    this.gasPpmVal      = document.getElementById("gas-ppm-val");
    this.gasBar         = document.getElementById("gas-hazard-bar");

    this.thermalBadge   = document.getElementById("thermal-status-badge");
    this.thermalMaxVal  = document.getElementById("thermal-max-val");
    this.thermalAvgVal  = document.getElementById("thermal-avg-val");
    this.thermalGrid    = document.getElementById("thermal-grid");

    this.alertsList     = document.getElementById("alerts-list");

    // Metric label elements for dynamic labelling
    this.labelPoints    = document.getElementById("label-points");
    this.labelFaces     = document.getElementById("label-faces");
    this.metricRepr     = document.getElementById("metric-representation");
  }

  initThermalGrid() {
    this.thermalGrid.innerHTML = "";
    this.thermalCells = [];
    for (let i = 0; i < 64; i++) {
      const cell = document.createElement("div");
      cell.className = "thermal-pixel";
      cell.style.backgroundColor = "#001f3f";
      this.thermalGrid.appendChild(cell);
      this.thermalCells.push(cell);
    }
  }

  bindEvents() {
    this.btnOffline.addEventListener("click", () => this.setMode("offline"));
    this.btnLive.addEventListener("click",    () => this.setMode("live"));
    this.btnDemo.addEventListener("click",    () => this.triggerDemo());

    this.videoInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        this.handleVideoUpload(e.target.files[0]);
      }
    });

    if (this.sceneSelector) {
      this.sceneSelector.addEventListener("change", async (e) => {
        const sid = e.target.value;
        if (sid) await this.loadScene(sid);
      });
    }
  }

  setMode(mode) {
    this.currentMode = mode;
    if (mode === "offline") {
      this.btnOffline.classList.add("active");
      this.btnLive.classList.remove("active");
      this.telemetryBadge.className   = "badge";
      this.telemetryBadge.innerText   = "OFFLINE MODE";
      this.rosNodeVal.innerText       = "STANDBY";
      this.disconnectLiveStream();
      this.addAlert("SYSTEM", "Switched to Mode A: Offline Video Reconstruction.");
    } else {
      this.btnLive.classList.add("active");
      this.btnOffline.classList.remove("active");
      this.telemetryBadge.className   = "badge badge-success";
      this.telemetryBadge.innerText   = "STREAMING";
      this.rosNodeVal.innerText       = "ONLINE (ROS 2)";
      this.connectLiveStream();
      this.addAlert("SYSTEM", "Switched to Mode B: Live Robot Telemetry Stream.");
    }
  }

  connectLiveStream() {
    if (this.eventSource) return;
    this.eventSource = new EventSource("/api/telemetry/stream");
    this.eventSource.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        this.updateTelemetryHUD(data);
        if (window.rmapViewer) window.rmapViewer.updateLiveRobot(data);
      } catch (err) { console.error("Telemetry parse error:", err); }
    };
    this.eventSource.onerror = () => {
      this.telemetryBadge.className = "badge badge-warn";
      this.telemetryBadge.innerText = "RECONNECTING";
    };
  }

  disconnectLiveStream() {
    if (this.eventSource) { this.eventSource.close(); this.eventSource = null; }
  }

  updateTelemetryHUD(data) {
    this.headingVal.innerText = `${data.robot_pose.yaw_deg}°`;
    this.batteryVal.innerText = `${data.status.battery_pct}%`;

    const ppm = data.gas.ppm;
    this.gasPpmVal.innerText = ppm.toFixed(1);
    const pct = Math.min(100, Math.max(0, (ppm / 800) * 100));
    this.gasBar.style.width = `${pct}%`;
    if (data.gas.status === "DANGER") {
      this.gasBadge.className = "badge badge-danger"; this.gasBadge.innerText = "LETHAL HAZARD";
    } else if (ppm > 350) {
      this.gasBadge.className = "badge badge-warn"; this.gasBadge.innerText = "WARNING";
    } else {
      this.gasBadge.className = "badge badge-safe"; this.gasBadge.innerText = "SAFE";
    }

    this.thermalMaxVal.innerText = `${data.thermal.max_celsius.toFixed(1)} °C`;
    this.thermalAvgVal.innerText = `${data.thermal.avg_celsius.toFixed(1)} °C`;
    if (data.thermal.status === "HOTSPOT") {
      this.thermalBadge.className = "badge badge-danger"; this.thermalBadge.innerText = "HOTSPOT ALERT";
    } else {
      this.thermalBadge.className = "badge badge-safe"; this.thermalBadge.innerText = `${data.thermal.max_celsius.toFixed(1)}°C`;
    }

    if (data.thermal.matrix_8x8) {
      let idx = 0;
      for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
        this.thermalCells[idx].style.backgroundColor = this.tempToColor(data.thermal.matrix_8x8[r][c]);
        idx++;
      }
    }

    if (data.alerts && data.alerts.length > 0) {
      data.alerts.forEach((alert) => {
        if (this.lastAlertMsg !== alert.message) {
          this.lastAlertMsg = alert.message;
          this.addAlert(alert.severity, alert.message);
        }
      });
    }
  }

  tempToColor(temp) {
    const norm = Math.min(1.0, Math.max(0.0, (temp - 22.0) / 40.0));
    if (norm < 0.2) return `rgb(0, ${Math.round(norm*5*180)}, 255)`;
    if (norm < 0.5) return `rgb(0, 255, ${Math.round((1-(norm-0.2)/0.3)*200)})`;
    if (norm < 0.8) return `rgb(255, ${Math.round((1-(norm-0.5)/0.3)*255)}, 0)`;
    return `rgb(255, ${Math.round((norm-0.8)/0.2*255)}, ${Math.round((norm-0.8)/0.2*255)})`;
  }

  addAlert(severity, msg) {
    const li = document.createElement("li");
    let cls = "alert-info";
    if (severity === "WARNING") cls = "alert-warning";
    if (severity === "CRITICAL" || severity === "DANGER") cls = "alert-critical";
    const timeStr = new Date().toLocaleTimeString().split(" ")[0];
    li.className = `alert-item ${cls}`;
    li.innerHTML = `<span class="alert-time">[${timeStr}]</span> ${msg}`;
    this.alertsList.prepend(li);
    if (this.alertsList.children.length > 30)
      this.alertsList.removeChild(this.alertsList.lastChild);
  }

  async handleVideoUpload(file) {
    this.showModal("UPLOADING RECONNAISSANCE VIDEO", "Transferring video to backend pipeline...", 5);
    const formData = new FormData();
    formData.append("file", file);
    try {
      const uploadRes  = await fetch("/api/upload", { method: "POST", body: formData });
      const uploadData = await uploadRes.json();
      this.updateModalProgress(15, "Video uploaded. Triggering AI pipeline...");
      await fetch(`/api/process/${uploadData.video_id}`, { method: "POST" });
      this.pollJobStatus(uploadData.video_id);
    } catch (err) {
      alert("Upload failed: " + err);
      this.hideModal();
    }
  }

  async pollJobStatus(videoId) {
    const interval = setInterval(async () => {
      try {
        const res  = await fetch(`/api/status/${videoId}`);
        const data = await res.json();
        if (data.status === "processing") {
          this.updateModalProgress(data.progress, data.message);
        } else if (data.status === "completed") {
          clearInterval(interval);
          this.updateModalProgress(100, "Reconstruction finalised! Loading 3D scene...");
          // Refresh dropdown then auto-select and load the NEW scene
          await this.populateSceneSelector();
          // Immediately select and load the new scene — no setTimeout delay
          await this.loadScene(data.scene_id);
          this.hideModal();
        } else if (data.status === "failed") {
          clearInterval(interval);
          alert("Pipeline failed: " + (data.error || "Unknown error"));
          this.hideModal();
        }
      } catch (err) {
        clearInterval(interval);
        this.hideModal();
      }
    }, 600);
  }

  async triggerDemo() {
    this.showModal("INITIALISING SYNTHETIC TEST ROOM", "Synthesising walkthrough video & running pipeline...", 15);
    try {
      const res  = await fetch("/api/demo/run");
      const data = await res.json();
      this.updateModalProgress(85, "Rendering point cloud and grounding 3D objects...");
      await this.populateSceneSelector();
      if (window.rmapViewer && data.scene) {
        // Treat demo scene as an atomic scene load
        this.activeSceneId = data.scene_id;
        if (this.sceneSelector) this.sceneSelector.value = data.scene_id;
        window.rmapViewer.loadSceneData(data.scene);
        this._updateMetricsFromScene(data.scene);
      }
      this.updateModalProgress(100, "Demo room loaded!");
      setTimeout(() => this.hideModal(), 500);
      this.addAlert("DEMO", "Sample room loaded: 3D Point Cloud active.");
    } catch (err) {
      alert("Demo failed: " + err);
      this.hideModal();
    }
  }

  /**
   * Atomically loads a scene by ID.
   *  1. Set activeSceneId immediately.
   *  2. Increment request token — stale responses are discarded.
   *  3. Cache-bust the fetch URL.
   *  4. Validate returned scene_id matches requested.
   *  5. Clear + load viewer geometry.
   *  6. Sync all UI from the same scene object.
   */
  async loadScene(sceneId) {
    // ── 1. Set single source of truth immediately ──
    this.activeSceneId = sceneId;

    // ── 2. Sync dropdown ──
    if (this.sceneSelector) this.sceneSelector.value = sceneId;

    // ── 3. Monotonic request token ──
    const requestId = ++this.sceneLoadRequestId;

    console.log(`[RMAP] SCENE LOAD requested: ${sceneId} (token ${requestId})`);

    try {
      // ── 4. Cache-busting fetch ──
      const res = await fetch(`/api/scene/${sceneId}?t=${Date.now()}`);
      if (!res.ok) {
        console.error(`[RMAP] Scene fetch failed: HTTP ${res.status}`);
        return;
      }
      const sceneData = await res.json();

      // ── 5. Discard stale responses ──
      if (requestId !== this.sceneLoadRequestId) {
        console.warn(`[RMAP] Discarding stale response for token ${requestId} (current: ${this.sceneLoadRequestId})`);
        return;
      }

      // ── 6. Validate scene_id ──
      if (sceneData.scene_id && sceneData.scene_id !== sceneId) {
        console.error(`[RMAP] Scene ID mismatch! requested=${sceneId} returned=${sceneData.scene_id}`);
        // Still display it but alert the user
        this.addAlert("WARNING", `Scene ID mismatch: requested ${sceneId}, got ${sceneData.scene_id}`);
      }

      // ── 7. Debug log ──
      const hasMesh  = !!(sceneData.has_mesh && sceneData.indices && sceneData.indices.length > 0);
      const reprStr  = hasMesh ? "mesh" : "point_cloud";
      console.log(
        `[RMAP] SCENE LOAD ` +
        `requested:${sceneId} ` +
        `returned:${sceneData.scene_id} ` +
        `points:${sceneData.total_points} ` +
        `faces:${sceneData.total_faces} ` +
        `has_mesh:${hasMesh} ` +
        `representation:${reprStr}`
      );

      // ── 8. Load into viewer (clears previous geometry) ──
      if (window.rmapViewer) window.rmapViewer.loadSceneData(sceneData);

      // ── 9. Update metrics panel from same scene object ──
      this._updateMetricsFromScene(sceneData);

      // ── 10. Keep dropdown in sync (may have been changed by user mid-load) ──
      if (this.sceneSelector) this.sceneSelector.value = sceneId;

      const method = sceneData.reconstruction_method || "";
      this.addAlert("RECON", `Scene [${sceneId}] loaded — ${sceneData.total_points} pts${method ? " (" + method + ")" : ""} [${reprStr.toUpperCase()}].`);

    } catch (err) {
      console.error("[RMAP] Failed to load scene:", err);
      this.addAlert("WARNING", `Failed to load scene: ${sceneId}`);
    }
  }

  /**
   * Updates the left-panel SPATIAL RECON METRICS from a scene data object.
   * Also updates the render-style button label to match actual representation.
   */
  _updateMetricsFromScene(sceneData) {
    const hasMesh = !!(sceneData.has_mesh && sceneData.indices && sceneData.indices.length > 0);

    // Scene ID
    const el = document.getElementById("metric-scene-id");
    if (el) el.innerText = sceneData.scene_id || "ACTIVE";

    // Points / Vertices — label adapts to representation
    const pointsEl = document.getElementById("metric-points");
    if (pointsEl) pointsEl.innerText = (sceneData.total_points || 0).toLocaleString();

    // Update dynamic label for points row
    if (this.labelPoints) {
      this.labelPoints.innerText = hasMesh ? "MESH VERTICES:" : "POINTS:";
    }

    // Faces
    const facesEl = document.getElementById("metric-faces");
    if (facesEl) facesEl.innerText = (sceneData.total_faces || 0).toLocaleString();

    // Update dynamic label for faces row
    if (this.labelFaces) {
      this.labelFaces.innerText = hasMesh ? "SURFACE FACES:" : "SURFACE FACES:";
    }

    // Representation
    if (this.metricRepr) {
      this.metricRepr.innerText = hasMesh ? "SOLID MESH" : "POINT CLOUD";
    }

    // Voxel
    const voxelEl = document.getElementById("metric-voxel");
    if (voxelEl) voxelEl.innerText = `${((sceneData.voxel_size || 0.05) * 100).toFixed(1)} cm`;

    // Bounds
    if (sceneData.bounds) {
      const min = sceneData.bounds.min;
      const max = sceneData.bounds.max;
      const dx = (max[0] - min[0]).toFixed(1);
      const dy = (max[1] - min[1]).toFixed(1);
      const dz = (max[2] - min[2]).toFixed(1);
      const boundsEl = document.getElementById("metric-bounds");
      if (boundsEl) boundsEl.innerText = `${dx} x ${dy} x ${dz} m`;
    }

    // Render-style button — update label to match actual representation
    const renderBtn = document.getElementById("btn-toggle-render-style");
    if (renderBtn) {
      if (hasMesh) {
        renderBtn.innerText = "🏛️ RENDER: SOLID MESH";
        renderBtn.disabled  = false;
      } else {
        renderBtn.innerText = "🌐 RENDER: POINT CLOUD";
        renderBtn.disabled  = false;
      }
    }
  }

  async populateSceneSelector() {
    if (!this.sceneSelector) return;
    try {
      const res    = await fetch("/api/scenes");
      const scenes = await res.json();  // sorted newest-first by backend
      // Preserve current selection
      const prev = this.sceneSelector.value;
      this.sceneSelector.innerHTML = '<option value="">-- Select Scene --</option>';
      scenes.forEach((s) => {
        const opt    = document.createElement("option");
        opt.value    = s.scene_id;
        const pts    = (s.total_points || 0).toLocaleString();
        const method = s.reconstruction_method ? ` [${s.reconstruction_method}]` : "";
        opt.textContent = `${s.scene_id}  (${pts} pts${method})`;
        this.sceneSelector.appendChild(opt);
      });
      // Restore selection to active scene if possible, not just previous DOM value
      if (this.activeSceneId) {
        this.sceneSelector.value = this.activeSceneId;
      } else if (prev) {
        this.sceneSelector.value = prev;
      }
    } catch (e) {
      // Backend starting up — silently skip
    }
  }

  showModal(title, desc, pct) {
    this.modal.style.display = "flex";
    this.procStageTitle.innerText = title;
    this.procStageDesc.innerText  = desc;
    this.updateModalProgress(pct, desc);
  }

  updateModalProgress(pct, desc) {
    this.procFill.style.width = `${pct}%`;
    this.procPct.innerText    = `${pct}%`;
    if (desc) this.procStageDesc.innerText = desc;
  }

  hideModal() {
    this.modal.style.display = "none";
  }
}

window.rmapConsole = new RMapConsoleController();
