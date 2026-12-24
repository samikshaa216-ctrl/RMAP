/**
 * R-MAP Telemetry & Console Controller
 * Manages Mode A (Offline Video Upload & Pipeline) and Mode B (Live Robot Sensor Stream).
 */

// If present, this scene is preferred as the initial/default scene over
// whatever the backend reports as newest. This is a soft, temporary
// preference (per the current COLMAP test scene) - NOT a hardcoded
// requirement. Any other scene remains fully selectable via the scene
// selector, and if this scene doesn't exist the newest scene is used
// automatically instead.
const PREFERRED_DEFAULT_SCENE_ID = "scene_colmap_rmap";

class RMapConsoleController {
  constructor() {
    this.currentMode = "offline"; // "offline" | "live"
    this.eventSource = null;
    this.activeSceneId = null;

    this.initElements();
    this.initThermalGrid();
    this.bindEvents();
    this.refreshSceneList({ selectPreferred: true });
  }

  initElements() {
    this.btnOffline = document.getElementById("btn-mode-offline");
    this.btnLive = document.getElementById("btn-mode-live");
    this.btnDemo = document.getElementById("btn-run-demo");
    this.videoInput = document.getElementById("video-upload-input");
    this.sceneSelector = document.getElementById("scene-selector");

    this.modal = document.getElementById("processing-modal");
    this.procStageTitle = document.getElementById("proc-stage-title");
    this.procStageDesc = document.getElementById("proc-stage-desc");
    this.procFill = document.getElementById("proc-progress-fill");
    this.procPct = document.getElementById("proc-progress-pct");

    // Telemetry fields
    this.telemetryBadge = document.getElementById("telemetry-status-badge");
    this.rosNodeVal = document.getElementById("ros-node-val");
    this.headingVal = document.getElementById("heading-val");
    this.batteryVal = document.getElementById("battery-val");

    this.gasBadge = document.getElementById("gas-status-badge");
    this.gasPpmVal = document.getElementById("gas-ppm-val");
    this.gasBar = document.getElementById("gas-hazard-bar");

    this.thermalBadge = document.getElementById("thermal-status-badge");
    this.thermalMaxVal = document.getElementById("thermal-max-val");
    this.thermalAvgVal = document.getElementById("thermal-avg-val");
    this.thermalGrid = document.getElementById("thermal-grid");

    this.alertsList = document.getElementById("alerts-list");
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
    this.btnLive.addEventListener("click", () => this.setMode("live"));
    this.btnDemo.addEventListener("click", () => this.triggerDemo());

    this.videoInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        this.handleVideoUpload(e.target.files[0]);
      }
    });

    this.sceneSelector.addEventListener("change", (e) => {
      const sceneId = e.target.value;
      if (sceneId) {
        this.loadScene(sceneId);
      }
    });
  }

  setMode(mode) {
    this.currentMode = mode;
    if (mode === "offline") {
      this.btnOffline.classList.add("active");
      this.btnLive.classList.remove("active");
      this.telemetryBadge.className = "badge";
      this.telemetryBadge.innerText = "OFFLINE MODE";
      this.rosNodeVal.innerText = "STANDBY";
      this.disconnectLiveStream();
      if (window.rmapViewer) {
        window.rmapViewer.clearLiveOverlays();
      }
      this.addAlert("SYSTEM", "Switched to Mode A: Offline Video Reconstruction.");
    } else {
      this.btnLive.classList.add("active");
      this.btnOffline.classList.remove("active");
      this.telemetryBadge.className = "badge badge-success";
      this.telemetryBadge.innerText = "STREAMING";
      this.rosNodeVal.innerText = "ONLINE (ROS 2)";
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
        if (window.rmapViewer) {
          window.rmapViewer.updateLiveRobot(data);
        }
      } catch (err) {
        console.error("Telemetry parse error:", err);
      }
    };

    this.eventSource.onerror = () => {
      this.telemetryBadge.className = "badge badge-warn";
      this.telemetryBadge.innerText = "RECONNECTING";
    };
  }

  disconnectLiveStream() {
    if (this.eventSource) {
      this.eventSource.close();
      this.eventSource = null;
    }
  }

  updateTelemetryHUD(data) {
    // Robot status
    this.headingVal.innerText = `${data.robot_pose.yaw_deg}°`;
    this.batteryVal.innerText = `${data.status.battery_pct}%`;

    // Gas Hazard
    const ppm = data.gas.ppm;
    this.gasPpmVal.innerText = ppm.toFixed(1);

    const pct = Math.min(100, Math.max(0, (ppm / 800) * 100));
    this.gasBar.style.width = `${pct}%`;

    if (data.gas.status === "DANGER") {
      this.gasBadge.className = "badge badge-danger";
      this.gasBadge.innerText = "LETHAL HAZARD";
    } else if (data.gas.status === "WARNING") {
      this.gasBadge.className = "badge badge-warn";
      this.gasBadge.innerText = "WARNING";
    } else {
      this.gasBadge.className = "badge badge-safe";
      this.gasBadge.innerText = "SAFE";
    }

    // Thermal IR
    this.thermalMaxVal.innerText = `${data.thermal.max_celsius.toFixed(1)} °C`;
    this.thermalAvgVal.innerText = `${data.thermal.avg_celsius.toFixed(1)} °C`;

    if (data.thermal.status === "HOTSPOT") {
      this.thermalBadge.className = "badge badge-danger";
      this.thermalBadge.innerText = "HOTSPOT ALERT";
    } else {
      this.thermalBadge.className = "badge badge-safe";
      this.thermalBadge.innerText = `${data.thermal.max_celsius.toFixed(1)}°C`;
    }

    // Render 8x8 Thermal pixels
    if (data.thermal.matrix_8x8) {
      let idx = 0;
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
          const temp = data.thermal.matrix_8x8[r][c];
          this.thermalCells[idx].style.backgroundColor = this.tempToColor(temp);
          idx++;
        }
      }
    }

    // Active Alerts
    if (data.alerts && data.alerts.length > 0) {
      data.alerts.forEach((alert) => {
        // Debounce: don't spam duplicate alerts if same severity
        if (this.lastAlertMsg !== alert.message) {
          this.lastAlertMsg = alert.message;
          this.addAlert(alert.severity, alert.message);
        }
      });
    }
  }

  tempToColor(temp) {
    // Maps 20C (cool blue) to 65C (white hot)
    const norm = Math.min(1.0, Math.max(0.0, (temp - 22.0) / 40.0));
    if (norm < 0.2) return `rgb(0, ${Math.round(norm * 5 * 180)}, 255)`; // Deep blue to cyan
    if (norm < 0.5) return `rgb(0, 255, ${Math.round((1 - (norm - 0.2) / 0.3) * 200)})`; // Cyan to green
    if (norm < 0.8) return `rgb(255, ${Math.round((1 - (norm - 0.5) / 0.3) * 255)}, 0)`; // Yellow to orange
    return `rgb(255, ${Math.round((norm - 0.8) / 0.2 * 255)}, ${Math.round((norm - 0.8) / 0.2 * 255)})`; // Red to white-hot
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
    if (this.alertsList.children.length > 30) {
      this.alertsList.removeChild(this.alertsList.lastChild);
    }
  }

  async handleVideoUpload(file) {
    this.showModal("UPLOADING RECONNAISSANCE VIDEO", "Transferring video package to backend pipeline...", 5);
    const formData = new FormData();
    formData.append("file", file);

    try {
      const uploadRes = await fetch("/api/upload", { method: "POST", body: formData });
      const uploadData = await uploadRes.json();

      this.updateModalProgress(15, "Video uploaded. Triggering AI pipeline...");

      const processRes = await fetch(`/api/process/${uploadData.video_id}`, { method: "POST" });
      const processData = await processRes.json();

      this.pollJobStatus(uploadData.video_id);
    } catch (err) {
      alert("Upload failed: " + err);
      this.hideModal();
    }
  }

  async pollJobStatus(videoId) {
    const interval = setInterval(async () => {
      try {
        const res = await fetch(`/api/status/${videoId}`);
        const data = await res.json();

        if (data.status === "processing") {
          this.updateModalProgress(data.progress, data.message);
        } else if (data.status === "completed") {
          clearInterval(interval);
          this.updateModalProgress(100, "Reconstruction finalized! Loading 3D space...");
          setTimeout(async () => {
            // New scene has its own unique scene_{video_id} folder and does
            // not overwrite any previous scene - refresh the selector so
            // it (and every prior scene) stays listed, then activate it.
            await this.refreshSceneList({ selectSceneId: data.scene_id });
            this.hideModal();
          }, 800);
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
    this.showModal("INITIALIZING SYNTHETIC TEST ROOM", "Synthesizing walkthrough video & running 3D pipeline...", 15);
    try {
      const res = await fetch("/api/demo/run");
      const data = await res.json();
      this.updateModalProgress(85, "Rendering point cloud and grounding 3D objects...");

      setTimeout(async () => {
        if (window.rmapViewer && data.scene) {
          window.rmapViewer.loadSceneData(data.scene);
          this.activeSceneId = data.scene_id;
        }
        // Repopulate the scene selector (demo scenes are cached/reused,
        // not duplicated) and reflect the demo scene as active.
        await this.refreshSceneList({});
        if (this.sceneSelector && data.scene_id) {
          this.sceneSelector.value = data.scene_id;
        }
        this.updateModalProgress(100, "Demo room loaded successfully!");
        setTimeout(() => this.hideModal(), 500);
        this.addAlert("DEMO", "Sample room loaded: Office Chair, Monitor, Door, and 3D Point Cloud.");
      }, 700);
    } catch (err) {
      alert("Demo generation failed: " + err);
      this.hideModal();
    }
  }

  async loadScene(sceneId) {
    try {
      const res = await fetch(`/api/scene/${sceneId}`);
      if (!res.ok) {
        throw new Error(`Scene not found: ${sceneId}`);
      }
      const sceneData = await res.json();
      if (window.rmapViewer) {
        window.rmapViewer.loadSceneData(sceneData);
      }
      this.activeSceneId = sceneId;
      if (this.sceneSelector) {
        this.sceneSelector.value = sceneId;
      }
      this.addAlert("RECON", `Scene [${sceneId}] loaded with ${sceneData.total_points} vertices.`);
    } catch (err) {
      console.error("Failed to load scene:", err);
      this.addAlert("WARNING", `Failed to load scene [${sceneId}].`);
    }
  }

  /**
   * Refreshes the scene selector dropdown from /api/scenes (newest first).
   * Multiple scenes can coexist - demo runs, past uploads, and externally
   * imported reconstructions like scene_colmap_rmap all remain listed and
   * selectable; nothing is ever removed from the list here.
   *
   * On first load (`selectPreferred: true`) this prefers
   * PREFERRED_DEFAULT_SCENE_ID if it exists, otherwise falls back to the
   * newest scene. Subsequent calls (e.g. after a demo/upload completes)
   * just refresh the dropdown's contents without changing what's loaded,
   * unless `selectSceneId` is given (used right after a new scene finishes
   * processing, so it becomes active automatically).
   */
  async refreshSceneList(opts = {}) {
    const { selectPreferred = false, selectSceneId = null } = opts;
    try {
      const res = await fetch("/api/scenes");
      const scenes = await res.json();

      if (this.sceneSelector) {
        this.sceneSelector.innerHTML = "";
        if (!scenes || scenes.length === 0) {
          const opt = document.createElement("option");
          opt.value = "";
          opt.innerText = "-- no scenes yet --";
          this.sceneSelector.appendChild(opt);
        } else {
          scenes.forEach((s) => {
            const opt = document.createElement("option");
            opt.value = s.scene_id;
            const pointsLabel = (s.total_points || 0).toLocaleString();
            opt.innerText = `${s.scene_id} (${pointsLabel} pts)`;
            this.sceneSelector.appendChild(opt);
          });
        }
      }

      if (!scenes || scenes.length === 0) return;

      if (selectSceneId && scenes.some((s) => s.scene_id === selectSceneId)) {
        await this.loadScene(selectSceneId);
        return;
      }

      if (selectPreferred) {
        const preferred = scenes.find((s) => s.scene_id === PREFERRED_DEFAULT_SCENE_ID);
        // Scenes are already sorted newest-first by the backend, so
        // scenes[0] is "the newest valid scene" whenever the preferred
        // scene isn't present.
        await this.loadScene(preferred ? preferred.scene_id : scenes[0].scene_id);
      }
    } catch (e) {
      // Backend starting up - scene selector stays empty until retried
    }
  }

  showModal(title, desc, pct) {
    this.modal.style.display = "flex";
    this.procStageTitle.innerText = title;
    this.procStageDesc.innerText = desc;
    this.updateModalProgress(pct, desc);
  }

  updateModalProgress(pct, desc) {
    this.procFill.style.width = `${pct}%`;
    this.procPct.innerText = `${pct}%`;
    if (desc) this.procStageDesc.innerText = desc;
  }

  hideModal() {
    this.modal.style.display = "none";
  }
}

// Instantiate console controller
window.rmapConsole = new RMapConsoleController();
