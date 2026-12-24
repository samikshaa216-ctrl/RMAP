/**
 * R-MAP Telemetry & Console Controller
 * Manages Mode A (Offline Video Upload & Pipeline) and Mode B (Live Robot Sensor Stream).
 */

class RMapConsoleController {
  constructor() {
    this.currentMode = "offline"; // "offline" | "live"
    this.eventSource = null;

    this.initElements();
    this.initThermalGrid();
    this.bindEvents();
    this.checkInitialScenes();
  }

  initElements() {
    this.btnOffline = document.getElementById("btn-mode-offline");
    this.btnLive = document.getElementById("btn-mode-live");
    this.btnDemo = document.getElementById("btn-run-demo");
    this.videoInput = document.getElementById("video-upload-input");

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
    } else if (ppm > 350) {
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
            await this.loadScene(data.scene_id);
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

      setTimeout(() => {
        if (window.rmapViewer && data.scene) {
          window.rmapViewer.loadSceneData(data.scene);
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
      const sceneData = await res.json();
      if (window.rmapViewer) {
        window.rmapViewer.loadSceneData(sceneData);
      }
      this.addAlert("RECON", `Scene [${sceneId}] loaded with ${sceneData.total_points} vertices.`);
    } catch (err) {
      console.error("Failed to load scene:", err);
    }
  }

  async checkInitialScenes() {
    try {
      const res = await fetch("/api/scenes");
      const scenes = await res.json();
      if (scenes && scenes.length > 0) {
        await this.loadScene(scenes[0].scene_id);
      }
    } catch (e) {
      // Backend starting up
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
