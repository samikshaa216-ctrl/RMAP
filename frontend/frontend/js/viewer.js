/**
 * R-MAP 3D Interactive Tele-Exploration Engine (Three.js)
 * Supports Solid 3D Polygonal Mesh Surfaces (VR Sense), Dense Point Cloud Splats,
 * Wireframe Mode, First-Person WASD Walkthrough, and Tactical Dynamic Hazard Overlays.
 */

// Visual style per hazard type. `type` is an open, extensible schema -
// only "thermal" and "gas" are currently emitted by mock_telemetry.py,
// but "fire", "smoke", "maintenance", and "obstacle" are already
// supported here so a future ROS 2 telemetry source (or a reconstruction
// pipeline that detects maintenance issues) can emit them with no
// frontend changes required.
const HAZARD_STYLES = {
  thermal:     { icon: "\u{1F321}\uFE0F", color: 0xffb700, dangerColor: 0xff3344 },
  gas:         { icon: "\u2623\uFE0F",     color: 0xffb700, dangerColor: 0xff3344 },
  fire:        { icon: "\u{1F525}",        color: 0xff5500, dangerColor: 0xff0000 },
  smoke:       { icon: "\u{1F4A8}",        color: 0x999999, dangerColor: 0x666666 },
  maintenance: { icon: "\u{1F527}",        color: 0x00b4d8, dangerColor: 0x0077aa },
  obstacle:    { icon: "\u{1F6A7}",        color: 0xffee00, dangerColor: 0xff8800 },
  default:     { icon: "\u26A0\uFE0F",     color: 0xffb700, dangerColor: 0xff3344 }
};

class RMapViewer {
  constructor(canvasId, containerId) {
    this.canvas = document.getElementById(canvasId);
    this.container = document.getElementById(containerId);

    // Scene & Camera
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x06090d);
    this.scene.fog = new THREE.FogExp2(0x06090d, 0.025);

    const aspect = this.container.clientWidth / this.container.clientHeight;
    this.camera = new THREE.PerspectiveCamera(65, aspect, 0.1, 1000);
    this.camera.position.set(0, 1.6, 2.5); // Initial eye-level (1.6m)
    this.scene.add(this.camera);

    // WebGL Renderer
    this.renderer = new THREE.WebGLRenderer({ canvas: this.canvas, antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(this.container.clientWidth, this.container.clientHeight);
    this.renderer.shadowMap.enabled = true;

    // Environmental & Tactical Lighting
    this.setupLighting();

    // Grid Floor (resized/faded per-scene in resizeGridToScene; this is
    // just a sensible default before any scene has been loaded)
    this.resizeGridToScene(14);

    // Scene Groups
    this.meshGroup = new THREE.Group();
    this.pointCloudGroup = new THREE.Group();
    this.objectsGroup = new THREE.Group();
    this.robotMarkerGroup = new THREE.Group();
    this.lidarPointsGroup = new THREE.Group();
    this.hazardsGroup = new THREE.Group();

    this.scene.add(this.meshGroup);
    this.scene.add(this.pointCloudGroup);
    this.scene.add(this.objectsGroup);
    this.scene.add(this.robotMarkerGroup);
    this.scene.add(this.lidarPointsGroup);
    this.scene.add(this.hazardsGroup);

    // Visualization-only coordinate transform applied to whatever scene is
    // currently loaded (see computeVisualTransform). Identity until a scene
    // with out-of-range bounds is loaded. Live telemetry (robot/LiDAR/
    // hazards) is passed through the same transform so everything drawn
    // shares one coordinate frame - see updateLiveRobot().
    this.sceneTransform = { scale: 1, centroid: [0, 0, 0] };

    // Base first-person walking speed (m/s), adapted per-scene in
    // loadSceneData() based on the (post-normalization) scene diagonal.
    this.baseSpeed = 3.5;

    // Active Render Style: "solid_mesh" | "point_cloud" | "wireframe"
    this.renderStyle = "solid_mesh";

    // Controls
    this.isFirstPerson = true;
    this.setupControls();

    // Movement state (WASD)
    this.moveState = {
      forward: false,
      backward: false,
      left: false,
      right: false,
      up: false,
      down: false,
      sprint: false
    };
    this.velocity = new THREE.Vector3();
    this.direction = new THREE.Vector3();
    this.prevTime = performance.now();

    // Performance telemetry
    this.frameCount = 0;
    this.lastFpsUpdate = performance.now();

    // Setup Event Listeners & Resize
    this.setupEventListeners();
    window.addEventListener("resize", () => this.onWindowResize());

    // Start Render Loop
    this.animate = this.animate.bind(this);
    requestAnimationFrame(this.animate);
  }

  setupLighting() {
    // Ambient light
    const hemiLight = new THREE.HemisphereLight(0xddeeff, 0x111622, 0.85);
    hemiLight.position.set(0, 50, 0);
    this.scene.add(hemiLight);

    // Main Directional Sun / Overhead Light
    const dirLight = new THREE.DirectionalLight(0xffffff, 0.75);
    dirLight.position.set(15, 25, 10);
    this.scene.add(dirLight);

    // Fill Light
    const fillLight = new THREE.DirectionalLight(0x00f0ff, 0.35);
    fillLight.position.set(-15, -10, -10);
    this.scene.add(fillLight);

    // Tactical Headlamp / Searchlight attached to camera (VR Immersion)
    this.flashlight = new THREE.SpotLight(0xfff5e6, 1.4, 30, Math.PI / 3.5, 0.35, 1.0);
    this.flashlight.position.set(0, 0, 0);
    this.flashlightTarget = new THREE.Object3D();
    this.flashlightTarget.position.set(0, 0, -5);
    this.camera.add(this.flashlight);
    this.camera.add(this.flashlightTarget);
    this.flashlight.target = this.flashlightTarget;
  }

  /**
   * Rebuilds the tactical ground grid sized and faded to the currently
   * loaded scene, so it reads as a floor reference rather than dominating
   * the view. `targetDiagonal` is the (post-normalization) scene diagonal
   * in meters; the grid is sized to comfortably contain it without being
   * dramatically larger.
   */
  resizeGridToScene(targetDiagonal) {
    if (this.grid) {
      this.scene.remove(this.grid);
      this.grid.geometry.dispose();
      this.grid.material.dispose();
    }

    const size = Math.min(Math.max(Math.ceil((targetDiagonal || 14) * 1.6), 14), 50);
    const divisions = Math.round(size); // ~1m per cell

    const grid = new THREE.GridHelper(size, divisions, 0x00ff9d, 0x141d27);
    grid.material.transparent = true;
    grid.material.opacity = 0.25; // subdued so reconstructed geometry stays visually dominant
    grid.position.y = 0;
    this.scene.add(grid);
    this.grid = grid;
  }

  setupControls() {
    // First-person pointer lock
    this.pointerLockControls = new THREE.PointerLockControls(this.camera, document.body);

    const overlay = document.getElementById("instructions-overlay");
    const enterBtn = document.getElementById("btn-enter-view");

    enterBtn.addEventListener("click", () => {
      this.pointerLockControls.lock();
    });

    this.pointerLockControls.addEventListener("lock", () => {
      overlay.style.display = "none";
    });

    this.pointerLockControls.addEventListener("unlock", () => {
      if (this.isFirstPerson) {
        overlay.style.display = "flex";
      }
    });

    // Orbit controls (inspection view)
    this.orbitControls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
    this.orbitControls.enableDamping = true;
    this.orbitControls.dampingFactor = 0.05;
    this.orbitControls.enabled = false; // Disabled by default in FPS mode
  }

  toggleCameraMode() {
    this.isFirstPerson = !this.isFirstPerson;
    const btn = document.getElementById("btn-toggle-camera-mode");
    const overlay = document.getElementById("instructions-overlay");

    if (this.isFirstPerson) {
      btn.innerText = "🎥 VIEW: FIRST-PERSON";
      this.orbitControls.enabled = false;
      overlay.style.display = "flex";
    } else {
      btn.innerText = "🛰️ VIEW: ORBIT INSPECT";
      this.pointerLockControls.unlock();
      overlay.style.display = "none";
      this.orbitControls.enabled = true;
      if (this.currentCentroid) {
        // Frame the orbit camera relative to the scene's own (normalized)
        // extent rather than a fixed offset, so it works for both a small
        // scan and a large one.
        const ext = this.currentExtent || [10, 6, 10];
        const offsetY = ext[1] * 0.6 + 2.0;
        const offsetZ = ext[2] * 0.6 + 3.0;
        this.orbitControls.target.set(this.currentCentroid[0], this.currentCentroid[1], this.currentCentroid[2]);
        this.camera.position.set(this.currentCentroid[0], this.currentCentroid[1] + offsetY, this.currentCentroid[2] + offsetZ);
      }
    }
  }

  toggleRenderStyle() {
    const btn = document.getElementById("btn-toggle-render-style");
    if (this.renderStyle === "solid_mesh") {
      this.renderStyle = "point_cloud";
      btn.innerText = "🌐 RENDER: POINT CLOUD";
      this.meshGroup.visible = false;
      this.pointCloudGroup.visible = true;
    } else if (this.renderStyle === "point_cloud") {
      this.renderStyle = "wireframe";
      btn.innerText = "🔲 RENDER: WIREFRAME";
      this.meshGroup.visible = true;
      this.pointCloudGroup.visible = false;
      if (this.solidMesh) {
        this.solidMesh.material.wireframe = true;
      }
    } else {
      this.renderStyle = "solid_mesh";
      btn.innerText = "🏛️ RENDER: SOLID MESH";
      this.meshGroup.visible = true;
      this.pointCloudGroup.visible = false;
      if (this.solidMesh) {
        this.solidMesh.material.wireframe = false;
      }
    }
  }

  setupEventListeners() {
    const onKeyDown = (e) => {
      switch (e.code) {
        case "KeyW":
        case "ArrowUp":
          this.moveState.forward = true;
          break;
        case "KeyS":
        case "ArrowDown":
          this.moveState.backward = true;
          break;
        case "KeyA":
        case "ArrowLeft":
          this.moveState.left = true;
          break;
        case "KeyD":
        case "ArrowRight":
          this.moveState.right = true;
          break;
        case "Space":
          this.moveState.up = true;
          break;
        case "KeyC":
          this.moveState.down = true;
          break;
        case "ShiftLeft":
        case "ShiftRight":
          this.moveState.sprint = true;
          break;
      }
    };

    const onKeyUp = (e) => {
      switch (e.code) {
        case "KeyW":
        case "ArrowUp":
          this.moveState.forward = false;
          break;
        case "KeyS":
        case "ArrowDown":
          this.moveState.backward = false;
          break;
        case "KeyA":
        case "ArrowLeft":
          this.moveState.left = false;
          break;
        case "KeyD":
        case "ArrowRight":
          this.moveState.right = false;
          break;
        case "Space":
          this.moveState.up = false;
          break;
        case "KeyC":
          this.moveState.down = false;
          break;
        case "ShiftLeft":
        case "ShiftRight":
          this.moveState.sprint = false;
          break;
      }
    };

    document.addEventListener("keydown", onKeyDown);
    document.addEventListener("keyup", onKeyUp);

    document.getElementById("btn-toggle-camera-mode").addEventListener("click", () => {
      this.toggleCameraMode();
    });

    const styleBtn = document.getElementById("btn-toggle-render-style");
    if (styleBtn) {
      styleBtn.addEventListener("click", () => {
        this.toggleRenderStyle();
      });
    }
  }

  onWindowResize() {
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  // ============================================================
  // VISUALIZATION-ONLY SCENE NORMALIZATION
  //
  // Monocular reconstructions (depth-based or COLMAP) have arbitrary,
  // non-metric scale - a "bedroom" can come back with bounds spanning
  // 90+ units. We NEVER rewrite the source scene.json (positions/bounds
  // on disk stay exactly as reconstructed, which matters if this data is
  // later reused for robotics/ROS work). Instead we compute a per-scene
  // transform here, purely for what gets drawn:
  //
  //     viewer_point = (source_point - centroid) * scale
  //
  // `scale` is 1 (no-op) unless the scene's largest bound dimension falls
  // outside a plausible real-world indoor range - in which case it is
  // isotropically (uniformly in x/y/z, so shape/proportions are exactly
  // preserved) rescaled so the largest dimension becomes ~12m, a
  // comfortable walkable size. `centroid` re-centers the scene at the
  // world origin so spawn/camera-framing logic behaves consistently
  // regardless of where the raw reconstruction happened to sit in space.
  // ============================================================
  computeVisualTransform(bounds) {
    const IDENTITY = { scale: 1, centroid: [0, 0, 0] };
    if (!bounds || !bounds.min || !bounds.max) return IDENTITY;

    const min = bounds.min, max = bounds.max;
    const extent = [max[0] - min[0], max[1] - min[1], max[2] - min[2]];
    const maxExtent = Math.max(extent[0], extent[1], extent[2], 1e-6);

    const PLAUSIBLE_MIN_M = 1.5;   // smaller than this is almost certainly mis-scaled too
    const PLAUSIBLE_MAX_M = 30.0;  // larger than this is not a literal room at 1:1 scale
    const TARGET_MAX_DIM = 12.0;

    let scale = 1.0;
    if (maxExtent > PLAUSIBLE_MAX_M || maxExtent < PLAUSIBLE_MIN_M) {
      scale = TARGET_MAX_DIM / maxExtent;
      scale = Math.min(Math.max(scale, 0.005), 50); // guard against degenerate scenes
    }

    const centroid = [
      (min[0] + max[0]) / 2,
      (min[1] + max[1]) / 2,
      (min[2] + max[2]) / 2
    ];

    return { scale, centroid };
  }

  transformPoint(p, t) {
    t = t || this.sceneTransform;
    return [
      (p[0] - t.centroid[0]) * t.scale,
      (p[1] - t.centroid[1]) * t.scale,
      (p[2] - t.centroid[2]) * t.scale
    ];
  }

  transformFlatPositions(flat, t) {
    const out = new Float32Array(flat.length);
    for (let i = 0; i < flat.length; i += 3) {
      out[i] = (flat[i] - t.centroid[0]) * t.scale;
      out[i + 1] = (flat[i + 1] - t.centroid[1]) * t.scale;
      out[i + 2] = (flat[i + 2] - t.centroid[2]) * t.scale;
    }
    return out;
  }

  transformHazards(hazards, t) {
    t = t || this.sceneTransform;
    return (hazards || []).map((h) => ({
      ...h,
      position: this.transformPoint(h.position, t),
      radius: (h.radius || 0.8) * t.scale
    }));
  }

  /**
   * Adaptive point-splat size: denser clouds need smaller splats (or they
   * merge into a solid blob), sparser clouds need larger splats (or they
   * read as disconnected dots rather than a surface). Heuristic assumes
   * points are roughly evenly spread through the (now-normalized) scene
   * volume, so average spacing scales with the cube root of point count.
   */
  computeAdaptivePointSize(totalPoints) {
    const n = Math.max(totalPoints || 1, 1);
    let size = 0.9 / Math.cbrt(n);
    return Math.min(Math.max(size, 0.02), 0.18);
  }

  /**
   * Hides/clears anything drawn from live telemetry (robot marker, LiDAR
   * scan, spatial hazards) - used when leaving Live Robot mode so stale
   * live-mode visuals don't linger over an offline reconstruction.
   */
  clearLiveOverlays() {
    this.robotMarkerGroup.visible = false;
    this.lidarPointsGroup.visible = false;
    this.renderHazards([]);
  }

  /**
   * Renders spatial hazards (already in viewer/transformed coordinates)
   * as translucent 3D danger volumes + floating labels, and mirrors them
   * into the "ACTIVE SPATIAL HAZARDS" sidebar list. Skips rebuilding the
   * THREE.js group when the hazard set hasn't actually changed, since
   * this is called on every live-telemetry tick (~5Hz).
   */
  renderHazards(hazards) {
    hazards = hazards || [];
    const key = JSON.stringify(hazards);
    if (this._lastHazardsKey === key) return;
    this._lastHazardsKey = key;

    this.robotMarkerGroup.visible = true;
    this.lidarPointsGroup.visible = true;

    while (this.hazardsGroup.children.length > 0) {
      const obj = this.hazardsGroup.children[0];
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) obj.material.dispose();
      this.hazardsGroup.remove(obj);
    }

    const badge = document.getElementById("hazard-count-badge");
    if (badge) badge.innerText = hazards.length;

    const listEl = document.getElementById("hazards-list");
    if (listEl) listEl.innerHTML = "";

    if (hazards.length === 0) {
      if (listEl) listEl.innerHTML = '<li class="empty-state">No active hazards.</li>';
      return;
    }

    hazards.forEach((h) => {
      const style = HAZARD_STYLES[h.type] || HAZARD_STYLES.default;
      const isDanger = h.severity === "danger";
      const color = isDanger ? style.dangerColor : style.color;
      const radius = h.radius || 0.8;

      // Translucent spatial danger volume
      const sphereGeo = new THREE.SphereGeometry(radius, 20, 16);
      const sphereMat = new THREE.MeshBasicMaterial({
        color,
        transparent: true,
        opacity: isDanger ? 0.32 : 0.18,
        depthWrite: false
      });
      const sphere = new THREE.Mesh(sphereGeo, sphereMat);
      sphere.position.set(h.position[0], h.position[1], h.position[2]);
      sphere.userData.pulse = isDanger;
      this.hazardsGroup.add(sphere);

      // Crisp wireframe boundary so the volume reads clearly at a distance
      const wireGeo = new THREE.SphereGeometry(radius * 1.01, 12, 8);
      const wireMat = new THREE.MeshBasicMaterial({ color, wireframe: true, transparent: true, opacity: 0.55 });
      const wire = new THREE.Mesh(wireGeo, wireMat);
      wire.position.copy(sphere.position);
      this.hazardsGroup.add(wire);

      // Floating tactical label
      const valueStr = (h.value !== undefined && h.value !== null) ? ` ${h.value}${h.unit || ""}` : "";
      const sprite = this.createTextSprite(`${style.icon} ${h.label || h.type.toUpperCase()}${valueStr}`);
      sprite.position.set(h.position[0], h.position[1] + radius + 0.35, h.position[2]);
      this.hazardsGroup.add(sprite);

      // Sidebar status entry
      if (listEl) {
        const li = document.createElement("li");
        li.className = `hazard-item severity-${h.severity || "warning"}`;
        li.innerHTML = `<span class="hazard-label">${style.icon} ${h.label || h.type.toUpperCase()}</span><span class="hazard-value">${valueStr.trim()}</span>`;
        listEl.appendChild(li);
      }
    });
  }

  /**
   * Loads and renders a reconstructed 3D scene (Solid Polygonal Surface Mesh + Point Cloud).
   */
  loadSceneData(sceneData) {
    // Clear old geometry
    while (this.meshGroup.children.length > 0) {
      const obj = this.meshGroup.children[0];
      obj.geometry.dispose();
      obj.material.dispose();
      this.meshGroup.remove(obj);
    }

    while (this.pointCloudGroup.children.length > 0) {
      const obj = this.pointCloudGroup.children[0];
      obj.geometry.dispose();
      obj.material.dispose();
      this.pointCloudGroup.remove(obj);
    }

    // Compute (and store) the visualization-only transform for this scene.
    // See computeVisualTransform() above for the full rationale - source
    // coordinates in sceneData are never mutated.
    const transform = this.computeVisualTransform(sceneData.bounds);
    this.sceneTransform = transform;

    const positions = this.transformFlatPositions(sceneData.positions, transform);
    const colors = new Float32Array(sceneData.colors);
    const pointSize = this.computeAdaptivePointSize(sceneData.total_points);

    // 1. BUILD SOLID 3D SURFACE MESH (VR SENSE)
    if (sceneData.indices && sceneData.indices.length > 0) {
      const meshGeo = new THREE.BufferGeometry();
      meshGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      meshGeo.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      meshGeo.setIndex(new THREE.BufferAttribute(new Uint32Array(sceneData.indices), 1));
      
      // Calculate surface normals for smooth lighting
      meshGeo.computeVertexNormals();

      // Double-sided material with realistic PBR shading
      const meshMat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        side: THREE.DoubleSide,
        roughness: 0.65,
        metalness: 0.15,
        flatShading: false
      });

      this.solidMesh = new THREE.Mesh(meshGeo, meshMat);
      this.solidMesh.castShadow = true;
      this.solidMesh.receiveShadow = true;
      this.meshGroup.add(this.solidMesh);
      this.meshGroup.visible = true;
    } else {
      this.renderStyle = "point_cloud";
    }

    // 2. BUILD POINT CLOUD (Dense Splats)
    const ptGeo = new THREE.BufferGeometry();
    ptGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    ptGeo.setAttribute("color", new THREE.BufferAttribute(colors, 3));

    const ptMat = new THREE.PointsMaterial({
      size: pointSize, // Adaptive: scaled to point density (see computeAdaptivePointSize)
      vertexColors: true,
      transparent: false,
      opacity: 1.0
    });

    const pointCloud = new THREE.Points(ptGeo, ptMat);
    this.pointCloudGroup.add(pointCloud);
    this.pointCloudGroup.visible = (this.renderStyle === "point_cloud");

    // 3. RENDER CAMERA TRAJECTORY PATH (transformed into the same viewer space)
    if (sceneData.camera_path && sceneData.camera_path.length > 1) {
      const pathPoints = sceneData.camera_path.map((p) => {
        const tp = this.transformPoint(p, transform);
        return new THREE.Vector3(tp[0], tp[1], tp[2]);
      });
      const pathGeo = new THREE.BufferGeometry().setFromPoints(pathPoints);
      const pathMat = new THREE.LineBasicMaterial({ color: 0x00f0ff, linewidth: 3 });
      const pathLine = new THREE.Line(pathGeo, pathMat);
      this.meshGroup.add(pathLine);
    }

    // 4. RENDER 3D DETECTED OBJECTS (YOLO) - positions/dimensions transformed to match
    if (sceneData.objects) {
      const transformedObjects = sceneData.objects.map((o) => ({
        ...o,
        position: this.transformPoint(o.position, transform),
        dimensions: o.dimensions.map((d) => d * transform.scale)
      }));
      this.render3DObjects(transformedObjects);
    }

    // Any hazards embedded in the scene itself (currently always empty for
    // offline video reconstructions - live hazards come from telemetry
    // instead, see updateLiveRobot()). Clears any hazards left over from a
    // previous Live Robot session.
    this.renderHazards(this.transformHazards(sceneData.hazards, transform));

    // 5. IMMERSIVE SPAWN POSITION, CAMERA FRAMING & GRID SIZING
    // Bounds are transformed first so every downstream calculation
    // (spawn point, grid size, orbit framing, movement speed) works in
    // the same normalized ~12m-scale space the geometry was drawn in.
    if (sceneData.bounds) {
      const tMin = this.transformPoint(sceneData.bounds.min, transform);
      const tMax = this.transformPoint(sceneData.bounds.max, transform);
      const cx = (tMin[0] + tMax[0]) / 2.0;
      const cz = (tMin[2] + tMax[2]) / 2.0;
      const floorY = tMin[1];
      this.currentCentroid = [cx, (tMin[1] + tMax[1]) / 2.0, cz];

      const ex = Math.max(tMax[0] - tMin[0], 0.5);
      const ey = Math.max(tMax[1] - tMin[1], 0.5);
      const ez = Math.max(tMax[2] - tMin[2], 0.5);
      this.currentExtent = [ex, ey, ez];
      const diagonal = Math.sqrt(ex * ex + ey * ey + ez * ez);

      // Movement speed scales with the (normalized) scene size, so a tiny
      // scan and a large one both feel "walkable" rather than either
      // crawling across a huge space or overshooting a small one.
      this.baseSpeed = Math.min(Math.max(diagonal / 6.0, 1.5), 6.0);

      // Spawn just inside the far wall at standing height, facing the
      // centroid - keeps the operator inside the reconstructed volume
      // without spawning at its exact (often geometry-dense) center.
      const spawnMarginZ = Math.min(0.8, ez * 0.15);
      const spawnZ = tMax[2] - spawnMarginZ;
      this.camera.position.set(cx, floorY + Math.min(1.6, ey * 0.5), spawnZ);
      this.camera.lookAt(cx, floorY + Math.min(1.4, ey * 0.4), cz);

      // Tactical floor grid: resized/faded to this scene, aligned to floor
      this.resizeGridToScene(diagonal);
      this.grid.position.y = floorY - 0.02;
    } else {
      this.currentCentroid = [0, 0, 0];
      this.currentExtent = [10, 3, 10];
      this.baseSpeed = 3.5;
      this.camera.position.set(0, 1.6, 0);
      this.camera.lookAt(0, 1.4, -4.0);
      this.resizeGridToScene(14);
    }

    // Update metrics in HUD
    document.getElementById("metric-scene-id").innerText = sceneData.scene_id || "ACTIVE";
    const facesVal = document.getElementById("metric-faces");
    if (facesVal) {
      facesVal.innerText = (sceneData.total_faces || 0).toLocaleString();
    }
    document.getElementById("metric-points").innerText = (sceneData.total_points || 0).toLocaleString();
    document.getElementById("metric-voxel").innerText = `${(sceneData.voxel_size * 100).toFixed(1)} cm`;
    if (sceneData.bounds) {
      // Source (un-normalized) dimensions are shown for provenance, with
      // the applied visualization scale noted explicitly so it's clear
      // this is a display transform, not the reconstruction's real scale.
      const min = sceneData.bounds.min;
      const max = sceneData.bounds.max;
      const dx = (max[0] - min[0]).toFixed(1);
      const dy = (max[1] - min[1]).toFixed(1);
      const dz = (max[2] - min[2]).toFixed(1);
      const scaleNote = transform.scale !== 1 ? ` (viz \u00d7${transform.scale.toFixed(3)})` : "";
      document.getElementById("metric-bounds").innerText = `${dx} x ${dy} x ${dz} m${scaleNote}`;
    }
  }

  /**
   * Renders 3D bounding cubes and floating label sprites for YOLO objects.
   */
  render3DObjects(objects) {
    while (this.objectsGroup.children.length > 0) {
      const obj = this.objectsGroup.children[0];
      this.objectsGroup.remove(obj);
    }

    const objectsList = document.getElementById("objects-list");
    objectsList.innerHTML = "";
    document.getElementById("object-count-badge").innerText = objects.length;

    objects.forEach((o, idx) => {
      const [x, y, z] = o.position;
      const [w, h, d] = o.dimensions;

      // 3D Wireframe Bounding Box
      const boxGeo = new THREE.BoxGeometry(w, h, d);
      const edgesGeo = new THREE.EdgesGeometry(boxGeo);
      const lineMat = new THREE.LineBasicMaterial({ color: 0x00ff9d, linewidth: 2 });
      const wireframe = new THREE.LineSegments(edgesGeo, lineMat);
      wireframe.position.set(x, y, z);
      this.objectsGroup.add(wireframe);

      // Floating tactical text sprite
      const sprite = this.createTextSprite(`[${o.name}]`);
      sprite.position.set(x, y + h / 2 + 0.35, z);
      this.objectsGroup.add(sprite);

      // Add to left sidebar list
      const card = document.createElement("div");
      card.className = "object-item";
      card.innerHTML = `
        <div>
          <span class="object-name">${o.name}</span>
          <div class="object-coords">(${x.toFixed(1)}, ${y.toFixed(1)}, ${z.toFixed(1)})m</div>
        </div>
        <span class="badge badge-success">${Math.round(o.confidence * 100)}%</span>
      `;
      card.addEventListener("click", () => {
        // Smoothly focus camera on object
        this.camera.position.set(x, y + 0.5, z + 2.0);
        this.camera.lookAt(x, y, z);
      });
      objectsList.appendChild(card);
    });
  }

  createTextSprite(text) {
    const canvas = document.createElement("canvas");
    canvas.width = 256;
    canvas.height = 64;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "rgba(7, 10, 14, 0.88)";
    ctx.fillRect(0, 0, 256, 64);
    ctx.strokeStyle = "#00ff9d";
    ctx.lineWidth = 3;
    ctx.strokeRect(2, 2, 252, 60);

    ctx.font = "bold 24px Courier New, monospace";
    ctx.fillStyle = "#00ff9d";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, 128, 32);

    const texture = new THREE.CanvasTexture(canvas);
    const spriteMat = new THREE.SpriteMaterial({ map: texture, transparent: true });
    const sprite = new THREE.Sprite(spriteMat);
    sprite.scale.set(1.0, 0.25, 1.0);
    return sprite;
  }

  /**
   * Updates Live Mode Visuals (Robot position, 360 LiDAR scan, and spatial
   * hazards). Every position here is passed through the SAME
   * `this.sceneTransform` used for the loaded reconstruction, so the robot,
   * its LiDAR scan, and any hazards it reports all share one coordinate
   * frame with whatever point cloud/mesh is currently drawn - there is no
   * second, unrelated coordinate system.
   */
  updateLiveRobot(telemetry) {
    const t = this.sceneTransform;
    const rawP = telemetry.robot_pose;
    const p = this.transformPoint([rawP.x, rawP.y, rawP.z], t);

    this.robotMarkerGroup.visible = true;
    this.lidarPointsGroup.visible = true;

    // Create or update robot rover marker
    if (!this.robotMesh) {
      const geo = new THREE.CylinderGeometry(0.25, 0.25, 0.15, 16);
      const mat = new THREE.MeshStandardMaterial({ color: 0x00f0ff, metalness: 0.6, roughness: 0.3 });
      this.robotMesh = new THREE.Mesh(geo, mat);

      // Heading pointer arrow
      const arrowGeo = new THREE.ConeGeometry(0.1, 0.25, 8);
      arrowGeo.rotateX(Math.PI / 2);
      const arrowMat = new THREE.MeshBasicMaterial({ color: 0xffb700 });
      const arrow = new THREE.Mesh(arrowGeo, arrowMat);
      arrow.position.set(0, 0.1, -0.2);
      this.robotMesh.add(arrow);

      this.robotMarkerGroup.add(this.robotMesh);
    }

    const markerScale = Math.max(t.scale, 0.15); // keep marker visible even if heavily downscaled
    this.robotMesh.scale.setScalar(markerScale);
    this.robotMesh.position.set(p[0], p[1] + 0.1 * markerScale, p[2]);
    this.robotMesh.rotation.y = -THREE.MathUtils.degToRad(rawP.yaw_deg);

    // Update 360 LiDAR points
    if (telemetry.lidar_points && telemetry.lidar_points.length > 0) {
      while (this.lidarPointsGroup.children.length > 0) {
        const c = this.lidarPointsGroup.children[0];
        c.geometry.dispose();
        c.material.dispose();
        this.lidarPointsGroup.remove(c);
      }

      const raw = telemetry.lidar_points;
      const pointsArray = new Float32Array(raw.length);
      for (let i = 0; i < raw.length; i += 3) {
        const tp = this.transformPoint([raw[i], raw[i + 1], raw[i + 2]], t);
        pointsArray[i] = tp[0];
        pointsArray[i + 1] = tp[1];
        pointsArray[i + 2] = tp[2];
      }
      const lidarGeo = new THREE.BufferGeometry();
      lidarGeo.setAttribute("position", new THREE.BufferAttribute(pointsArray, 3));

      const isDanger = telemetry.gas.status === "DANGER" || telemetry.thermal.status === "HOTSPOT";
      const lidarMat = new THREE.PointsMaterial({
        size: Math.max(0.08 * t.scale, 0.02),
        color: isDanger ? 0xff3344 : 0x00f0ff
      });

      const lidarMesh = new THREE.Points(lidarGeo, lidarMat);
      this.lidarPointsGroup.add(lidarMesh);
    }

    // Spatial hazards reported by the telemetry/state layer (see
    // mock_telemetry.py) - rendered directly in the 3D scene, not just as
    // HUD text.
    this.renderHazards(this.transformHazards(telemetry.hazards, t));
  }

  animate() {
    requestAnimationFrame(this.animate);

    const time = performance.now();
    const delta = (time - this.prevTime) / 1000;

    // Movement physics in First-Person PointerLock mode
    if (this.isFirstPerson && this.pointerLockControls.isLocked) {
      this.velocity.x -= this.velocity.x * 10.0 * delta;
      this.velocity.z -= this.velocity.z * 10.0 * delta;
      this.velocity.y -= this.velocity.y * 10.0 * delta;

      this.direction.z = Number(this.moveState.forward) - Number(this.moveState.backward);
      this.direction.x = Number(this.moveState.right) - Number(this.moveState.left);
      this.direction.y = Number(this.moveState.up) - Number(this.moveState.down);
      this.direction.normalize();

      const base = this.baseSpeed || 3.5; // adapted per-scene in loadSceneData
      const speed = this.moveState.sprint ? base * 2.0 : base;

      if (this.moveState.forward || this.moveState.backward) {
        this.velocity.z -= this.direction.z * speed * 8.0 * delta;
      }
      if (this.moveState.left || this.moveState.right) {
        this.velocity.x -= this.direction.x * speed * 8.0 * delta;
      }
      if (this.moveState.up || this.moveState.down) {
        this.velocity.y += this.direction.y * speed * 8.0 * delta;
      }

      this.pointerLockControls.moveRight(-this.velocity.x * delta);
      this.pointerLockControls.moveForward(-this.velocity.z * delta);
      this.camera.position.y += this.velocity.y * delta;
    } else if (!this.isFirstPerson && this.orbitControls.enabled) {
      this.orbitControls.update();
    }

    // Pulse "danger" severity hazard volumes so they read as urgent
    if (this.hazardsGroup.children.length > 0) {
      const pulseScale = 1.0 + 0.08 * Math.sin(time * 0.006);
      this.hazardsGroup.children.forEach((c) => {
        if (c.userData && c.userData.pulse) {
          c.scale.setScalar(pulseScale);
        }
      });
    }

    // Update Footer Coordinates
    const pos = this.camera.position;
    document.getElementById("coord-x").innerText = `X: ${pos.x.toFixed(2)}m`;
    document.getElementById("coord-y").innerText = `Y: ${pos.y.toFixed(2)}m`;
    document.getElementById("coord-z").innerText = `Z: ${pos.z.toFixed(2)}m`;

    // FPS calculation
    this.frameCount++;
    if (time >= this.lastFpsUpdate + 1000) {
      const fps = Math.round((this.frameCount * 1000) / (time - this.lastFpsUpdate));
      document.getElementById("fps-counter").innerText = `${fps} FPS`;
      this.frameCount = 0;
      this.lastFpsUpdate = time;
    }

    this.prevTime = time;
    this.renderer.render(this.scene, this.camera);
  }
}

// Global viewer instance
window.rmapViewer = new RMapViewer("three-canvas", "viewport-container");
