/**
 * R-MAP 3D Interactive Tele-Exploration Engine (Three.js)
 * Supports Solid 3D Polygonal Mesh Surfaces (VR Sense), Dense Point Cloud Splats,
 * Wireframe Mode, First-Person WASD Walkthrough, and Tactical Dynamic Hazard Overlays.
 */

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

    // Grid Floor
    this.createGridFloor();

    // Scene Groups
    this.meshGroup = new THREE.Group();
    this.pointCloudGroup = new THREE.Group();
    this.objectsGroup = new THREE.Group();
    this.robotMarkerGroup = new THREE.Group();
    this.lidarPointsGroup = new THREE.Group();

    this.scene.add(this.meshGroup);
    this.scene.add(this.pointCloudGroup);
    this.scene.add(this.objectsGroup);
    this.scene.add(this.robotMarkerGroup);
    this.scene.add(this.lidarPointsGroup);

    // Active Render Style: "solid_mesh" | "point_cloud" | "wireframe"
    // Reset by loadSceneData() based on actual scene data.
    this.renderStyle = "point_cloud";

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

  createGridFloor() {
    // Tactical ground grid
    const size = 60;
    const divisions = 60;
    const grid = new THREE.GridHelper(size, divisions, 0x00ff9d, 0x141d27);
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
        this.orbitControls.target.set(this.currentCentroid[0], this.currentCentroid[1], this.currentCentroid[2]);
        this.camera.position.set(this.currentCentroid[0], this.currentCentroid[1] + 6.0, this.currentCentroid[2] + 9.0);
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

  /**
   * Loads and renders a reconstructed 3D scene.
   * Telemetry.js calls this AFTER calling _updateMetricsFromScene(),
   * so this method only handles Three.js geometry — no DOM metric writes.
   */
  loadSceneData(sceneData) {
    // ── Clear old geometry ──────────────────────────────────────────
    while (this.meshGroup.children.length > 0) {
      const obj = this.meshGroup.children[0];
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) obj.material.dispose();
      this.meshGroup.remove(obj);
    }
    while (this.pointCloudGroup.children.length > 0) {
      const obj = this.pointCloudGroup.children[0];
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) obj.material.dispose();
      this.pointCloudGroup.remove(obj);
    }
    this.solidMesh = null;

    const positions = new Float32Array(sceneData.positions || []);
    const colors    = new Float32Array(sceneData.colors    || []);

    // ── Determine representation from data ─────────────────────────
    const hasMesh = !!(sceneData.has_mesh && sceneData.indices && sceneData.indices.length > 0);

    if (hasMesh) {
      this.renderStyle = "solid_mesh";
    } else {
      this.renderStyle = "point_cloud";
    }

    // ── 1. BUILD SOLID 3D SURFACE MESH ─────────────────────────────
    if (hasMesh) {
      const meshGeo = new THREE.BufferGeometry();
      meshGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      meshGeo.setAttribute("color",    new THREE.BufferAttribute(colors, 3));
      meshGeo.setIndex(new THREE.BufferAttribute(new Uint32Array(sceneData.indices), 1));
      meshGeo.computeVertexNormals();

      const meshMat = new THREE.MeshStandardMaterial({
        vertexColors: true,
        side: THREE.DoubleSide,
        roughness: 0.65,
        metalness: 0.15,
        flatShading: false
      });

      this.solidMesh = new THREE.Mesh(meshGeo, meshMat);
      this.solidMesh.castShadow    = true;
      this.solidMesh.receiveShadow = true;
      this.meshGroup.add(this.solidMesh);
    }

    // ── 2. BUILD POINT CLOUD ────────────────────────────────────────
    if (positions.length > 0) {
      const ptGeo = new THREE.BufferGeometry();
      ptGeo.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      ptGeo.setAttribute("color",    new THREE.BufferAttribute(colors, 3));

      const ptMat = new THREE.PointsMaterial({
        size: 0.05,
        vertexColors: true,
        transparent: false,
        opacity: 1.0
      });

      const pointCloud = new THREE.Points(ptGeo, ptMat);
      this.pointCloudGroup.add(pointCloud);
    }

    // ── 3. Show correct group based on renderStyle ──────────────────
    this.meshGroup.visible        = (this.renderStyle === "solid_mesh" || this.renderStyle === "wireframe");
    this.pointCloudGroup.visible  = (this.renderStyle === "point_cloud");

    // ── 4. CAMERA TRAJECTORY PATH ──────────────────────────────────
    if (sceneData.camera_path && sceneData.camera_path.length > 1) {
      const pathPoints = sceneData.camera_path.map(p => new THREE.Vector3(p[0], p[1], p[2]));
      const pathGeo    = new THREE.BufferGeometry().setFromPoints(pathPoints);
      const pathMat    = new THREE.LineBasicMaterial({ color: 0x00f0ff, linewidth: 2 });
      const pathLine   = new THREE.Line(pathGeo, pathMat);
      this.meshGroup.add(pathLine);
    }

    // ── 5. DETECTED OBJECTS ─────────────────────────────────────────
    if (sceneData.objects && sceneData.objects.length > 0) {
      this.render3DObjects(sceneData.objects);
    } else {
      // Clear old objects
      while (this.objectsGroup.children.length > 0)
        this.objectsGroup.remove(this.objectsGroup.children[0]);
      const ol = document.getElementById("objects-list");
      if (ol) ol.innerHTML = '<div class="empty-state">No objects detected.</div>';
      const badge = document.getElementById("object-count-badge");
      if (badge) badge.innerText = "0";
    }

    // ── 6. CAMERA FRAMING from scene bounds ─────────────────────────
    if (sceneData.bounds) {
      const min = sceneData.bounds.min;
      const max = sceneData.bounds.max;
      const cx  = (min[0] + max[0]) / 2.0;
      const cy  = (min[1] + max[1]) / 2.0;
      const cz  = (min[2] + max[2]) / 2.0;
      const dx  = max[0] - min[0];
      const dy  = max[1] - min[1];
      const dz  = max[2] - min[2];
      const radius   = Math.max(dx, dy, dz) * 0.75;
      const centroid = new THREE.Vector3(cx, cy, cz);
      this.currentCentroid = [cx, cy, cz];

      // Reset camera to a good orbit position for the new scene
      this.camera.position.set(cx, cy + radius * 0.5, cz + radius * 1.2);
      this.camera.lookAt(centroid);
      if (this.orbitControls) {
        this.orbitControls.target.copy(centroid);
        this.orbitControls.update();
      }

      // Align tactical floor grid with scene floor
      this.grid.position.y = min[1] - 0.02;
    } else {
      this.camera.position.set(0, 2.0, 5.0);
      this.camera.lookAt(0, 0, 0);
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
   * Updates Live Mode Visuals (Robot position and 360 LiDAR Scan points).
   */
  updateLiveRobot(telemetry) {
    const p = telemetry.robot_pose;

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

    this.robotMesh.position.set(p.x, p.y + 0.1, p.z);
    this.robotMesh.rotation.y = -THREE.MathUtils.degToRad(p.yaw_deg);

    // Update 360 LiDAR points
    if (telemetry.lidar_points && telemetry.lidar_points.length > 0) {
      while (this.lidarPointsGroup.children.length > 0) {
        const c = this.lidarPointsGroup.children[0];
        c.geometry.dispose();
        c.material.dispose();
        this.lidarPointsGroup.remove(c);
      }

      const pointsArray = new Float32Array(telemetry.lidar_points);
      const lidarGeo = new THREE.BufferGeometry();
      lidarGeo.setAttribute("position", new THREE.BufferAttribute(pointsArray, 3));

      const isDanger = telemetry.gas.status === "DANGER" || telemetry.thermal.status === "HOTSPOT";
      const lidarMat = new THREE.PointsMaterial({
        size: 0.08,
        color: isDanger ? 0xff3344 : 0x00f0ff
      });

      const lidarMesh = new THREE.Points(lidarGeo, lidarMat);
      this.lidarPointsGroup.add(lidarMesh);
    }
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

      const speed = this.moveState.sprint ? 7.0 : 3.5;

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
