import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';
import { Viewer, RenderMode, SceneFormat, SceneRevealMode } from './vendor/gaussian-splats-3d.module.js';

async function readCamera(input) {
  if (typeof input !== 'string') return input;
  const response = await fetch(input);
  if (!response.ok) throw new Error('无法读取拍摄机位');
  return response.json();
}

function cameraSetup(data) {
  const width = data.width ?? data.w, height = data.height ?? data.h;
  const fx = data.fx ?? data.fl_x, fy = data.fy ?? data.fl_y;
  const {cx, cy} = data;
  const pose = data.c2w ?? data.transform_matrix;
  if (![width, height, fx, fy].every(x => Number.isFinite(x) && x > 0)
      || ![cx, cy].every(Number.isFinite) || pose?.flat().length !== 16) {
    throw new Error('拍摄机位数据不完整');
  }

  const matrix = new THREE.Matrix4().set(...pose.flat());
  const position = new THREE.Vector3().setFromMatrixPosition(matrix);
  const up = new THREE.Vector3().setFromMatrixColumn(matrix, 1).normalize();
  const forward = new THREE.Vector3().setFromMatrixColumn(matrix, 2).normalize().negate();
  const distance = data.distance > 0 ? data.distance : Math.max(.1, -position.dot(forward));
  const target = position.clone().addScaledVector(forward, distance);
  const near = distance * .0001, far = distance * 1000;
  const fov = THREE.MathUtils.radToDeg(2 * Math.atan(height / (2 * fy)));
  const camera = new THREE.PerspectiveCamera(fov, width / height, near, far);
  camera.position.copy(position);
  camera.up.copy(up);
  camera.lookAt(target);

  // Off-axis frustum preserves both focal lengths and the calibrated principal point.
  camera.projectionMatrix.makePerspective(
    -near * cx / fx, near * (width - cx) / fx,
    near * cy / fy, -near * (height - cy) / fy, near, far
  );
  camera.projectionMatrixInverse.copy(camera.projectionMatrix).invert();
  return {width, height, position, up, target, distance, camera};
}

export class OrbitViewer {
  constructor(host) {
    this.host = host;
    this.sequence = 0;
    this.active = null;
  }

  async load(modelUrl, cameraOrUrl, {degree = 0} = {}) {
    const sequence = ++this.sequence;
    await this.release();
    const data = await readCamera(cameraOrUrl);
    if (sequence !== this.sequence) return;
    const setup = cameraSetup(data);
    const renderer = new THREE.WebGLRenderer({alpha: false, antialias: false});
    renderer.setClearColor(0x000000, 1);
    const mount = document.createElement('div');
    Object.assign(mount.style, {position: 'absolute', left: '50%', top: '50%', transform: 'translate(-50%, -50%)'});
    mount.append(renderer.domElement);
    this.host.append(mount);
    const canvas = renderer.domElement;
    canvas.style.display = 'block';
    canvas.setAttribute('aria-label', '三维高斯模型，拖动旋转，滚轮缩放');
    canvas.dataset.frame = data.frame ?? data.file_path ?? '';
    const controls = new OrbitControls(setup.camera, canvas);
    controls.minDistance = setup.distance * .015;
    controls.maxDistance = setup.distance * 25;
    controls.rotateSpeed = .65;
    controls.target.copy(setup.target);
    controls.update();
    let viewer;
    const resize = () => {
      const scale = Math.min(this.host.clientWidth / setup.width, this.host.clientHeight / setup.height);
      const width = Math.max(1, Math.round(scale * setup.width));
      const height = Math.max(1, Math.round(scale * setup.height));
      mount.style.width = width + 'px';
      mount.style.height = height + 'px';
      renderer.setSize(width, height);
      viewer?.forceRenderNextFrame();
    };
    resize();
    const observer = new ResizeObserver(resize);
    observer.observe(this.host);
    const active = {setup, renderer, controls, observer, mount};
    this.active = active;
    try {
      viewer = new Viewer({
        camera: setup.camera, rootElement: mount, renderer, useBuiltInControls: false,
        ignoreDevicePixelRatio: true, sharedMemoryForWorkers: false, enableSIMDInSort: false,
        sphericalHarmonicsDegree: degree, integerBasedSort: false,
        sceneRevealMode: SceneRevealMode.Instant, renderMode: RenderMode.OnChange
      });
      active.viewer = viewer;
      active.loading = viewer.addSplatScene(modelUrl, {format: SceneFormat.Ply, showLoadingUI: false});
      await active.loading;
      if (sequence !== this.sequence) return;
      viewer.start();
      canvas.dataset.loaded = 'true';
    } catch (error) {
      if (sequence !== this.sequence) return;
      await this.release();
      throw error;
    }
  }

  reset() {
    if (!this.active) return;
    const {setup, controls, viewer} = this.active;
    setup.camera.position.copy(setup.position);
    setup.camera.up.copy(setup.up);
    controls.target.copy(setup.target);
    controls.update();
    viewer?.forceRenderNextFrame();
  }

  async release() {
    const active = this.active;
    if (!active) return;
    this.active = null;
    active.observer.disconnect();
    active.controls.dispose();
    active.mount.remove();
    // Drain an in-flight loader before freeing the worker, scene and GL context.
    try {
      if (active.loading) await Promise.resolve(active.loading).catch(() => {});
      await active.viewer?.dispose();
    } finally {
      active.renderer.dispose();
      active.renderer.forceContextLoss();
    }
  }

  dispose() {
    ++this.sequence;
    return this.release();
  }
}
