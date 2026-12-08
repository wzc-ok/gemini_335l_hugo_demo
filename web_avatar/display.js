// Full-screen display: live camera overlay on the left, Hugo artwork on the right.
import {FaceTurnController} from './face_turn.js';
const camera = document.getElementById('camera');
const cameraCtx = camera.getContext('2d');
const hugo = document.getElementById('hugo');
const hugoCtx = hugo.getContext('2d');
const poseImages = new Map();
const turnController = new FaceTurnController();
let cameraFrame = null;
let lastCameraAt = 0;
let lastStateAt = 0;
let lastFrameId = -1;
let currentPose = 'idle';
let currentAction = 'idle';
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
let nextBlinkAt = performance.now() + 2500;
let blinkUntil = 0;

function loadPose(name) {
  if (!/^[a-z0-9_]+$/.test(name) || poseImages.has(name)) return;
  const image = new Image();
  poseImages.set(name, image);
  image.src = `/poses/${name}.png`;
}
loadPose('idle');
loadPose('blink');
loadPose('face_turn_screen_left');
loadPose('face_turn_screen_right');

function facePose(pose, now) {
  if (reducedMotion) return pose;
  if (now >= nextBlinkAt) {
    blinkUntil = now + 120;
    nextBlinkAt = now + 3500 + Math.random() * 2500;
  }
  return now < blinkUntil ? (pose === 'idle' ? 'blink' : `${pose}_blink`) : pose;
}

function sizeCanvas(canvas) {
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.round(canvas.clientWidth * ratio));
  const height = Math.max(1, Math.round(canvas.clientHeight * ratio));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  return [width, height];
}

function drawContained(ctx, image, width, height, fill = 1) {
  const scale = Math.min(width * fill / image.width, height * fill / image.height);
  const imageWidth = image.width * scale;
  const imageHeight = image.height * scale;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(image, (width - imageWidth) / 2, (height - imageHeight) / 2,
    imageWidth, imageHeight);
}

async function pollState() {
  try {
    const response = await fetch('/state', {cache: 'no-store'});
    if (response.ok) {
      const state = await response.json();
      if (state.frame_id !== lastFrameId) {
        lastFrameId = state.frame_id;
        turnController.update(state.face, performance.now());
        currentPose = /^[a-z0-9_]+$/.test(state.avatar_pose) ? state.avatar_pose : 'idle';
        currentAction = state.avatar_action || 'idle';
        loadPose(currentPose);
        if (currentPose !== 'idle') loadPose(`${currentPose}_blink`);
        lastStateAt = performance.now();
      }
    }
  } catch (_) { /* The artwork returns to idle when state becomes stale. */ }
  setTimeout(pollState, 33);
}

async function pollCamera() {
  try {
    const response = await fetch('/frame.jpg', {cache: 'no-store'});
    if (response.ok) {
      const next = await createImageBitmap(await response.blob());
      if (cameraFrame) cameraFrame.close();
      cameraFrame = next;
      lastCameraAt = performance.now();
    }
  } catch (_) { /* A disconnected camera leaves the left panel blank. */ }
  setTimeout(pollCamera, 33);
}

function animate(now) {
  const [cameraWidth, cameraHeight] = sizeCanvas(camera);
  cameraCtx.clearRect(0, 0, cameraWidth, cameraHeight);
  if (cameraFrame && now - lastCameraAt < 1000 && now - lastStateAt < 1000) {
    drawContained(cameraCtx, cameraFrame, cameraWidth, cameraHeight);
  }

  const [hugoWidth, hugoHeight] = sizeCanvas(hugo);
  hugoCtx.clearRect(0, 0, hugoWidth, hugoHeight);
  const pose = now - lastStateAt < 500 ? currentPose : 'idle';
  const action = now - lastStateAt < 500 ? currentAction : 'idle';
  const direction = turnController.current(now);
  const blinkPose = facePose(pose, now);
  const image = poseImages.get(direction === 'front' ? blinkPose : pose);
  const base = poseImages.get(pose);
  const artwork = image?.complete && image.naturalWidth ? image :
    base?.complete && base.naturalWidth ? base : poseImages.get('idle');
  if (artwork?.complete && artwork.naturalWidth) {
    const scale = Math.min(hugoWidth * .92 / artwork.width, hugoHeight * .96 / artwork.height);
    const width = artwork.width * scale;
    const height = artwork.height * scale;
    const bounce = action === 'celebrating' ? -Math.abs(Math.sin(now * .007)) * 7 : 0;
    hugoCtx.imageSmoothingEnabled = true;
    hugoCtx.imageSmoothingQuality = 'high';
    hugoCtx.drawImage(artwork, (hugoWidth - width) / 2,
      (hugoHeight - height) / 2 + bounce, width, height);
    const turn = poseImages.get(`face_turn_screen_${direction}`);
    if (direction !== 'front' && turn?.complete && turn.naturalWidth) {
      hugoCtx.drawImage(turn, (hugoWidth - width) / 2,
        (hugoHeight - height) / 2 + bounce, width, height);
    }
  }
  requestAnimationFrame(animate);
}

pollState();
pollCamera();
requestAnimationFrame(animate);
