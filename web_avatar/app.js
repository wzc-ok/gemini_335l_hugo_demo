// Authored full-character poses carry gesture intent; a small face overlay carries head turns.
import {FaceTurnController} from './face_turn.js';
const view = document.getElementById('hugo');
const ctx = view.getContext('2d');
const cameraCanvas = document.getElementById('camera');
const cameraCtx = cameraCanvas.getContext('2d');
const status = document.getElementById('status');
const telemetry = document.getElementById('telemetry');
const diagnostics = document.getElementById('diagnostics');
const raiseNames = ['idle', 'raise_early', 'raise_low', 'raise_low_mid', 'raise_mid', 'raise_mid_high', 'wave_center'];
const poseImages = new Map();
const turnImages = new Map();
const turnController = new FaceTurnController();
const singleArmNames = raiseNames.slice(1).concat(['wave_in', 'wave_out']);
const poseFiles = new Set(raiseNames.concat(singleArmNames.map(name => `${name}_left`), [
  'wave_in', 'wave_out', 'celebrate_low', 'celebrate_mid', 'celebrate_hold',
  'celebrate_low_left', 'celebrate_mid_left', 'present_right', 'present_left',
  'thumbs_up_right', 'thumbs_up_left', 'ok_right', 'ok_left',
  'ok_both', 'thumbs_up_both', 'ok_right_thumbs_up_left', 'thumbs_up_right_ok_left',
  'peace_right', 'peace_left', 'peace_both', 'peace_right_ok_left',
  'ok_right_peace_left', 'peace_right_thumbs_up_left', 'thumbs_up_right_peace_left',
]));
const imageFiles = new Set([...poseFiles, 'blink',
  ...[...poseFiles].filter(name => name !== 'idle').map(name => `${name}_blink`),
]);
for (const name of imageFiles) {
  const img = new Image();
  img.src = `/poses/${name}.png`;
  img.onload = () => poseImages.set(name, img);
}
for (const direction of ['left', 'right']) {
  const img = new Image();
  img.src = `/poses/face_turn_screen_${direction}.png`;
  img.onload = () => turnImages.set(direction, img);
}

let frameId = -1, lastReceived = 0, currentPose = 'idle', currentAction = 'idle';
let cameraStatus = 'stopped', cameraError = '';
const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
let nextBlinkAt = performance.now() + 2500;
let blinkUntil = 0;
let demoStart = Number.NEGATIVE_INFINITY;
let extraStart = Number.NEGATIVE_INFINITY, extraSteps = [];
const demoRaise = raiseNames.slice(1);
const demoWave = ['wave_center', 'wave_in', 'wave_center', 'wave_out'];
function demoPose(now) {
  const elapsed = (now - demoStart) / 1000;
  if (elapsed < 0 || elapsed >= 4.2) return null;
  if (elapsed < .48) return {pose: demoRaise[Math.min(5, Math.floor(elapsed / .08))], action: 'preview'};
  if (elapsed < 1.6) return {pose: demoWave[Math.floor((elapsed - .48) / .12) % demoWave.length], action: 'preview'};
  if (elapsed < 1.72) return {pose: 'celebrate_low', action: 'celebrating'};
  if (elapsed < 1.84) return {pose: 'celebrate_mid', action: 'celebrating'};
  if (elapsed < 2.5) return {pose: 'celebrate_hold', action: 'celebrating'};
  if (elapsed < 2.62) return {pose: 'celebrate_mid', action: 'preview'};
  if (elapsed < 2.74) return {pose: 'celebrate_low', action: 'preview'};
  const lower = Math.floor((elapsed - 2.74) / .08);
  return {pose: raiseNames[Math.max(0, 6 - lower)], action: 'preview'};
}
function extraPose(now) {
  let elapsed = (now - extraStart) / 1000;
  if (elapsed < 0) return null;
  for (const [pose, duration] of extraSteps) {
    if (elapsed < duration) return {pose, action: 'preview'};
    elapsed -= duration;
  }
  return null;
}
function startExtra(steps) {
  demoStart = Number.NEGATIVE_INFINITY;
  extraSteps = steps;
  extraStart = performance.now();
}
function drawArtwork(name, now, action) {
  const width = view.clientWidth, height = view.clientHeight;
  if (!width || !height) return;
  const ratio = Math.min(devicePixelRatio || 1, 2);
  const pixelWidth = Math.round(width * ratio), pixelHeight = Math.round(height * ratio);
  if (view.width !== pixelWidth || view.height !== pixelHeight) {
    view.width = pixelWidth; view.height = pixelHeight;
  }
  ctx.clearRect(0, 0, pixelWidth, pixelHeight);
  if (!reducedMotion && now >= nextBlinkAt) {
    blinkUntil = now + 120;
    nextBlinkAt = now + 3500 + Math.random() * 2500;
  }
  const direction = turnController.current(now);
  const displayedName = direction === 'front' && !reducedMotion && now < blinkUntil ?
    (name === 'idle' ? 'blink' : `${name}_blink`) : name;
  const image = poseImages.get(displayedName) || poseImages.get(name) || poseImages.get('idle');
  if (!image) return;
  const scale = Math.min(pixelWidth * .92 / image.width, pixelHeight * .96 / image.height);
  const imageWidth = image.width * scale, imageHeight = image.height * scale;
  const bounce = action === 'celebrating' ? -Math.abs(Math.sin(now * .007)) * 7 * ratio : 0;
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(image, (pixelWidth - imageWidth) / 2, (pixelHeight - imageHeight) / 2 + bounce, imageWidth, imageHeight);
  const turn = turnImages.get(direction);
  if (turn) {
    ctx.drawImage(turn, (pixelWidth - imageWidth) / 2, (pixelHeight - imageHeight) / 2 + bounce,
      imageWidth, imageHeight);
  }
}

function updateTargets(data) {
  cameraStatus = data.camera_status || 'stopped';
  cameraError = data.camera_error || '';
  if (data.frame_id === frameId) return;
  frameId = data.frame_id;
  lastReceived = performance.now();
  turnController.update(data.face, lastReceived);
  currentPose = poseFiles.has(data.avatar_pose) ? data.avatar_pose : 'idle';
  currentAction = data.avatar_action || 'idle';
  const intent = data.avatar_intent;
  const rightHand = intent?.right_peace ? '剪刀手' : intent?.right_ok ? 'OK' : intent?.right_thumbs_up ? '点赞' : null;
  const leftHand = intent?.left_peace ? '剪刀手' : intent?.left_ok ? 'OK' : intent?.left_thumbs_up ? '点赞' : null;
  const intentLabel = !intent ? '未启用' : !intent.present ? '未识别到人物' :
    rightHand && leftHand ? `右手${rightHand}、左手${leftHand}` :
    intent.both_raised ? '双手举起' : intent.right_waving ? '右手挥动' :
    intent.left_waving ? '左手挥动' : intent.right_peace ? '右手剪刀手' :
    intent.left_peace ? '左手剪刀手' : intent.right_ok ? '右手 OK' :
    intent.left_ok ? '左手 OK' : intent.right_thumbs_up ? '右手点赞' :
    intent.left_thumbs_up ? '左手点赞' : intent.right_presenting ? '右手展示' :
    intent.left_presenting ? '左手展示' : intent.right_raised ? '右手举起' :
    intent.left_raised ? '左手举起' : '人物在画面内';
  const labels = {idle: '待机', greeting: '欢迎', raising: '抬手', holding: '举手保持', waving: '挥手', presenting: '展示', thumbs_up: '点赞', ok: 'OK 手势', peace: '剪刀手', dual_hand: '双手手势', lowering: '收手', celebrating: '庆祝', preview: '预览'};
  status.textContent = `Hugo：${labels[currentAction] || '待机'}`;
  const timing = data.timing_ms;
  const timingLabel = timing && Number.isFinite(timing.capture_to_publish) ?
    ` · 采集线程到发布 ${Math.round(timing.capture_to_publish)} ms` : '';
  const faceLabel = Number.isFinite(data.face?.yaw) ?
    ` · 面部 ${Math.round(data.face.yaw)}° · 转头 ${turnController.direction}` : '';
  telemetry.textContent = `输入帧 #${frameId} · 识别 ${intentLabel} · Hugo ${labels[currentAction] || '待机'} · 姿势 ${currentPose}${faceLabel}${timingLabel}`;
  const debug = data.avatar_debug;
  if (!debug) {
    diagnostics.textContent = '识别依据尚未到达';
    return;
  }
  const framingLow = debug.shoulders_valid && !debug.wrist_or_hip_visible;
  if (!intent?.present && framingLow) status.textContent = '请后退或下调摄像头，让双手入镜';
  const bodyLabel = !debug.body_valid ?
    (framingLow ? '双肩可见，但手腕和髋部未入镜' :
     intent?.present ? '骨架暂时丢失，短暂保持状态' : '等待双肩及手腕或髋部') :
    debug.present_pending ? '正在确认人物' : '人物骨架有效';
  function armLabel(label, side, waving, presenting, thumbsUp, ok, peace) {
    if (!side?.wrist_valid) return `${label}腕未检出`;
    const confidence = Number(side.wrist_confidence || 0).toFixed(2);
    const phase = waving ? '挥手中' : peace ? '剪刀手中' :
      side.peace_pending ? `剪刀手确认中（${side.peace_samples} 帧）` :
      side.peace_raw && !side.gesture_height_allowed ? '剪刀手已识别，手腕低于有效区域' :
      ok ? 'OK 手势中' :
      side.ok_pending ? `OK 手势确认中（${side.ok_samples} 帧）` :
      side.ok_raw && !side.gesture_height_allowed ? 'OK 手势已识别，手腕低于有效区域' :
      thumbsUp ? '点赞中' :
      side.thumbs_pending ? `点赞确认中（${side.thumbs_samples} 帧）` :
      side.thumbs_raw && !side.gesture_height_allowed ? '点赞手势已识别，手腕低于有效区域' :
      side.peace_checks?.index_extended && side.peace_checks?.middle_extended &&
      side.peace_checks?.v_spread && (!side.peace_checks?.ring_folded || !side.peace_checks?.pinky_folded) ?
        '两指已分开，请收起无名指和小指' :
      presenting ? '展示中' :
      side.presenting_pending || side.raw_presenting ? '展示姿势确认中' :
      side.raised_stable ?
      '已举起，等待左右往返' :
      side.raised_pending || side.raw_raised ? '举起确认中' : '未举起';
    return `${label}腕 ${confidence} · ${phase}`;
  }
  diagnostics.textContent = `${bodyLabel} · ${armLabel('右', debug.right, intent?.right_waving, intent?.right_presenting, intent?.right_thumbs_up, intent?.right_ok, intent?.right_peace)} · ${armLabel('左', debug.left, intent?.left_waving, intent?.left_presenting, intent?.left_thumbs_up, intent?.left_ok, intent?.left_peace)}`;
}
async function pollState() {
  try {
    const response = await fetch('/state', {cache: 'no-store'});
    if (response.ok) updateTargets(await response.json());
  } catch (_) { status.textContent = '摄像头连接已断开'; }
  setTimeout(pollState, 32);
}
async function pollFrame() {
  try {
    const response = await fetch('/frame.jpg', {cache: 'no-store'});
    if (response.ok) {
      const bitmap = await createImageBitmap(await response.blob());
      cameraCtx.drawImage(bitmap, 0, 0, cameraCanvas.width, cameraCanvas.height);
      bitmap.close();
    }
  } catch (_) { /* Camera can still be starting. */ }
  setTimeout(pollFrame, 33);
}
document.getElementById('demo').addEventListener('click', () => {
  extraStart = Number.NEGATIVE_INFINITY;
  demoStart = performance.now();
});
for (const side of ['right', 'left']) {
  const suffix = side === 'left' ? '_left' : '';
  document.getElementById(`present-${side}`).addEventListener('click', () => startExtra([
    ['idle', .12], [`raise_early${suffix}`, .12], [`raise_low${suffix}`, .12],
    [`present_${side}`, .85], [`raise_low${suffix}`, .12],
    [`raise_early${suffix}`, .12], ['idle', .15],
  ]));
  document.getElementById(`thumbs-${side}`).addEventListener('click', () => startExtra([
    ['idle', .12], [`raise_early${suffix}`, .12], [`raise_low${suffix}`, .12],
    [`thumbs_up_${side}`, .85], [`raise_low${suffix}`, .12],
    [`raise_early${suffix}`, .12], ['idle', .15],
  ]));
  document.getElementById(`ok-${side}`).addEventListener('click', () => startExtra([
    ['idle', .12], [`raise_early${suffix}`, .12], [`raise_low${suffix}`, .12],
    [`ok_${side}`, .85], [`raise_low${suffix}`, .12],
    [`raise_early${suffix}`, .12], ['idle', .15],
  ]));
  document.getElementById(`peace-${side}`).addEventListener('click', () => startExtra([
    ['idle', .12], [`raise_early${suffix}`, .12], [`raise_low${suffix}`, .12],
    [`peace_${side}`, .85], [`raise_low${suffix}`, .12],
    [`raise_early${suffix}`, .12], ['idle', .15],
  ]));
}
for (const [button, pose] of [
  ['ok-both', 'ok_both'], ['thumbs-both', 'thumbs_up_both'],
  ['ok-right-thumbs-left', 'ok_right_thumbs_up_left'],
  ['thumbs-right-ok-left', 'thumbs_up_right_ok_left'],
]) {
  document.getElementById(button).addEventListener('click', () => startExtra([
    ['idle', .12], [pose, 1.1], ['idle', .15],
  ]));
}
document.getElementById('peace-both').addEventListener('click', () => startExtra([
  ['idle', .12], ['peace_both', 1.1], ['idle', .15],
]));
document.getElementById('celebrate-left').addEventListener('click', () => startExtra([
  ['idle', .1], ['raise_early_left', .08], ['raise_low_left', .08],
  ['raise_low_mid_left', .08], ['raise_mid_left', .08],
  ['raise_mid_high_left', .08], ['wave_center_left', .18],
  ['celebrate_low_left', .12], ['celebrate_mid_left', .12],
  ['celebrate_hold', .65], ['celebrate_mid_left', .12],
  ['celebrate_low_left', .12], ['wave_center_left', .16],
  ['raise_mid_high_left', .08], ['raise_mid_left', .08],
  ['raise_low_mid_left', .08], ['raise_low_left', .08],
  ['raise_early_left', .08], ['idle', .15],
]));
if (new URLSearchParams(location.search).has('demo')) {
  demoStart = performance.now();
}
function animate(now) {
  const demo = demoPose(now) || extraPose(now);
  let pose = demo?.pose;
  let action = demo?.action || currentAction;
  if (!demo) {
    if (now - lastReceived > 500) {
      pose = 'idle';
      action = 'idle';
    } else {
      pose = currentPose;
    }
    if (now - lastReceived > 1200) {
      if (cameraStatus === 'reconnecting') {
        status.textContent = '摄像头正在重新连接';
        telemetry.textContent = cameraError;
      } else if (cameraStatus === 'connecting') {
        status.textContent = '正在等待摄像头画面';
      } else {
        status.textContent = '等待摄像头或人物…';
      }
    }
  }
  drawArtwork(pose, now, action);
  requestAnimationFrame(animate);
}
pollState(); pollFrame(); requestAnimationFrame(animate);
