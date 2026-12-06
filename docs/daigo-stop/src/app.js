import {
  DIVE_STYLES, HOLD_TAUNTS, calculateArtScore,
  pickDiveStyle, scoreStop
} from './engine.js?v=score-taunt-8';
import { loadBest, saveBest } from './storage.js?v=score-taunt-8';
import { getStage, STAGE_ALERT_LINES, STAGE_DIALOGUES } from './stages.js?v=score-taunt-8';

const canvas = document.querySelector('#game-canvas');
const ctx = canvas.getContext('2d');
const frame = document.querySelector('.game-frame');
const overlay = document.querySelector('#overlay');
const titleCard = document.querySelector('#title-card');
const resultCard = document.querySelector('#result-card');
const ceremonyCard = document.querySelector('#ceremony-card');
const startButton = document.querySelector('#start-button');
const tauntButton = document.querySelector('#taunt-button');
const tapHint = document.querySelector('#tap-hint');
const phaseLabel = document.querySelector('#phase-label');
const bestLabel = document.querySelector('#best-score');
const soundToggle = document.querySelector('#sound-toggle');
const skipButton = document.querySelector('#animation-skip');
const titleReturnButton = document.querySelector('#title-return-button');
const stageNumber = document.querySelector('#stage-number');
const stageName = document.querySelector('#stage-name');
const stageOptions = document.querySelectorAll('.stage-option');
const diveQuickTime = document.querySelector('#dive-quicktime');
const diveQuickTimeTimer = document.querySelector('#dive-quicktime-timer');
const diveQuickTimeHits = document.querySelector('#dive-quicktime-hits');
const diveQuickTimeButtons = [...document.querySelectorAll('[data-dive-button]')];

const GAME = Object.freeze({ width: 960, speed: 142, safeTime: 19, minTime: 17 });
const state = {
  mode: 'title', lastFrame: 0, elapsed: 0, walkElapsed: 0, duration: 19, conversation: [],
  conversationIndex: -1, nextLineAt: 0, currentLine: null, taunts: 0,
  tauntHoldActive: false, tauntQualifiedSeconds: 0, tauntLine: null, nextTauntLineAt: 0,
  stopRemaining: 0, divePresses: 0, diveQuickTimeActive: false,
  diveQuickTimeEndsAt: 0, diveLitButton: -1,
  diveStyle: 0, special: false, best: loadBest(), resultScore: 0,
  alertIndex: -1, nextAlertAt: 0, audio: null, soundOn: false,
  stageId: 'dike', stageQuality: 0, stageAssessment: '', gullCount: 0
};
bestLabel.textContent = state.best.toLocaleString('ja-JP');

function updateStageHeader() {
  const stage = getStage(state.stageId);
  stageNumber.textContent = `STAGE ${stage.number}`;
  stageName.textContent = stage.name;
  canvas.setAttribute('aria-label', `${stage.name}ステージ。画面を押すとペン太を止めます。`);
}

function dimensions() {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const width = Math.max(1, Math.round(rect.width * dpr));
  const height = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  ctx.setTransform(width / GAME.width, 0, 0, width / GAME.width, 0, 0);
  return { width: GAME.width, height: height * GAME.width / width };
}

function playTone(frequency, duration = 0.13, type = 'square', volume = 0.035) {
  if (!state.soundOn) return;
  try {
    state.audio ??= new AudioContext();
    if (state.audio.state === 'suspended') void state.audio.resume();
    const oscillator = state.audio.createOscillator();
    const gain = state.audio.createGain();
    oscillator.type = type;
    oscillator.frequency.setValueAtTime(frequency, state.audio.currentTime);
    gain.gain.setValueAtTime(volume, state.audio.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, state.audio.currentTime + duration);
    oscillator.connect(gain).connect(state.audio.destination);
    oscillator.start();
    oscillator.stop(state.audio.currentTime + duration);
  } catch (error) {
    console.warn('効果音を再生できませんでした。', error);
    state.soundOn = false;
    soundToggle.textContent = 'OFF';
    soundToggle.setAttribute('aria-pressed', 'false');
  }
}

function startGame(stageId = state.stageId) {
  state.stageId = getStage(stageId).id;
  updateStageHeader();
  state.mode = 'playing';
  state.elapsed = 0;
  state.walkElapsed = 0;
  state.duration = GAME.minTime + Math.random() * (GAME.safeTime - GAME.minTime);
  const conversations = STAGE_DIALOGUES[state.stageId];
  state.conversation = conversations[Math.floor(Math.random() * conversations.length)];
  state.conversationIndex = -1;
  state.nextLineAt = 0.35;
  state.currentLine = null;
  state.taunts = 0;
  state.tauntHoldActive = false;
  state.tauntQualifiedSeconds = 0;
  state.tauntLine = null;
  state.nextTauntLineAt = 0;
  state.stopRemaining = 0;
  state.divePresses = 0;
  finishDiveQuickTime();
  tauntButton.classList.remove('is-pressed');
  tauntButton.querySelector('span').textContent = '長押し';
  state.diveStyle = pickDiveStyle();
  state.special = false;
  state.stageQuality = 0;
  state.stageAssessment = '';
  state.gullCount = 0;
  state.artResult = null;
  state.warningPlayed = false;
  state.alertIndex = -1;
  state.nextAlertAt = 0;
  titleCard.classList.add('hidden');
  resultCard.classList.add('hidden');
  ceremonyCard.classList.add('hidden');
  tapHint.classList.add('hidden');
  skipButton.classList.add('hidden');
  titleReturnButton.classList.remove('hidden');
  tauntButton.classList.remove('hidden');
  overlay.classList.add('hidden');
  phaseLabel.textContent = 'ロケ中';
  state.lastFrame = performance.now();
  playTone(620, 0.09);
}

function showResult(score, grade, remaining, isDive = false) {
  stopTaunting();
  finishDiveQuickTime();
  state.resultScore = score;
  state.mode = 'result';
  tapHint.classList.add('hidden');
  titleReturnButton.classList.add('hidden');
  tauntButton.classList.add('hidden');
  const best = Math.max(state.best, score);
  if (best !== state.best) {
    state.best = best;
    saveBest(best);
    bestLabel.textContent = best.toLocaleString('ja-JP');
  }
  phaseLabel.textContent = isDive ? '審査待ち' : 'ロケ終了';
  resultCard.innerHTML = `
    <p class="result-kicker">${isDive ? 'まさかの展開' : 'STOP RESULT'}</p>
    <h2>${isDive ? '失敗……？' : grade}</h2>
    <div class="result-score">${score.toLocaleString('ja-JP')}<small>点</small></div>
    <p class="result-note">${isDive ? 'ペン太、画面の向こうへ。' : grade}</p>
    ${state.stageAssessment ? `<p class="stage-assessment">${state.stageAssessment}</p>` : ''}
    <div class="result-meta">
      <span>${isDive ? '飛び込み' : '残り時間'}<b>${isDive ? '—' : `${Math.max(remaining, 0).toFixed(2)}秒`}</b></span>
      <span>ベスト<b>${state.best.toLocaleString('ja-JP')}点</b></span>
    </div>
    <div class="result-actions">
      <button class="primary-button" id="retry-button">もう一度ロケ <span>↻</span></button>
      <button class="secondary-button" id="result-title-button">タイトルへ</button>
    </div>`;
  overlay.classList.remove('hidden');
  resultCard.classList.remove('hidden');
  document.querySelector('#retry-button').addEventListener('click', () => startGame());
  document.querySelector('#result-title-button').addEventListener('click', returnToTitle);
}

function returnToTitle() {
  stopTaunting();
  finishDiveQuickTime();
  state.mode = 'title';
  state.elapsed = 0;
  state.walkElapsed = 0;
  state.currentLine = null;
  state.tauntLine = null;
  state.artResult = null;
  state.pendingResult = null;
  state.stopRemaining = 0;
  titleCard.classList.remove('hidden');
  resultCard.classList.add('hidden');
  ceremonyCard.classList.add('hidden');
  overlay.classList.remove('hidden');
  tapHint.classList.add('hidden');
  skipButton.classList.add('hidden');
  titleReturnButton.classList.add('hidden');
  tauntButton.classList.remove('hidden');
  phaseLabel.textContent = 'ロケ準備中';
  state.lastFrame = performance.now();
}

function stopDaigo() {
  if (state.mode !== 'playing') return;
  const remaining = state.duration - state.walkElapsed;
  if (remaining <= 0) return;
  stopTaunting();
  const result = scoreStop(remaining, state.tauntQualifiedSeconds);
  prepareStageAssessment();
  if (state.stageId === 'beach') {
    state.gullCount = 0;
    state.stageAssessment = `${getStage(state.stageId).assessment}：0羽（未救出）`;
  } else if (state.stageId === 'lighthouse') {
    state.stageAssessment = `${getStage(state.stageId).assessment}：未採点（ストップ成功）`;
  }
  state.stopRemaining = remaining;
  state.mode = 'stopping';
  phaseLabel.textContent = 'トキ助、確保！';
  tapHint.classList.add('hidden');
  playTone(remaining < 0.2 ? 880 : 540, 0.18);
  state.stopEnd = performance.now() + 1150;
  state.pendingResult = result;
}

function speakTaunt() {
  state.tauntLine = HOLD_TAUNTS[Math.floor(Math.random() * HOLD_TAUNTS.length)];
  state.taunts = Math.min(state.taunts + 1, 100);
  state.nextTauntLineAt = state.elapsed + 1.05;
  playTone(state.tauntLine[0] === 'ペリー' ? 740 : 520, 0.08);
}

function startTaunting() {
  if (state.mode !== 'playing' || state.tauntHoldActive
    || state.duration - state.walkElapsed <= 0.3) return;
  state.tauntHoldActive = true;
  tauntButton.classList.add('is-pressed');
  tauntButton.querySelector('span').textContent = '×2';
  speakTaunt();
}

function stopTaunting() {
  if (!state.tauntHoldActive) return;
  state.tauntHoldActive = false;
  state.tauntLine = null;
  tauntButton.classList.remove('is-pressed');
  tauntButton.querySelector('span').textContent = '長押し';
}

function startDiveQuickTime(now) {
  state.divePresses = 0;
  state.diveQuickTimeActive = true;
  state.diveQuickTimeEndsAt = now + 3500;
  state.diveLitButton = Math.floor(Math.random() * diveQuickTimeButtons.length);
  diveQuickTimeHits.textContent = '成功 0回';
  diveQuickTime.classList.remove('hidden');
  updateDiveQuickTime(now);
  updateDiveButtonLights();
}

function finishDiveQuickTime() {
  state.diveQuickTimeActive = false;
  state.diveLitButton = -1;
  diveQuickTime.classList.add('hidden');
  if (state.mode === 'diving') skipButton.classList.remove('hidden');
  diveQuickTimeButtons.forEach((button) => {
    button.classList.remove('is-lit', 'is-miss');
    button.setAttribute('aria-pressed', 'false');
  });
}

function updateDiveQuickTime(now) {
  if (!state.diveQuickTimeActive) return;
  const secondsLeft = Math.max(0, (state.diveQuickTimeEndsAt - now) / 1000);
  diveQuickTimeTimer.textContent = secondsLeft.toFixed(1);
}

function updateDiveButtonLights() {
  diveQuickTimeButtons.forEach((button, index) => {
    const lit = index === state.diveLitButton;
    button.classList.toggle('is-lit', lit);
    button.setAttribute('aria-pressed', String(lit));
  });
}

function pressDiveButton(index, event) {
  event.stopPropagation();
  if (!state.diveQuickTimeActive || state.mode !== 'diving'
    || performance.now() >= state.diveQuickTimeEndsAt) return;
  if (index !== state.diveLitButton) {
    const button = diveQuickTimeButtons[index];
    button.classList.add('is-miss');
    window.setTimeout(() => button.classList.remove('is-miss'), 180);
    playTone(180, 0.06);
    return;
  }
  state.divePresses += 1;
  diveQuickTimeHits.textContent = `成功 ${state.divePresses}回`;
  const next = Math.floor(Math.random() * (diveQuickTimeButtons.length - 1));
  state.diveLitButton = next >= index ? next + 1 : next;
  updateDiveButtonLights();
  playTone(520 + Math.min(state.divePresses, 12) * 25, 0.07, 'triangle');
}

function calculateCurrentArt() {
  const retortSync = state.currentLine?.[0] === 'トキ助';
  return calculateArtScore({
    conversationProgress: state.conversationIndex + 1,
    tauntCount: state.taunts,
    tauntSeconds: state.tauntQualifiedSeconds,
    retortSync,
    diveStyle: state.diveStyle,
    special: state.special,
    stageQuality: state.stageId === 'dike' ? null : state.stageQuality,
    divePresses: state.divePresses
  });
}

function endDive() {
  state.artResult ??= calculateCurrentArt();
  skipButton.classList.add('hidden');
  showResult(0, '落ちたがな！', 0, true);
  phaseLabel.textContent = '審査待ち';
  playTone(110, 0.5, 'triangle', 0.045);
  window.setTimeout(() => {
    if (state.mode !== 'result' || !state.artResult) return;
    resultCard.classList.add('hidden');
    ceremonyCard.innerHTML = `
      <p class="result-kicker">特別審査委員会</p>
      <h2>しかし……</h2>
      <p class="ceremony-subtitle">芸術点の審査を開始します</p>
      <div class="ceremony-actions">
        <button class="primary-button hidden" id="ceremony-retry">もう一度ロケ <span>↻</span></button>
        <button class="secondary-button" id="ceremony-title">タイトルへ</button>
      </div>
      ${state.stageAssessment ? `<p class="stage-assessment">${state.stageAssessment}</p>` : ''}
      <div class="award-list"></div>
      <div class="grand-line">0<small>点</small></div>
      <p class="highest-line hidden">止める必要があったのだろうか</p>
      `;
    ceremonyCard.classList.remove('hidden');
    ceremonyCard.querySelector('#ceremony-title').addEventListener('click', returnToTitle);
    const list = ceremonyCard.querySelector('.award-list');
    const total = ceremonyCard.querySelector('.grand-line');
    const rows = state.artResult.categories;
    let awardIndex = 0;
    const announce = () => {
      if (state.mode !== 'result' || ceremonyCard.classList.contains('hidden')) return;
      if (awardIndex < rows.length) {
        const row = rows[awardIndex++];
        const item = document.createElement('div');
        item.className = 'award-row';
        item.innerHTML = `<span>${row.label}</span><b>+${row.score.toLocaleString('ja-JP')}</b>`;
        list.append(item);
        const partial = rows.slice(0, awardIndex).reduce((sum, entry) => sum + entry.score, 0);
        total.innerHTML = `${partial.toLocaleString('ja-JP')}<small>点</small>`;
        playTone(320 + awardIndex * 50, 0.09, 'triangle');
        window.setTimeout(announce, 480);
      } else {
        state.resultScore = state.artResult.total;
        const best = Math.max(state.best, state.resultScore);
        if (best !== state.best) {
          state.best = best;
          saveBest(best);
          bestLabel.textContent = best.toLocaleString('ja-JP');
        }
        total.innerHTML = `${state.artResult.total.toLocaleString('ja-JP')}<small>点</small>`;
        ceremonyCard.querySelector('.highest-line').classList.toggle('hidden', !state.artResult.highest);
        const retryButton = ceremonyCard.querySelector('#ceremony-retry');
        retryButton.classList.remove('hidden');
        retryButton.addEventListener('click', () => startGame());
        playTone(880, 0.28, 'triangle', 0.05);
      }
    };
    announce();
  }, 1000);
}

function finishDive() {
  if (state.mode !== 'diving') return;
  finishDiveQuickTime();
  state.mode = 'scoring-art';
  endDive();
}

function drawBackground(w, h, time, progress) {
  const horizon = h * 0.49;
  const sky = ctx.createLinearGradient(0, 0, 0, horizon);
  sky.addColorStop(0, '#78cfe4');
  sky.addColorStop(1, '#d4f0e2');
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, horizon);
  ctx.fillStyle = '#fff3c6';
  ctx.beginPath();
  ctx.arc(w * 0.81, h * 0.18, h * 0.055, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = '#72c7d0';
  ctx.fillRect(0, horizon, w, h * 0.23);
  for (let row = 0; row < 8; row++) {
    const y = horizon + 9 + row * h * 0.027;
    ctx.fillStyle = row % 2 ? 'rgba(255,255,255,.55)' : 'rgba(33,130,157,.33)';
    ctx.fillRect(-((time * 44 + row * 37) % 116), y, w + 116, 2);
    for (let x = -50; x < w + 70; x += 116) {
      const waveX = x + ((time * 44 + row * 37) % 116);
      ctx.fillRect(waveX, y + 6, 40 + (row % 3) * 8, 2);
    }
  }
  ctx.fillStyle = '#598b7e';
  ctx.fillRect(0, horizon - 7, w, 9);
  ctx.fillStyle = '#e8b982';
  ctx.fillRect(0, h * 0.72, w, h * 0.28);
  ctx.fillStyle = '#c9a275';
  ctx.fillRect(0, h * 0.72, w, 8);
  ctx.fillStyle = '#f6d2a4';
  for (let x = 0; x < w; x += 32) ctx.fillRect(x, h * 0.74, 16, 2);
  const edgeX = w * 1.12 - progress * w * 0.37;
  ctx.fillStyle = '#72c7d0';
  ctx.fillRect(edgeX, h * 0.72, w - edgeX, h * 0.28);
  for (let row = 0; row < 6; row++) {
    const y = h * 0.74 + row * h * 0.045;
    ctx.fillStyle = row % 2 ? 'rgba(255,255,255,.48)' : 'rgba(33,130,157,.3)';
    for (let x = edgeX + ((time * 44 + row * 37) % 70); x < w + 60; x += 70) {
      ctx.fillRect(x, y, 34, 2);
    }
  }
  if (edgeX < w) {
    ctx.fillStyle = '#b48459';
    ctx.fillRect(edgeX - 5, h * 0.72, 5, h * 0.28);
    ctx.fillStyle = '#fff0cc';
    ctx.fillRect(edgeX - 7, h * 0.72, 11, 5);
    ctx.fillStyle = 'rgba(33, 54, 61, .2)';
    ctx.fillRect(edgeX + 1, h * 0.72, 4, h * 0.28);
  }

  const boatX = ((w + 130) - ((time * 24) % (w + 260)));
  drawBoat(boatX, horizon - 20);
  for (let i = 0; i < 3; i++) drawGull(((i * 320 + time * (14 + i * 4)) % (w + 60)) - 30, h * (0.18 + i * 0.07), time + i);
  drawDistantIsland(w, horizon);
}

function drawHarborBackground(w, h, time, progress) {
  const horizon = h * 0.43;
  const sky = ctx.createLinearGradient(0, 0, 0, horizon);
  sky.addColorStop(0, '#77c9dc');
  sky.addColorStop(1, '#e1eed1');
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, horizon);
  ctx.fillStyle = '#fff0bd';
  ctx.beginPath();
  ctx.arc(w * 0.84, h * 0.15, h * 0.05, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#419eaa';
  ctx.fillRect(0, horizon, w, h - horizon);
  for (let row = 0; row < 8; row++) {
    const y = horizon + 18 + row * 15;
    ctx.fillStyle = row % 2 ? 'rgba(255,255,255,.46)' : 'rgba(16,91,117,.3)';
    for (let x = -50; x < w + 70; x += 112) {
      ctx.fillRect(x + ((time * 22 + row * 18) % 112), y, 42, 2);
    }
  }
  drawDistantIsland(w, horizon + 10);
  const sway = Math.sin(time * 1.8) * 3;
  for (let i = 0; i < 3; i++) {
    const x = w * (0.08 + i * 0.28);
    const y = h * (0.53 + (i % 2) * 0.035) + sway;
    ctx.fillStyle = i % 2 ? '#f5e4bd' : '#f7f1df';
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x + 115, y);
    ctx.lineTo(x + 98, y + 22);
    ctx.lineTo(x + 14, y + 22);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = i % 2 ? '#c95848' : '#347a83';
    ctx.fillRect(x + 40, y - 14, 42, 14);
    ctx.fillStyle = '#fff8e6';
    ctx.fillRect(x + 48, y - 12, 12, 9);
    ctx.fillStyle = '#323d49';
    for (let fish = 0; fish < 3; fish++) {
      const fx = x + 24 + fish * 18;
      ctx.beginPath();
      ctx.ellipse(fx, y - 3 + Math.sin(time * 5 + fish) * 2, 6, 3, 0, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.fillStyle = '#9b7656';
  ctx.fillRect(0, h * 0.76, w, h * 0.24);
  ctx.fillStyle = '#d7b98b';
  ctx.fillRect(0, h * 0.75, w, 10);
  for (let x = 20; x < w; x += 55) {
    ctx.fillStyle = x % 2 ? '#e8d0a6' : '#806747';
    ctx.fillRect(x, h * 0.77, 3, h * 0.23);
  }
  ctx.strokeStyle = '#e5c27e';
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(w * 0.04, h * 0.88);
  ctx.bezierCurveTo(w * 0.22, h * 0.84, w * 0.17, h * 0.95, w * 0.39, h * 0.91);
  ctx.stroke();
  for (let i = 0; i < 4; i++) {
    const x = 60 + i * 110;
    const y = h * 0.69 + (i % 2) * 9;
    ctx.fillStyle = '#f1ead7';
    ctx.fillRect(x, y, 39, 28);
    ctx.fillStyle = '#d8d2c2';
    ctx.fillRect(x + 3, y + 3, 33, 5);
    ctx.fillStyle = '#58616a';
    ctx.fillRect(x + 8, y + 14, 18, 5);
  }
  for (let i = 0; i < 3; i++) drawGull(((i * 350 + time * (18 + i * 4)) % (w + 60)) - 30, h * (0.17 + i * 0.07), time + i);
  if (progress > 0.45) {
    for (let i = 0; i < 5; i++) {
      const x = w * (0.62 + i * 0.06);
      const bounce = Math.max(0, Math.sin(time * 8 + i * 1.7)) * 18;
      ctx.fillStyle = '#f3d16f';
      ctx.beginPath();
      ctx.ellipse(x, h * 0.56 - sway - bounce, 9, 5, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(x + 7, h * 0.56 - sway - bounce);
      ctx.lineTo(x + 13, h * 0.56 - sway - bounce - 2);
      ctx.lineTo(x + 8, h * 0.56 - sway - bounce + 3);
      ctx.fill();
    }
  }
}

function drawBeachBackground(w, h, time, progress) {
  const horizon = h * 0.42;
  const sky = ctx.createLinearGradient(0, 0, 0, horizon);
  sky.addColorStop(0, '#78cde5');
  sky.addColorStop(1, '#e8f3d9');
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, horizon);
  ctx.fillStyle = '#fff0bf';
  ctx.beginPath();
  ctx.arc(w * 0.82, h * 0.16, h * 0.05, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#439fae';
  ctx.fillRect(0, horizon, w, h * 0.28);
  for (let row = 0; row < 7; row++) {
    const y = horizon + 15 + row * 18 + Math.sin(time * 1.4 + row) * 2;
    ctx.fillStyle = row % 2 ? 'rgba(255,255,255,.55)' : 'rgba(17,100,125,.3)';
    for (let x = -40; x < w + 50; x += 98) {
      ctx.fillRect(x + ((time * 30 + row * 22) % 98), y, 38, 2);
    }
  }
  const shore = h * 0.68 + Math.sin(time * 1.7) * 3;
  ctx.fillStyle = '#eccb93';
  ctx.fillRect(0, shore, w, h - shore);
  ctx.fillStyle = '#fff0c9';
  ctx.fillRect(0, shore, w, 7);
  ctx.fillStyle = '#d9b77f';
  for (let x = 12; x < w; x += 48) ctx.fillRect(x, h * 0.78 + (x % 3) * 5, 18, 2);
  for (let i = 0; i < 6; i++) {
    const x = 60 + i * 145;
    const y = h * (0.76 + (i % 3) * 0.055);
    if (i % 2) {
      ctx.fillStyle = '#fff1d2';
      ctx.beginPath();
      ctx.ellipse(x, y, 9, 5, -0.3, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = '#e6a783';
      ctx.beginPath();
      ctx.ellipse(x, y, 5, 3, -0.3, 0, Math.PI * 2);
      ctx.fill();
    } else {
      ctx.fillStyle = '#d77759';
      ctx.fillRect(x - 8, y, 16, 8);
      ctx.fillRect(x - 12, y - 3, 4, 4);
      ctx.fillRect(x + 8, y - 3, 4, 4);
    }
  }
  ctx.strokeStyle = '#795d44';
  ctx.lineWidth = 9;
  ctx.beginPath();
  ctx.moveTo(w * 0.12, h * 0.87);
  ctx.lineTo(w * 0.26, h * 0.82);
  ctx.lineTo(w * 0.34, h * 0.85);
  ctx.stroke();
  for (let i = 0; i < 4; i++) drawGull(((i * 280 + time * (12 + i * 3)) % (w + 60)) - 30, h * (0.2 + i * 0.06), time + i);
  const footprintCount = Math.min(20, Math.floor(progress * 25));
  ctx.fillStyle = 'rgba(141,105,66,.42)';
  for (let i = 0; i < footprintCount; i++) {
    const x = w * 0.23 + i * 11;
    const y = h * 0.79 + (i % 2) * 9;
    ctx.fillRect(x, y, 5, 3);
  }
}

function drawLighthouseBackground(w, h, time, progress) {
  const camera = progress * h * 0.18;
  const horizon = h * 0.48 - camera * 0.35;
  const sky = ctx.createLinearGradient(0, 0, 0, horizon);
  sky.addColorStop(0, '#68b8d5');
  sky.addColorStop(1, '#e9e9cf');
  ctx.fillStyle = sky;
  ctx.fillRect(0, 0, w, horizon);
  ctx.fillStyle = '#fff0bc';
  ctx.beginPath();
  ctx.arc(w * 0.18, h * 0.16, h * 0.05, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#397e9a';
  ctx.fillRect(0, horizon, w, h - horizon);
  for (let row = 0; row < 8; row++) {
    const y = horizon + row * 17;
    ctx.fillStyle = row % 2 ? 'rgba(255,255,255,.44)' : 'rgba(15,76,108,.3)';
    for (let x = -30; x < w + 40; x += 104) {
      ctx.fillRect(x + ((time * 19 + row * 15) % 104), y, 37, 2);
    }
  }
  const towerTop = h * 0.23 - camera;
  const towerBottom = h * 0.8 - camera;
  const towerX = w * 0.67;
  ctx.fillStyle = '#f5f0df';
  ctx.beginPath();
  ctx.moveTo(towerX - 56, towerBottom);
  ctx.lineTo(towerX - 37, towerTop + 35);
  ctx.lineTo(towerX + 37, towerTop + 35);
  ctx.lineTo(towerX + 56, towerBottom);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = '#d76658';
  for (let band = 0; band < 3; band++) {
    const y = towerTop + 105 + band * 105;
    ctx.fillRect(towerX - 47 + band * 4, y, 94 - band * 8, 15);
  }
  ctx.fillStyle = '#394852';
  ctx.fillRect(towerX - 43, towerTop + 25, 86, 13);
  ctx.fillStyle = '#f0d47a';
  ctx.fillRect(towerX - 25, towerTop + 1, 50, 25);
  ctx.fillStyle = 'rgba(255,248,184,.18)';
  ctx.save();
  ctx.translate(towerX, towerTop + 12);
  ctx.rotate(time * 0.75);
  ctx.beginPath();
  ctx.moveTo(0, 0);
  ctx.lineTo(w * 0.55, -34);
  ctx.lineTo(w * 0.55, 34);
  ctx.closePath();
  ctx.fill();
  ctx.restore();
  ctx.fillStyle = '#f9f0d8';
  for (let step = 0; step < 12; step++) {
    const x = w * 0.39 + step * 11;
    const y = towerBottom - step * 22;
    ctx.fillRect(x, y, 48, 4);
    ctx.fillRect(x + 42, y - 16, 4, 20);
  }
  ctx.fillStyle = '#b89c70';
  ctx.fillRect(0, h * 0.8, w, h * 0.2);
  for (let i = 0; i < 3; i++) drawGull(((i * 340 + time * (17 + i * 4)) % (w + 50)) - 25, h * (0.15 + i * 0.08), time + i);
}

function drawBoat(x, y) {
  ctx.fillStyle = '#fbf4df';
  ctx.fillRect(x, y, 42, 10);
  ctx.fillStyle = '#344b53';
  ctx.fillRect(x + 4, y + 10, 36, 5);
  ctx.fillStyle = '#ec6f52';
  ctx.fillRect(x + 17, y - 10, 12, 10);
  ctx.fillStyle = '#fff';
  ctx.fillRect(x + 22, y - 8, 3, 5);
}

function drawGull(x, y, time) {
  const wing = Math.sin(time * 7) * 3;
  ctx.fillStyle = '#fffdf0';
  ctx.fillRect(x, y, 13, 2);
  ctx.fillRect(x + 4, y - 3 - wing * 0.2, 2, 4);
  ctx.fillRect(x + 9, y - 2 + wing * 0.2, 2, 3);
}

function drawDistantIsland(w, horizon) {
  ctx.fillStyle = '#8bad9d';
  ctx.beginPath();
  ctx.moveTo(0, horizon - 4);
  ctx.lineTo(0, horizon - 25);
  ctx.lineTo(w * 0.12, horizon - 36);
  ctx.lineTo(w * 0.23, horizon - 12);
  ctx.lineTo(w * 0.34, horizon - 28);
  ctx.lineTo(w * 0.48, horizon - 5);
  ctx.fill();
}

function pixel(x, y, width, height, color) {
  ctx.fillStyle = color;
  ctx.fillRect(Math.round(x), Math.round(y), width, height);
}

const SPRITE_PIXEL_SIZE = 5;

function finePixel(x, y, width, height, color) {
  const snap = (value) => Math.round(value * 4) / 4;
  ctx.fillStyle = color;
  ctx.fillRect(snap(x), snap(y), snap(width), snap(height));
}

function drawFineBlock(x, y, width, height, palette) {
  const columns = Math.ceil(width / SPRITE_PIXEL_SIZE);
  const rows = Math.ceil(height / SPRITE_PIXEL_SIZE);
  const cellWidth = width / columns;
  const cellHeight = height / rows;
  for (let row = 0; row < rows; row++) {
    for (let column = 0; column < columns; column++) {
      const color = row === 0 ? palette[1]
        : row === rows - 1 || column === 0 ? palette[2]
          : palette[0];
      finePixel(x + column * cellWidth, y + row * cellHeight, cellWidth, cellHeight, color);
    }
  }
}

function drawFineOval(x, y, width, height, palette) {
  const columns = Math.ceil(width / SPRITE_PIXEL_SIZE);
  const rows = Math.ceil(height / SPRITE_PIXEL_SIZE);
  const cellWidth = width / columns;
  const cellHeight = height / rows;
  for (let row = 0; row < rows; row++) {
    const dy = (row + 0.5 - rows / 2) / (rows / 2);
    for (let column = 0; column < columns; column++) {
      const dx = (column + 0.5 - columns / 2) / (columns / 2);
      const radius = dx * dx + dy * dy;
      if (radius > 1.08) continue;
      const color = radius > 0.78 ? palette[3]
        : dy < -0.38 && dx < 0.2 ? palette[1]
          : dy > 0.48 ? palette[2]
            : palette[0];
      finePixel(x + column * cellWidth, y + row * cellHeight, cellWidth, cellHeight, color);
    }
  }
}

function drawCharacter(x, ground, kind, time, panic = 0, pose = 'walk', diveProgress = 0) {
  const phase = kind === 'penta' ? 0 : kind === 'tokisuke' ? 1 : 2;
  const step = pose === 'walk' ? Math.sin(time * (8 + panic * 9) + phase) : 0;
  const bob = pose === 'walk' ? Math.round(Math.sin(time * 8 + phase) * 2) : 0;
  const falling = pose === 'fall';
  const anchorY = ground - 29 + bob + (falling
    ? -Math.sin(diveProgress * Math.PI) * 38 + diveProgress ** 2 * 65
    : 0);
  const rotation = falling ? diveProgress * Math.PI * 2.5 : 0;
  const flightX = falling ? diveProgress * 260 : 0;
  const footLift = Math.round(step * 3);
  const p = (dx, dy, width, height, color) => pixel(dx, dy, width, height, color);

  ctx.fillStyle = 'rgba(25, 48, 57, .2)';
  ctx.beginPath();
  ctx.ellipse(x, ground - 1, 24, 4, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.save();
  ctx.translate(x + flightX, anchorY);
  ctx.rotate(rotation);

  if (kind === 'penta') {
    drawFineBlock(-14, 20 + Math.max(0, footLift), 12, 6, ['#f5ca58', '#ffe28a', '#d99d37']);
    drawFineBlock(3, 20 + Math.max(0, -footLift), 12, 6, ['#f5ca58', '#ffe28a', '#d99d37']);
    drawFineOval(-25, -5 + Math.round(step * 5), 10, 19, ['#34415f', '#566681', '#29344d', '#202c45']);
    drawFineOval(15, -5 - Math.round(step * 5), 10, 19, ['#34415f', '#566681', '#29344d', '#202c45']);
    drawFineOval(-19, -10, 38, 31, ['#34415f', '#566681', '#29344d', '#202c45']);
    drawFineOval(-15, -30, 30, 25, ['#34415f', '#566681', '#29344d', '#202c45']);
    drawFineOval(-13, -8, 26, 27, ['#fff8e9', '#fffdf5', '#eee8d8', '#e3ddcf']);
    drawFineOval(-14, -24, 28, 17, ['#fff8e9', '#fffdf5', '#eee8d8', '#e3ddcf']);
    p(-11, -18, 8, 11, '#1d2b49');
    p(3, -18, 8, 11, '#1d2b49');
    p(-9, -16, 3, 5, '#fff');
    p(5, -16, 3, 5, '#fff');
    p(-7, -13, 3, 4, '#6385c7');
    p(7, -13, 3, 4, '#6385c7');
    p(-2, -5, 7, 5, '#f5c64c');
    drawFineBlock(-21, -3, 42, 7, ['#65779d', '#8795b4', '#485878']);
    drawFineBlock(-3, 2, 9, 10, ['#65779d', '#8795b4', '#485878']);
    drawFineBlock(3, 8, 6, 5, ['#8292b5', '#a4b0ca', '#65779d']);
  } else if (kind === 'tokisuke') {
    const wingLift = Math.round(panic * 10);
    drawFineBlock(-13, 20 + Math.max(0, footLift), 11, 6, ['#f3bd51', '#ffe184', '#d99937']);
    drawFineBlock(3, 20 + Math.max(0, -footLift), 11, 6, ['#f3bd51', '#ffe184', '#d99937']);
    drawFineOval(-23, -5 - wingLift + Math.round(step * 5), 10, 17, ['#fff8ed', '#fffdf7', '#eee7db', '#ded8cf']);
    drawFineOval(14, -5 - wingLift - Math.round(step * 5), 10, 17, ['#fff8ed', '#fffdf7', '#eee7db', '#ded8cf']);
    drawFineOval(-18, -13, 36, 34, ['#fff8ed', '#fffdf7', '#eee7db', '#ded8cf']);
    drawFineOval(-16, -25, 32, 23, ['#fff8ed', '#fffdf7', '#eee7db', '#ded8cf']);
    drawFineBlock(-10, -34, 8, 12, ['#ef8b9b', '#ffb1ba', '#d8677e']);
    drawFineBlock(-3, -39, 8, 17, ['#ef8b9b', '#ffb1ba', '#d8677e']);
    drawFineBlock(4, -35, 9, 12, ['#ef8b9b', '#ffb1ba', '#d8677e']);
    drawFineBlock(12, -14, 13, 7, ['#f6c451', '#ffe07c', '#d99d37']);
    drawFineBlock(17, -8, 9, 5, ['#e9a23c', '#f9c65e', '#c7832e']);
    p(-10, -17, 4, 6, '#30354a');
    p(4, -17, 4, 6, '#30354a');
    p(-14, -8, 5, 3, '#ef9ba5');
    p(8, -8, 5, 3, '#ef9ba5');
    drawFineBlock(-20, -3, 40, 7, ['#d67989', '#f09dab', '#b95d73']);
    drawFineBlock(4, 2, 8, 10, ['#d67989', '#f09dab', '#b95d73']);
    p(-22, 1, 9, 5, '#f6c7cf');
    finePixel(-9, -16, 1.5, 1.5, '#fffdf5');
    finePixel(5, -16, 1.5, 1.5, '#fffdf5');
    finePixel(-5, -34, 2.5, 2.5, '#ffd0d1');
    finePixel(6, -32, 2.5, 2.5, '#ffd0d1');
    finePixel(-11, 5, 2.5, 1.25, '#f5b5bc');
    finePixel(-4, 5, 2.5, 1.25, '#f5b5bc');
    finePixel(4, 5, 2.5, 1.25, '#f5b5bc');
    if (pose === 'grab') {
      p(16, -3, 18, 6, '#fff8ed');
      p(29, -2, 8, 6, '#ef9ba5');
    }
  } else {
    const wingLift = Math.round(panic * 12);
    drawFineBlock(-13, 20 + Math.max(0, footLift), 11, 6, ['#f1bd4d', '#ffdf7b', '#d89835']);
    drawFineBlock(4, 20 + Math.max(0, -footLift), 11, 6, ['#f1bd4d', '#ffdf7b', '#d89835']);
    drawFineOval(-23, -4 - wingLift + Math.round(step * 5), 10, 18, ['#fff8ed', '#fffdf7', '#eee7db', '#ded8cf']);
    drawFineOval(14, -4 - wingLift - Math.round(step * 5), 10, 18, ['#fff8ed', '#fffdf7', '#eee7db', '#ded8cf']);
    drawFineOval(-18, -12, 36, 33, ['#fff8ed', '#fffdf7', '#eee7db', '#ded8cf']);
    drawFineOval(-16, -29, 32, 24, ['#fff8ed', '#fffdf7', '#eee7db', '#ded8cf']);
    drawFineOval(-11, -24, 23, 16, ['#fff8ed', '#fffdf7', '#eee7db', '#ded8cf']);
    p(-8, -21, 4, 6, '#293148');
    p(-6, -20, 2, 2, '#fff');
    drawFineBlock(8, -18, 27, 9, ['#e9a34b', '#ffd27a', '#c88237']);
    drawFineBlock(12, -10, 25, 10, ['#f7c95d', '#ffe58a', '#d99c3b']);
    drawFineBlock(15, -5, 18, 4, ['#eaa63f', '#ffd06a', '#c88330']);
    drawFineBlock(-13, -4, 26, 7, ['#536894', '#7589b3', '#3e527b']);
    drawFineOval(-10, 2, 20, 17, ['#536894', '#7589b3', '#3e527b', '#34466d']);
    drawFineBlock(-16, 8, 12, 9, ['#435780', '#657ba7', '#34466d']);
    drawFineBlock(4, 7, 10, 6, ['#7588b4', '#98a9ce', '#596d99']);
    finePixel(-7, -19, 1.5, 1.5, '#fffdf5');
    finePixel(18, -16, 1.5, 1.5, '#c57931');
    finePixel(23, -16, 1.5, 1.5, '#c57931');
    finePixel(-8, 7, 2.5, 1.5, '#91a4cc');
    finePixel(-3, 12, 2.5, 1.5, '#91a4cc');
    finePixel(4, 11, 2.5, 1.5, '#91a4cc');
  }

  if (pose === 'fall') {
    p(-26, -35, 5, 4, '#9deaf3');
    p(23, -30, 4, 4, '#9deaf3');
  }
  if (panic > 0 && kind === 'tokisuke') {
    p(-22, -40, 4, 4, '#92dce9');
    p(19, -37, 3, 3, '#92dce9');
  }
  ctx.restore();
}

function drawDiveSplash(w, h, edgeX, progress) {
  if (progress < 0.52) return;
  const age = Math.min(1, (progress - 0.52) / 0.48);
  const centerX = edgeX + 16;
  const waterY = h * 0.72 + 3;
  ctx.save();
  ctx.globalAlpha = Math.min(1, age * 2.2);
  ctx.strokeStyle = '#e9fcf6';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.ellipse(centerX, waterY + 1, 12 + age * 38, 4 + age * 3, 0, 0, Math.PI * 2);
  ctx.stroke();
  ctx.fillStyle = '#d7f8f2';
  for (let i = 0; i < 7; i++) {
    const angle = Math.PI * (0.12 + i * 0.12);
    const distance = 15 + age * 60;
    const dropX = centerX + Math.cos(angle) * distance;
    const dropY = waterY - Math.sin(angle) * (18 + age * 25);
    pixel(dropX, dropY, 5 + (i % 2), 5 + (i % 2), i % 2 ? '#f5fff7' : '#9ee5e8');
  }
  ctx.restore();
}

function drawSpeech(x, y, name, text, w, h) {
  if (!text) return;
  ctx.font = 'bold 15px "Hiragino Kaku Gothic ProN", "Yu Gothic", Meiryo, sans-serif';
  const maxWidth = Math.min(290, w * 0.39);
  const measured = Math.min(ctx.measureText(text).width + 25, maxWidth);
  const boxW = Math.max(115, measured);
  const boxH = 43;
  const left = Math.max(10, Math.min(w - boxW - 10, x - boxW / 2));
  const top = Math.max(75, y - boxH - 18);
  ctx.fillStyle = 'rgba(255, 250, 232, .97)';
  ctx.strokeStyle = name === 'ペン太' ? '#34415f' : name === 'ペリー' ? '#536894' : '#d67989';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(left, top, boxW, boxH, 6);
  ctx.fill();
  ctx.stroke();
  ctx.fillStyle = '#304756';
  ctx.font = 'bold 9px "Hiragino Kaku Gothic ProN", "Yu Gothic", Meiryo, sans-serif';
  ctx.fillText(name, left + 9, top + 13);
  ctx.fillStyle = '#152c3b';
  ctx.font = 'bold 12px "Hiragino Kaku Gothic ProN", "Yu Gothic", Meiryo, sans-serif';
  ctx.fillText(text, left + 9, top + 32, boxW - 18);
  ctx.fillStyle = '#fffaf0';
  ctx.beginPath();
  ctx.moveTo(x - 5, top + boxH - 1);
  ctx.lineTo(x + 5, top + boxH - 1);
  ctx.lineTo(x, top + boxH + 7);
  ctx.fill();
}

function drawCaption(w, h, text, danger = false) {
  if (!text) return;
  const boxW = Math.min(560, w - 42);
  const x = (w - boxW) / 2;
  const y = h * 0.12;
  ctx.fillStyle = danger ? '#eb544b' : '#173747';
  ctx.beginPath();
  ctx.roundRect(x, y, boxW, 42, 4);
  ctx.fill();
  ctx.strokeStyle = '#fff2ce';
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = '#fff8e4';
  ctx.font = '900 21px "Hiragino Kaku Gothic ProN", "Yu Gothic", Meiryo, sans-serif';
  ctx.textAlign = 'center';
  ctx.fillText(text, w / 2, y + 29);
  ctx.textAlign = 'left';
}

function drawFish(x, y, scale = 1, color = '#f3d16f') {
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.ellipse(x, y, 8 * scale, 4 * scale, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(x + 6 * scale, y);
  ctx.lineTo(x + 12 * scale, y - 4 * scale);
  ctx.lineTo(x + 12 * scale, y + 4 * scale);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = '#283b4c';
  ctx.fillRect(x - 4 * scale, y - scale, 1.5 * scale, 1.5 * scale);
}

function drawBeachWalkWater(w, h, x, ground, progress, time) {
  const submerge = Math.max(0, Math.min(1, (progress - 0.42) / 0.58));
  if (submerge <= 0) return;
  const surface = ground + 8 - submerge * 64;
  ctx.fillStyle = 'rgba(47,151,171,.86)';
  ctx.fillRect(x - 34, surface, w - x + 34, h - surface);
  ctx.fillStyle = '#d7faf1';
  for (let wave = 0; wave < 5; wave++) {
    ctx.fillRect(x - 30 + ((time * 24 + wave * 69) % (w - x + 30)), surface + wave * 7, 24, 2);
  }
}

function drawSplash(w, h, x, surface, progress, scale = 1) {
  if (progress <= 0) return;
  const age = Math.min(1, progress);
  ctx.save();
  ctx.globalAlpha = Math.min(1, age * 2);
  ctx.strokeStyle = '#f2fff5';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.ellipse(x, surface, 14 + age * 58 * scale, 5 + age * 5, 0, 0, Math.PI * 2);
  ctx.stroke();
  for (let i = 0; i < 9; i++) {
    const angle = Math.PI * (0.08 + i * 0.105);
    const distance = 18 + age * 70 * scale;
    pixel(x + Math.cos(angle) * distance, surface - Math.sin(angle) * (18 + age * 36 * scale), 5, 6, i % 2 ? '#f8fff2' : '#9fe8ea');
  }
  ctx.restore();
}

function drawSpinningPenta(x, y, time, progress, revolutions = 1) {
  ctx.save();
  ctx.translate(x, y);
  ctx.rotate(progress * Math.PI * 2 * revolutions);
  drawCharacter(0, 29, 'penta', time, 0, 'walk');
  ctx.restore();
}

function drawHarborFinale(w, h, time, progress) {
  const quality = state.stageQuality;
  const rich = state.artResult?.total >= 10300;
  const fishCount = 4 + quality * 4 + (rich ? 4 : 0);
  const x = w * (0.47 + Math.min(progress, 0.45) * 0.82);
  const ground = h * 0.61 + Math.sin(time * 1.8) * 3;
  if (progress < 0.5) {
    drawCharacter(w * 0.29, h * 0.75, 'perry', time, 1);
    drawCharacter(w * 0.35, h * 0.75, 'tokisuke', time, 1);
    drawCharacter(x, ground - Math.sin(progress * Math.PI * 2) * 55, 'penta', time, 0, progress > 0.08 ? 'fall' : 'walk', progress);
    for (let i = 0; i < fishCount; i++) {
      const arc = Math.sin(progress * Math.PI + i * 0.38);
      const fishX = x - 74 + (i % 7) * 22 + progress * 74;
      const fishY = ground - 20 - arc * (26 + (i % 3) * 9);
      drawFish(fishX, fishY, 0.8, i % 3 ? '#f2c65d' : '#a9d8d0');
    }
    if (progress > 0.3 && progress < 0.52) {
      ctx.fillStyle = 'rgba(255,255,255,.16)';
      ctx.fillRect(0, 0, w, h);
      drawCaption(w, h, '魚たちと謎のスローモーション');
    }
  } else {
    const splashProgress = Math.min(1, (progress - 0.5) * 3);
    drawSplash(w, h, w * 0.72, h * 0.65, splashProgress, rich ? 1.4 : 1);
    for (let i = 0; i < fishCount; i++) {
      const angle = (i / fishCount) * Math.PI * 2 + time * 0.15;
      const radius = 30 + (i % 3) * 14;
      const fishX = w * 0.72 + Math.cos(angle) * radius;
      const fishY = h * 0.62 + Math.sin(angle) * radius * 0.36;
      drawFish(fishX, fishY, 0.85, i % 2 ? '#f2c65d' : '#a9d8d0');
    }
    if (rich) {
      ctx.strokeStyle = 'rgba(255,222,140,.9)';
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.arc(w * 0.73, h * 0.61, 58, Math.PI, Math.PI * 2);
      ctx.stroke();
    }
    if (progress > 0.86) {
      drawCharacter(w * 0.72, h * 0.65, 'penta', time, 0, 'walk');
      drawFish(w * 0.72 - 5, h * 0.65 - 61, 0.9);
      drawCaption(w, h, '魚側に行くな！！');
    }
  }
}

function drawBeachFinale(w, h, time, progress) {
  const x = w * 0.69;
  const ground = h * 0.78;
  const high = state.artResult?.total >= 10300;
  const gulls = state.gullCount;
  if (progress < 0.64) {
    drawCharacter(w * 0.58, ground, 'perry', time, 0.7);
    drawCharacter(w * 0.63, ground, 'tokisuke', time, 0.9);
    drawCharacter(x, ground, 'penta', time, 0.4);
    const alreadySubmerged = Math.max(0, Math.min(1, (state.elapsed / state.duration - 0.42) / 0.58));
    const submerge = alreadySubmerged + (1 - alreadySubmerged) * Math.max(0, Math.min(1, progress / 0.48));
    const surface = ground + 8 - submerge * 64;
    ctx.fillStyle = 'rgba(47,151,171,.86)';
    ctx.fillRect(w * 0.43, surface, w * 0.57, h - surface);
    ctx.fillStyle = '#d7faf1';
    for (let wave = 0; wave < 6; wave++) {
      ctx.fillRect(w * 0.44 + ((time * 24 + wave * 69) % (w * 0.54)), surface + wave * 7, 24, 2);
    }
    if (progress > 0.52) {
      ctx.strokeStyle = 'rgba(235,255,248,.8)';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.ellipse(x, surface + 3, 14 + (progress - 0.52) * 100, 4, 0, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (progress > 0.56) drawCaption(w, h, '……妙に静かな時間');
  } else {
    const rescue = Math.min(1, (progress - 0.64) / 0.25);
    const landX = w * (0.69 - rescue * 0.24);
    const landY = ground - Math.sin(rescue * Math.PI) * 100;
    ctx.fillStyle = 'rgba(47,151,171,.86)';
    ctx.fillRect(w * 0.43, h * 0.72, w * 0.57, h * 0.28);
    ctx.fillStyle = '#d7faf1';
    ctx.fillRect(w * 0.44, h * 0.72, w * 0.56, 4);
    const visibleGulls = Math.min(gulls, Math.ceil(rescue * gulls));
    for (let i = 0; i < visibleGulls; i++) {
      const angle = (i / Math.max(gulls, 1)) * Math.PI * 2 + time * (0.22 + (i % 5) * 0.015);
      const radius = 28 + (i % 6) * (high ? 10 : 6);
      const gx = x + Math.cos(angle) * radius - rescue * 85;
      const gy = h * 0.55 + Math.sin(angle) * radius * 0.6 - rescue * 28;
      drawGull(gx, gy, time + i * 0.4);
    }
    if (progress < 0.92) {
      drawSpinningPenta(landX, landY - 28, time, rescue * 0.45, 0.3);
      drawCaption(w, h, `ウミネコ ${visibleGulls}羽が救助中`);
    } else {
      drawCharacter(landX, ground, 'penta', time, 0);
      drawCharacter(landX - 56, ground, 'tokisuke', time, 0);
      drawCharacter(landX - 112, ground, 'perry', time, 0);
      drawCaption(w, h, 'ウミネコに迷惑かけんな！');
    }
  }
}

function drawLighthouseFinale(w, h, time, progress) {
  const rich = state.artResult?.total >= 10300;
  const x = w * (0.54 + Math.sin(progress * Math.PI * 3) * 0.12);
  const y = h * (0.62 - Math.sin(progress * Math.PI) * 0.35);
  const trailColors = rich
    ? ['#ff6b5d', '#ffd467', '#8ee6ce', '#7eb7ff', '#d49cff']
    : ['#fff0a8', '#b9f4ed', '#fff'];
  ctx.save();
  ctx.lineWidth = rich ? 5 : 3;
  for (let i = 0; i < trailColors.length; i++) {
    ctx.strokeStyle = trailColors[i];
    ctx.globalAlpha = 0.75 - i * 0.08;
    ctx.beginPath();
    ctx.moveTo(x - 85 - i * 7, y + 40 + i * 4);
    ctx.quadraticCurveTo(x - 35, y + 92 + Math.sin(time + i) * 8, x + 5, y + 29);
    ctx.stroke();
  }
  ctx.restore();
  const birds = rich ? 12 : 5;
  for (let i = 0; i < birds; i++) {
    const angle = time * 1.4 + (i / birds) * Math.PI * 2;
    drawGull(x + Math.cos(angle) * (45 + (i % 3) * 8), y - 25 + Math.sin(angle) * 27, time + i);
  }
  drawSpinningPenta(x, y, time, progress, rich ? 3 : 1.5);
  if (progress > 0.58) {
    const splash = Math.min(1, (progress - 0.58) / 0.23);
    drawSplash(w, h, w * 0.65, h * 0.75, splash, rich ? 1.7 : 1);
  }
  if (progress > 0.82) {
    ctx.fillStyle = '#f0d477';
    ctx.beginPath();
    ctx.ellipse(w * 0.65, h * 0.74, 30, 9, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#fff2bb';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.ellipse(w * 0.65, h * 0.72, 30, 8, 0, 0, Math.PI * 2);
    ctx.stroke();
    drawCharacter(w * 0.65, h * 0.74, 'penta', time, 0);
    if (rich) {
      for (let i = 0; i < 18; i++) {
        const fx = (i * 73 + Math.floor(time * 42)) % w;
        const fy = (i * 37 + Math.floor(time * 25)) % Math.max(1, Math.floor(h * 0.8));
        pixel(fx, fy, 4, 5, trailColors[i % trailColors.length]);
      }
      drawCaption(w, h, '本日の空中演出、満点！');
    } else {
      drawCaption(w, h, '浮き輪で無事帰還');
    }
  } else if (progress > 0.3) {
    drawCaption(w, h, rich ? '虹色の軌跡、追加！' : '灯台を背景に大回転！');
  }
}

function prepareStageAssessment() {
  if (state.stageId === 'dike') return;
  const label = getStage(state.stageId).assessment;
  const flow = (state.taunts * 0.58) + (state.conversationIndex >= 4 ? 0.65 : 0) + Math.random() * 1.25;
  state.stageQuality = Math.max(0, Math.min(3, Math.floor(flow)));
  if (state.stageId === 'harbor') {
    const sync = Math.min(99, 48 + state.stageQuality * 15 + Math.floor(Math.random() * 8));
    state.stageAssessment = `${label}：${sync}%`;
  } else if (state.stageId === 'beach') {
    state.gullCount = 5 + state.stageQuality * 6;
    state.stageAssessment = `${label}：${state.gullCount}羽`;
  } else {
    const ratings = ['一回転', 'なかなかの二回転', '鳥との編隊飛行', '虹色三回転・満点級'];
    state.stageAssessment = `${label}：${ratings[state.stageQuality]}`;
  }
}

function render(time) {
  const { width: w, height: h } = dimensions();
  const stage = getStage(state.stageId);
  const elapsed = state.mode === 'playing' || state.mode === 'stopping'
    ? state.elapsed
    : state.mode === 'title' ? 0 : state.elapsed;
  const walkProgress = Math.min(1, state.walkElapsed / state.duration);
  if (state.stageId === 'dike') drawBackground(w, h, elapsed, walkProgress);
  else if (state.stageId === 'harbor') drawHarborBackground(w, h, elapsed, walkProgress);
  else if (state.stageId === 'beach') drawBeachBackground(w, h, elapsed, walkProgress);
  else drawLighthouseBackground(w, h, elapsed, walkProgress);
  let ground = h * 0.78;
  let baseX = w * 0.25 + walkProgress * w * 0.38;
  if (state.stageId === 'harbor') {
    const boarding = Math.max(0, Math.min(1, (walkProgress - 0.25) / 0.2));
    ground = h * (0.76 - boarding * 0.15) + Math.sin(time * 1.8) * boarding * 3;
    baseX = w * (0.22 + walkProgress * 0.38);
  } else if (state.stageId === 'beach') {
    baseX = w * (0.23 + walkProgress * 0.36);
  } else if (state.stageId === 'lighthouse') {
    ground = h * (0.78 - walkProgress * 0.18);
    baseX = w * (0.29 + walkProgress * 0.12);
  }
  const panic = state.mode === 'playing' ? Math.max(0, 1 - (state.duration - state.walkElapsed) / 5) : 0;
  const diveProgress = state.mode === 'diving'
    ? Math.max(0, Math.min(1, (time * 1000 - state.diveStarted) / stage.finaleDuration))
    : 0;
  const edgeX = w * 1.12 - walkProgress * w * 0.37;
  let pentaPose = 'walk';
  let tokisukePose = 'walk';
  let pentaX = baseX + 104;
  let tokisukeX = baseX + 52;
  const perryX = baseX;
  if (state.mode === 'stopping') {
    pentaPose = 'brace';
    tokisukePose = 'grab';
    pentaX -= 8;
    tokisukeX -= 23;
  }
  const stageFinale = state.mode === 'diving' && state.stageId !== 'dike';
  if (stageFinale) {
    if (state.stageId === 'harbor') drawHarborFinale(w, h, time, diveProgress);
    else if (state.stageId === 'beach') drawBeachFinale(w, h, time, diveProgress);
    else drawLighthouseFinale(w, h, time, diveProgress);
  } else {
    if (state.mode === 'diving' && diveProgress > 0.06) pentaPose = 'fall';
    if (state.mode === 'diving') drawDiveSplash(w, h, edgeX, diveProgress);
    const reaction = state.mode === 'diving' ? 1 : panic;
    drawCharacter(perryX, ground, 'perry', time, reaction * 0.8);
    drawCharacter(tokisukeX, ground, 'tokisuke', time, reaction, tokisukePose);
    drawCharacter(pentaX, ground, 'penta', time, 0, pentaPose, diveProgress);
    if (state.stageId === 'beach' && state.mode !== 'diving') {
      drawBeachWalkWater(w, h, pentaX, ground, walkProgress, time);
    }

    const activeLine = state.tauntHoldActive ? state.tauntLine : state.currentLine;
    if (activeLine && state.mode === 'playing') {
      const speakerX = {
        'ペン太': pentaX,
        'トキ助': tokisukeX,
        'ペリー': perryX
      }[activeLine[0]] ?? tokisukeX;
      drawSpeech(speakerX, ground - 63, activeLine[0], activeLine[1], w, h);
    }
  }

  if (state.mode === 'playing' && state.duration - state.walkElapsed <= 5 && state.duration - state.walkElapsed > 0) {
    const remaining = state.duration - state.walkElapsed;
    drawCaption(w, h, '止めろ！！', true);
    if (remaining <= 1.4) {
      ctx.fillStyle = '#c94038';
      ctx.font = '900 18px "DotGothic16", monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`${remaining.toFixed(2)} 秒`, w / 2, h * 0.12 + 67);
      ctx.textAlign = 'left';
    }
  }
  if (state.mode === 'diving' && state.stageId === 'dike') {
    if (state.special && diveProgress > 0.82) {
      ctx.fillStyle = 'rgba(14, 20, 35, .42)';
      ctx.fillRect(0, 0, w, h);
      ctx.fillStyle = '#f5e8c7';
      ctx.font = 'bold 20px "Hiragino Kaku Gothic ProN", "Yu Gothic", Meiryo, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('特別審査委員', w / 2, h * 0.2);
      ctx.textAlign = 'left';
    } else {
      if (state.diveStyle === 5 && diveProgress > 0.3 && diveProgress < 0.42) {
        ctx.fillStyle = 'rgba(25, 34, 48, .55)';
        ctx.fillRect(0, 0, w, h);
      }
    }
    const diveCaption = diveProgress > 0.62 ? 'ドボン！' : state.diveStyle === 4
      ? '♪ ファンファーレ ♪'
      : DIVE_STYLES[state.diveStyle];
    drawCaption(w, h, diveCaption);
  }

  if (state.mode === 'title') {
    drawCharacter(w * 0.39, ground, 'perry', time, 0);
    drawCharacter(w * 0.5, ground, 'tokisuke', time, 0);
    drawCharacter(w * 0.61, ground, 'penta', time, 0);
  }
}

function tick(now) {
  const delta = Math.min((now - state.lastFrame) / 1000, 0.05);
  state.lastFrame = now;
  if (state.mode === 'playing') {
    const alertLines = STAGE_ALERT_LINES[state.stageId];
    const previousElapsed = state.elapsed;
    state.elapsed += delta;
    const movementRate = state.tauntHoldActive ? 2 : 1;
    state.walkElapsed += delta * movementRate;
    if (state.tauntHoldActive) {
      state.tauntQualifiedSeconds += Math.max(0, state.elapsed - Math.max(previousElapsed, 2));
      if (state.elapsed >= state.nextTauntLineAt) speakTaunt();
    }
    const remaining = state.duration - state.walkElapsed;
    if (state.elapsed >= state.nextLineAt && remaining > 5) {
      state.conversationIndex += 1;
      state.currentLine = state.conversation[state.conversationIndex % state.conversation.length];
      state.nextLineAt += 1.58 + Math.random() * 0.36;
      if (state.currentLine[0] === 'トキ助') playTone(380, 0.045);
    }
    if (remaining <= 5 && remaining > 0 && !state.warningPlayed) {
      state.warningPlayed = true;
      state.alertIndex = 0;
      state.currentLine = alertLines[state.alertIndex];
      state.nextAlertAt = state.elapsed + 0.8;
      phaseLabel.textContent = '異変に気付いた';
      playTone(600, 0.08);
    } else if (state.warningPlayed && state.alertIndex < alertLines.length - 1
      && state.elapsed >= state.nextAlertAt && remaining > 0.7) {
      state.alertIndex += 1;
      state.currentLine = alertLines[state.alertIndex];
      state.nextAlertAt += 0.8;
      if (state.currentLine[0] === 'トキ助') playTone(430, 0.06);
    }
    if (remaining <= 5 && remaining > 0) {
      tapHint.classList.remove('hidden');
    }
    if (state.walkElapsed >= state.duration) {
      stopTaunting();
      state.mode = 'diving';
      state.diveStarted = now;
      state.special = state.taunts >= 2 || state.conversationIndex >= 4;
      prepareStageAssessment();
      phaseLabel.textContent = 'まさかの展開';
      tapHint.classList.add('hidden');
      skipButton.classList.add('hidden');
      titleReturnButton.classList.remove('hidden');
      tauntButton.classList.add('hidden');
      state.currentLine = STAGE_ALERT_LINES[state.stageId][Math.max(0, state.alertIndex)];
      startDiveQuickTime(now);
      playTone(state.diveStyle === 4 ? 880 : 140, 0.55, state.diveStyle === 4 ? 'triangle' : 'sawtooth', 0.035);
    }
  } else if (state.mode === 'diving' && state.diveQuickTimeActive) {
    if (now >= state.diveQuickTimeEndsAt) finishDiveQuickTime();
    else updateDiveQuickTime(now);
  }
  if (state.mode === 'stopping' && now >= state.stopEnd) {
    showResult(state.pendingResult.score, state.pendingResult.grade, state.stopRemaining);
  } else if (state.mode === 'diving' && now - state.diveStarted >= getStage(state.stageId).finaleDuration) {
    finishDive();
  }
  render(now / 1000);
  requestAnimationFrame(tick);
}

stageOptions.forEach((button) => {
  button.addEventListener('click', () => {
    state.stageId = getStage(button.dataset.stage).id;
    stageOptions.forEach((option) => {
      const selected = option === button;
      option.classList.toggle('selected', selected);
      option.setAttribute('aria-pressed', String(selected));
    });
    updateStageHeader();
  });
});
startButton.addEventListener('click', () => startGame());
skipButton.addEventListener('click', finishDive);
titleReturnButton.addEventListener('click', returnToTitle);
tauntButton.addEventListener('pointerdown', (event) => {
  event.preventDefault();
  event.stopPropagation();
  startTaunting();
});
tauntButton.addEventListener('keydown', (event) => {
  if ((event.code === 'Space' || event.code === 'Enter') && !event.repeat) {
    event.preventDefault();
    event.stopPropagation();
    startTaunting();
  }
});
window.addEventListener('pointerup', stopTaunting);
window.addEventListener('pointercancel', stopTaunting);
window.addEventListener('keyup', (event) => {
  if (event.code === 'Space' || event.code === 'Enter') stopTaunting();
});
window.addEventListener('blur', stopTaunting);
diveQuickTimeButtons.forEach((button, index) => {
  button.addEventListener('click', (event) => pressDiveButton(index, event));
});
canvas.addEventListener('pointerdown', (event) => {
  event.preventDefault();
  stopDaigo();
});
window.addEventListener('keydown', (event) => {
  if (event.code === 'Space' && !event.repeat) {
    if (tauntButton.contains(event.target) || diveQuickTime.contains(event.target)) return;
    event.preventDefault();
    if (state.mode === 'diving' && !state.diveQuickTimeActive) finishDive();
    else stopDaigo();
  }
});
soundToggle.addEventListener('click', () => {
  state.soundOn = !state.soundOn;
  soundToggle.textContent = state.soundOn ? 'ON' : 'OFF';
  soundToggle.setAttribute('aria-pressed', String(state.soundOn));
  if (state.soundOn) playTone(660, 0.08);
});
window.addEventListener('resize', dimensions);

state.lastFrame = performance.now();
requestAnimationFrame(tick);
