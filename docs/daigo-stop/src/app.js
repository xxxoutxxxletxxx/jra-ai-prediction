import {
  DIVE_STYLES, TAUNTS, calculateArtScore,
  pickConversation, pickDiveStyle, scoreStop
} from './engine.js';
import { loadBest, saveBest } from './storage.js';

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

const GAME = Object.freeze({ width: 960, speed: 142, safeTime: 19, minTime: 17 });
const ALERT_LINES = [
  ['ノブ', '……どこ行くん？'],
  ['大悟', 'いや、別に'],
  ['ノブ', 'もう海やで？'],
  ['大悟', '知っとるよ'],
  ['ノブ', '知っとるんかい！']
];
const state = {
  mode: 'title', lastFrame: 0, elapsed: 0, duration: 19, conversation: [],
  conversationIndex: -1, nextLineAt: 0, currentLine: null, taunts: 0,
  lastTauntBeat: -1, tauntText: '', tauntUntil: 0, stopRemaining: 0,
  diveStyle: 0, special: false, best: loadBest(), resultScore: 0,
  alertIndex: -1, nextAlertAt: 0, audio: null, soundOn: false
};
bestLabel.textContent = state.best.toLocaleString('ja-JP');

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

function startGame() {
  state.mode = 'playing';
  state.elapsed = 0;
  state.duration = GAME.minTime + Math.random() * (GAME.safeTime - GAME.minTime);
  state.conversation = pickConversation();
  state.conversationIndex = -1;
  state.nextLineAt = 0.35;
  state.currentLine = null;
  state.taunts = 0;
  state.lastTauntBeat = -1;
  state.tauntText = '';
  state.tauntUntil = 0;
  state.stopRemaining = 0;
  state.diveStyle = pickDiveStyle();
  state.special = false;
  state.warningPlayed = false;
  state.alertIndex = -1;
  state.nextAlertAt = 0;
  titleCard.classList.add('hidden');
  resultCard.classList.add('hidden');
  ceremonyCard.classList.add('hidden');
  tapHint.classList.add('hidden');
  overlay.classList.add('hidden');
  phaseLabel.textContent = 'ロケ中';
  state.lastFrame = performance.now();
  playTone(620, 0.09);
}

function showResult(score, grade, remaining, isDive = false) {
  state.resultScore = score;
  state.mode = 'result';
  tapHint.classList.add('hidden');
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
    <p class="result-note">${isDive ? '大悟、画面の向こうへ。' : grade}</p>
    <div class="result-meta">
      <span>${isDive ? '飛び込み' : '残り時間'}<b>${isDive ? '—' : `${Math.max(remaining, 0).toFixed(2)}秒`}</b></span>
      <span>ベスト<b>${state.best.toLocaleString('ja-JP')}点</b></span>
    </div>
    <button class="primary-button" id="retry-button">もう一度ロケ <span>↻</span></button>`;
  overlay.classList.remove('hidden');
  resultCard.classList.remove('hidden');
  document.querySelector('#retry-button').addEventListener('click', startGame);
}

function stopDaigo() {
  if (state.mode !== 'playing') return;
  const remaining = state.duration - state.elapsed;
  if (remaining <= 0) return;
  const result = scoreStop(remaining);
  state.stopRemaining = remaining;
  state.mode = 'stopping';
  phaseLabel.textContent = 'ノブ、確保！';
  tapHint.classList.add('hidden');
  playTone(remaining < 0.2 ? 880 : 540, 0.18);
  state.stopEnd = performance.now() + 1150;
  state.pendingResult = result;
}

function taunt() {
  if (state.mode !== 'playing' || state.elapsed > state.duration - 0.3) return;
  const beat = Math.floor(state.elapsed / 2.25);
  const timed = state.elapsed - beat * 2.25;
  if (beat === state.lastTauntBeat || timed < 0.58 || timed > 1.42) {
    state.tauntText = '……今のは、ただの風。';
    state.tauntUntil = state.elapsed + 1.15;
    playTone(190, 0.07);
    return;
  }
  state.lastTauntBeat = beat;
  state.taunts = Math.min(state.taunts + 1, 4);
  state.tauntText = TAUNTS[Math.floor(Math.random() * TAUNTS.length)];
  state.tauntUntil = state.elapsed + 2.1;
  playTone(740, 0.08);
}

function endDive() {
  const retortSync = state.currentLine?.[0] === 'ノブ';
  const art = calculateArtScore({
    conversationProgress: state.conversationIndex + 1,
    tauntCount: state.taunts,
    retortSync,
    diveStyle: state.diveStyle,
    special: state.special
  });
  state.artResult = art;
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
      <div class="award-list"></div>
      <div class="grand-line">0<small>点</small></div>
      <p class="highest-line hidden">止める必要があったのだろうか</p>
      <button class="primary-button" id="ceremony-retry">もう一度ロケ <span>↻</span></button>`;
    ceremonyCard.classList.remove('hidden');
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
        window.setTimeout(announce, 560);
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
        ceremonyCard.querySelector('#ceremony-retry').addEventListener('click', startGame);
        playTone(880, 0.28, 'triangle', 0.05);
      }
    };
    announce();
  }, 1250);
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

function drawCharacter(x, ground, kind, time, panic = 0, pose = 'walk') {
  const isDaigo = kind === 'daigo';
  const bob = pose === 'walk' ? Math.round(Math.sin(time * 8 + (isDaigo ? 0 : 1)) * 2) : 0;
  const cx = x;
  const y = ground - 54 + bob;
  const shirt = isDaigo ? '#d69245' : '#f1f0e9';
  const pants = isDaigo ? '#34485b' : '#47727c';
  const step = pose === 'walk' ? Math.sin(time * (8 + panic * 9) + (isDaigo ? 0 : 1)) : 0;

  pixel(cx - 16, y + 13, 32, 27, shirt);
  pixel(cx - 14, y + 15, 5, 23, isDaigo ? '#bd7439' : '#d1d0c8');
  pixel(cx - 11, y - 1, 22, 18, '#e8b88b');
  pixel(cx - 13, y - 8, 26, 13, isDaigo ? '#252b33' : '#262d34');
  pixel(cx - 15, y - 3, 7, 7, isDaigo ? '#252b33' : '#262d34');
  pixel(cx - 9, y + 3, 3, 3, '#222a32');
  pixel(cx + 5, y + 3, 3, 3, '#222a32');
  pixel(cx - 5, y + 10, 10, 2, '#8a4c44');
  if (isDaigo) pixel(cx + 3, y + 12, 6, 3, '#f2d4a0');
  if (!isDaigo) {
    pixel(cx - 12, y + 9, 6, 3, '#d48671');
    pixel(cx + 5, y + 9, 6, 3, '#d48671');
  }

  if (pose === 'fall' && isDaigo) {
    pixel(cx - 19, y + 43, 16, 7, pants);
    pixel(cx + 4, y + 43, 16, 7, pants);
    pixel(cx - 24, y + 48, 14, 5, '#263643');
    pixel(cx + 11, y + 48, 14, 5, '#263643');
    return;
  }

  const armSwing = pose === 'walk' ? Math.round(step * 6) : 0;
  pixel(cx - 20, y + 20 + armSwing, 5, 16, shirt);
  pixel(cx + 15, y + 20 - armSwing, 5, 16, shirt);
  if (pose === 'grab' && !isDaigo) {
    pixel(cx + 4, y + 13, 22, 5, shirt);
    pixel(cx + 24, y + 10, 8, 6, '#e8b88b');
  }
  pixel(cx - 12, y + 39, 10, 10 + Math.max(0, Math.round(step * 3)), pants);
  pixel(cx + 2, y + 39, 10, 10 - Math.min(0, Math.round(step * 3)), pants);
  pixel(cx - 14, y + 48 + Math.max(0, Math.round(step * 3)), 14, 5, '#263643');
  pixel(cx + 1, y + 48 - Math.min(0, Math.round(step * 3)), 14, 5, '#263643');
  if (!isDaigo && panic > 0) {
    pixel(cx - 13, y - 14, 4, 4, '#a7eaff');
    pixel(cx + 12, y - 18, 3, 3, '#a7eaff');
  }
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
  ctx.strokeStyle = name === '大悟' ? '#b76435' : '#397886';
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

function render(time) {
  const { width: w, height: h } = dimensions();
  const elapsed = state.mode === 'playing' || state.mode === 'stopping'
    ? state.elapsed
    : state.mode === 'title' ? 0 : state.elapsed;
  const walkProgress = Math.min(1, elapsed / state.duration);
  drawBackground(w, h, elapsed, walkProgress);
  const ground = h * 0.78;
  const baseX = w * 0.25 + walkProgress * w * 0.38;
  const panic = state.mode === 'playing' ? Math.max(0, 1 - (state.duration - elapsed) / 5) : 0;
  let daigoPose = 'walk';
  let nobuPose = 'walk';
  let daigoX = baseX;
  let nobuX = baseX + 78;
  if (state.mode === 'stopping') {
    daigoPose = 'grab';
    nobuPose = 'grab';
    daigoX -= 8;
    nobuX -= 31;
  }
  if (state.mode === 'diving' && elapsed - state.duration > 0.15) daigoPose = 'fall';
  drawCharacter(daigoX, ground, 'daigo', time, 0, daigoPose);
  drawCharacter(nobuX, ground, 'nobu', time, panic, nobuPose);

  if (state.currentLine && state.mode === 'playing') {
    const isDaigo = state.currentLine[0] === '大悟';
    drawSpeech(isDaigo ? daigoX : nobuX, ground - 55, state.currentLine[0], state.currentLine[1], w, h);
  }
  if (state.tauntText && state.elapsed < state.tauntUntil && state.mode === 'playing') drawCaption(w, h, state.tauntText);

  if (state.mode === 'playing' && state.duration - elapsed <= 5 && state.duration - elapsed > 0) {
    const remaining = state.duration - elapsed;
    drawCaption(w, h, '止めろ！！', true);
    if (remaining <= 1.4) {
      ctx.fillStyle = '#c94038';
      ctx.font = '900 18px "DotGothic16", monospace';
      ctx.textAlign = 'center';
      ctx.fillText(`${remaining.toFixed(2)} 秒`, w / 2, h * 0.12 + 67);
      ctx.textAlign = 'left';
    }
  }
  if (state.mode === 'diving') {
    if (state.special) {
      ctx.fillStyle = 'rgba(14, 20, 35, .76)';
      ctx.fillRect(0, 0, w, h);
      ctx.fillStyle = '#f5e8c7';
      ctx.font = 'bold 20px "Hiragino Kaku Gothic ProN", "Yu Gothic", Meiryo, sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText('特別審査委員', w / 2, h * 0.2);
      ctx.textAlign = 'left';
    } else {
      ctx.fillStyle = 'rgba(245, 245, 228, .25)';
      ctx.fillRect(0, 0, w, h);
    }
    drawCaption(w, h, state.diveStyle === 4 ? '♪ ファンファーレ ♪' : DIVE_STYLES[state.diveStyle]);
  }

  if (state.mode === 'title') {
    drawCharacter(w * 0.39, ground, 'daigo', time, 0);
    drawCharacter(w * 0.51, ground, 'nobu', time, 0);
  }
}

function tick(now) {
  const delta = Math.min((now - state.lastFrame) / 1000, 0.05);
  state.lastFrame = now;
  if (state.mode === 'playing') {
    state.elapsed += delta;
    if (state.elapsed >= state.nextLineAt && state.elapsed < state.duration - 5) {
      state.conversationIndex += 1;
      state.currentLine = state.conversation[state.conversationIndex % state.conversation.length];
      state.nextLineAt += 1.58 + Math.random() * 0.36;
      if (state.currentLine[0] === 'ノブ') playTone(380, 0.045);
    }
    if (state.elapsed >= state.duration - 5 && !state.warningPlayed) {
      state.warningPlayed = true;
      state.alertIndex = 0;
      state.currentLine = ALERT_LINES[state.alertIndex];
      state.nextAlertAt = state.elapsed + 0.8;
      phaseLabel.textContent = '異変に気付いた';
      playTone(600, 0.08);
    } else if (state.warningPlayed && state.alertIndex < ALERT_LINES.length - 1
      && state.elapsed >= state.nextAlertAt && state.duration - state.elapsed > 0.7) {
      state.alertIndex += 1;
      state.currentLine = ALERT_LINES[state.alertIndex];
      state.nextAlertAt += 0.8;
      if (state.currentLine[0] === 'ノブ') playTone(430, 0.06);
    }
    if (state.duration - state.elapsed <= 5 && state.duration - state.elapsed > 0) {
      tapHint.classList.remove('hidden');
    }
    if (state.elapsed >= state.duration) {
      state.mode = 'diving';
      state.diveStarted = now;
      state.special = state.taunts >= 2 || state.conversationIndex >= 4;
      phaseLabel.textContent = 'まさかの展開';
      tapHint.classList.add('hidden');
      state.currentLine = state.conversation[state.conversationIndex % state.conversation.length];
      playTone(state.diveStyle === 4 ? 880 : 140, 0.55, state.diveStyle === 4 ? 'triangle' : 'sawtooth', 0.035);
    }
  } else if (state.mode === 'stopping' && now >= state.stopEnd) {
    showResult(state.pendingResult.score, state.pendingResult.grade, state.stopRemaining);
  } else if (state.mode === 'diving' && now - state.diveStarted >= 1800) {
    state.mode = 'scoring-art';
    endDive();
  }
  if (state.mode === 'scoring-art') state.mode = 'diving';
  render(now / 1000);
  requestAnimationFrame(tick);
}

startButton.addEventListener('click', startGame);
tauntButton.addEventListener('click', (event) => {
  event.stopPropagation();
  taunt();
});
canvas.addEventListener('pointerdown', (event) => {
  event.preventDefault();
  stopDaigo();
});
window.addEventListener('keydown', (event) => {
  if (event.code === 'Space' && !event.repeat) {
    event.preventDefault();
    stopDaigo();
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
