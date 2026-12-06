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
  ['トキ助', '……どこ行くん？'],
  ['ペン太', 'いや、別に'],
  ['トキ助', 'もう海やで？'],
  ['ペン太', '知っとるよ'],
  ['トキ助', '知っとるんかい！']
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
    <p class="result-note">${isDive ? 'ペン太、画面の向こうへ。' : grade}</p>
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
  phaseLabel.textContent = 'トキ助、確保！';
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
  const retortSync = state.currentLine?.[0] === 'トキ助';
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
    p(-14, 20 + Math.max(0, footLift), 12, 6, '#f5ca58');
    p(3, 20 + Math.max(0, -footLift), 12, 6, '#f5ca58');
    p(-25, -5 + Math.round(step * 5), 10, 19, '#34415f');
    p(15, -5 - Math.round(step * 5), 10, 19, '#34415f');
    p(-19, -10, 38, 31, '#34415f');
    p(-15, -30, 30, 25, '#34415f');
    p(-13, -8, 26, 27, '#fff8e9');
    p(-14, -24, 28, 17, '#fff8e9');
    p(-11, -18, 8, 11, '#1d2b49');
    p(3, -18, 8, 11, '#1d2b49');
    p(-9, -16, 3, 5, '#fff');
    p(5, -16, 3, 5, '#fff');
    p(-7, -13, 3, 4, '#6385c7');
    p(7, -13, 3, 4, '#6385c7');
    p(-2, -5, 7, 5, '#f5c64c');
    p(-21, -3, 42, 7, '#65779d');
    p(-3, 2, 9, 10, '#65779d');
    p(3, 8, 6, 5, '#8292b5');
  } else if (kind === 'tokisuke') {
    const wingLift = Math.round(panic * 10);
    p(-13, 20 + Math.max(0, footLift), 11, 6, '#f3bd51');
    p(3, 20 + Math.max(0, -footLift), 11, 6, '#f3bd51');
    p(-23, -5 - wingLift + Math.round(step * 5), 10, 17, '#fff8ed');
    p(14, -5 - wingLift - Math.round(step * 5), 10, 17, '#fff8ed');
    p(-18, -13, 36, 34, '#fff8ed');
    p(-16, -25, 32, 23, '#fff8ed');
    p(-10, -34, 8, 12, '#ef8b9b');
    p(-3, -39, 8, 17, '#ef8b9b');
    p(4, -35, 9, 12, '#ef8b9b');
    p(12, -14, 13, 7, '#f6c451');
    p(17, -8, 9, 5, '#e9a23c');
    p(-10, -17, 4, 6, '#30354a');
    p(4, -17, 4, 6, '#30354a');
    p(-14, -8, 5, 3, '#ef9ba5');
    p(8, -8, 5, 3, '#ef9ba5');
    p(-20, -3, 40, 7, '#d67989');
    p(4, 2, 8, 10, '#d67989');
    p(-22, 1, 9, 5, '#f6c7cf');
    if (pose === 'grab') {
      p(16, -3, 18, 6, '#fff8ed');
      p(29, -2, 8, 6, '#ef9ba5');
    }
  } else {
    const wingLift = Math.round(panic * 12);
    p(-13, 20 + Math.max(0, footLift), 11, 6, '#f1bd4d');
    p(4, 20 + Math.max(0, -footLift), 11, 6, '#f1bd4d');
    p(-23, -4 - wingLift + Math.round(step * 5), 10, 18, '#fff8ed');
    p(14, -4 - wingLift - Math.round(step * 5), 10, 18, '#fff8ed');
    p(-18, -12, 36, 33, '#fff8ed');
    p(-16, -29, 32, 24, '#fff8ed');
    p(-11, -24, 23, 16, '#fff8ed');
    p(-8, -21, 4, 6, '#293148');
    p(-6, -20, 2, 2, '#fff');
    p(8, -18, 27, 9, '#e9a34b');
    p(12, -10, 25, 10, '#f7c95d');
    p(15, -5, 18, 4, '#eaa63f');
    p(-13, -4, 26, 7, '#536894');
    p(-10, 2, 20, 17, '#536894');
    p(-16, 8, 12, 9, '#435780');
    p(4, 7, 10, 6, '#7588b4');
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
  const diveProgress = state.mode === 'diving'
    ? Math.max(0, Math.min(1, (time * 1000 - state.diveStarted) / 1800))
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
  if (state.mode === 'diving' && diveProgress > 0.06) pentaPose = 'fall';
  if (state.mode === 'diving') drawDiveSplash(w, h, edgeX, diveProgress);
  const reaction = state.mode === 'diving' ? 1 : panic;
  drawCharacter(perryX, ground, 'perry', time, reaction * 0.8);
  drawCharacter(tokisukeX, ground, 'tokisuke', time, reaction, tokisukePose);
  drawCharacter(pentaX, ground, 'penta', time, 0, pentaPose, diveProgress);

  if (state.currentLine && state.mode === 'playing') {
    const speakerX = {
      'ペン太': pentaX,
      'トキ助': tokisukeX,
      'ペリー': perryX
    }[state.currentLine[0]] ?? tokisukeX;
    drawSpeech(speakerX, ground - 63, state.currentLine[0], state.currentLine[1], w, h);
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
    state.elapsed += delta;
    if (state.elapsed >= state.nextLineAt && state.elapsed < state.duration - 5) {
      state.conversationIndex += 1;
      state.currentLine = state.conversation[state.conversationIndex % state.conversation.length];
      state.nextLineAt += 1.58 + Math.random() * 0.36;
      if (state.currentLine[0] === 'トキ助') playTone(380, 0.045);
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
      if (state.currentLine[0] === 'トキ助') playTone(430, 0.06);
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
      state.currentLine = ALERT_LINES[state.alertIndex];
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
