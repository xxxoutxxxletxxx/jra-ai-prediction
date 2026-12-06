import {
  DIVE_STYLES, HOLD_TAUNTS, calculateArtScore,
  pickDiveStyle, scoreStop
} from './engine.js?v=score-scale-15';
import { loadBest, saveBest } from './storage.js?v=score-scale-15';
import { getStage, STAGE_ALERT_LINES, STAGE_DIALOGUES } from './stages.js?v=audio-10';

const canvas = document.querySelector('#game-canvas');
let ctx = canvas.getContext('2d');
let portraitCanvas = false;
let viewportScale = 1;
let cameraZoom = 1;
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

const GAME = Object.freeze({
  width: 960, walkSpeed: 2, tauntSpeedMultiplier: 2,
  safeTime: 19, minTime: 17
});
const state = {
  mode: 'title', lastFrame: 0, elapsed: 0, walkElapsed: 0, duration: 19, conversation: [],
  introStarted: 0,
  conversationIndex: -1, nextLineAt: 0, currentLine: null, taunts: 0,
  tauntHoldActive: false, tauntQualifiedSeconds: 0, tauntLine: null, nextTauntLineAt: 0,
  stopRemaining: 0, divePresses: 0, diveQuickTimeActive: false,
  diveQuickTimeEndsAt: 0, diveLitButton: -1,
  diveStyle: 0, special: false, best: loadBest(), resultScore: 0,
  alertIndex: -1, nextAlertAt: 0, audio: null, soundOn: false,
  waveBuffer: null, waveSource: null, waveGain: null, waveLfo: null,
  diveSplashSoundPlayed: false,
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
  viewportScale = width / GAME.width;
  ctx.setTransform(viewportScale, 0, 0, viewportScale, 0, 0);
  const logicalHeight = height * GAME.width / width;
  portraitCanvas = logicalHeight > GAME.width;
  return { width: GAME.width, height: logicalHeight };
}

function getAudioContext() {
  state.audio ??= new AudioContext();
  if (state.audio.state === 'suspended') void state.audio.resume();
  return state.audio;
}

function disableSound(error, message) {
  console.warn(message, error);
  state.soundOn = false;
  soundToggle.textContent = 'OFF';
  soundToggle.setAttribute('aria-pressed', 'false');
  stopWaveAmbience();
}

function makeNoiseBuffer(audio, seconds) {
  const buffer = audio.createBuffer(1, Math.ceil(audio.sampleRate * seconds), audio.sampleRate);
  const samples = buffer.getChannelData(0);
  for (let index = 0; index < samples.length; index += 1) {
    samples[index] = Math.random() * 2 - 1;
  }
  return buffer;
}

function startWaveAmbience() {
  if (!state.soundOn || state.waveSource) return;
  try {
    const audio = getAudioContext();
    state.waveBuffer ??= makeNoiseBuffer(audio, 1.8);
    const source = audio.createBufferSource();
    const highpass = audio.createBiquadFilter();
    const lowpass = audio.createBiquadFilter();
    const gain = audio.createGain();
    const lfo = audio.createOscillator();
    const lfoDepth = audio.createGain();
    source.buffer = state.waveBuffer;
    source.loop = true;
    highpass.type = 'highpass';
    highpass.frequency.value = 90;
    lowpass.type = 'lowpass';
    lowpass.frequency.value = 950;
    gain.gain.setValueAtTime(0, audio.currentTime);
    gain.gain.setTargetAtTime(0.012, audio.currentTime, 0.45);
    lfo.frequency.value = 0.11;
    lfoDepth.gain.value = 0.005;
    source.connect(highpass).connect(lowpass).connect(gain).connect(audio.destination);
    lfo.connect(lfoDepth).connect(gain.gain);
    source.start();
    lfo.start();
    state.waveSource = source;
    state.waveGain = gain;
    state.waveLfo = lfo;
  } catch (error) {
    disableSound(error, '波の音を再生できませんでした。');
  }
}

function stopWaveAmbience() {
  if (!state.waveSource) return;
  const audio = state.audio;
  const source = state.waveSource;
  const gain = state.waveGain;
  const lfo = state.waveLfo;
  state.waveSource = null;
  state.waveGain = null;
  state.waveLfo = null;
  if (!audio) return;
  const now = audio.currentTime;
  gain.gain.cancelScheduledValues(now);
  gain.gain.setTargetAtTime(0, now, 0.08);
  lfo.stop(now + 0.3);
  source.stop(now + 0.35);
}

function playTone(frequency, duration = 0.13, type = 'square', volume = 0.035) {
  if (!state.soundOn) return;
  try {
    const audio = getAudioContext();
    const oscillator = audio.createOscillator();
    const gain = audio.createGain();
    oscillator.type = type;
    oscillator.frequency.setValueAtTime(frequency, audio.currentTime);
    gain.gain.setValueAtTime(volume, audio.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + duration);
    oscillator.connect(gain).connect(audio.destination);
    oscillator.start();
    oscillator.stop(audio.currentTime + duration);
  } catch (error) {
    disableSound(error, '効果音を再生できませんでした。');
  }
}

function playMumble(text, speaker) {
  if (!state.soundOn || !text) return;
  try {
    const audio = getAudioContext();
    const length = [...String(text).replace(/[\s、。！？!?…,.]/g, '')].length;
    const noteCount = Math.min(14, Math.max(3, Math.ceil(length * 0.62)));
    const spacing = Math.min(0.085, 0.72 / noteCount);
    const noteDuration = Math.min(0.08, spacing * 1.15);
    const basePitch = speaker === 'ペン太' ? 350 : speaker === 'トキ助' ? 445 : 535;
    const startAt = audio.currentTime;
    for (let index = 0; index < noteCount; index += 1) {
      const start = startAt + index * spacing;
      const pitch = basePitch * (0.78 + Math.random() * 0.52);
      const oscillator = audio.createOscillator();
      const filter = audio.createBiquadFilter();
      const gain = audio.createGain();
      oscillator.type = index % 4 === 0 ? 'triangle' : 'sine';
      oscillator.frequency.setValueAtTime(pitch, start);
      oscillator.frequency.linearRampToValueAtTime(pitch * (0.88 + Math.random() * 0.3), start + noteDuration * 0.55);
      filter.type = 'lowpass';
      filter.frequency.value = 1250;
      gain.gain.setValueAtTime(0.0001, start);
      gain.gain.linearRampToValueAtTime(0.009, start + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.0001, start + noteDuration);
      oscillator.connect(filter).connect(gain).connect(audio.destination);
      oscillator.start(start);
      oscillator.stop(start + noteDuration);
    }
  } catch (error) {
    disableSound(error, '会話音を再生できませんでした。');
  }
}

function playNoiseBurst(duration, volume, cutoffStart, cutoffEnd) {
  if (!state.soundOn) return;
  try {
    const audio = getAudioContext();
    const source = audio.createBufferSource();
    const filter = audio.createBiquadFilter();
    const gain = audio.createGain();
    source.buffer = makeNoiseBuffer(audio, duration);
    filter.type = 'lowpass';
    filter.frequency.setValueAtTime(cutoffStart, audio.currentTime);
    filter.frequency.exponentialRampToValueAtTime(cutoffEnd, audio.currentTime + duration);
    gain.gain.setValueAtTime(0.0001, audio.currentTime);
    gain.gain.linearRampToValueAtTime(volume, audio.currentTime + Math.min(0.04, duration * 0.2));
    gain.gain.exponentialRampToValueAtTime(0.0001, audio.currentTime + duration);
    source.connect(filter).connect(gain).connect(audio.destination);
    source.start();
    source.stop(audio.currentTime + duration);
  } catch (error) {
    disableSound(error, '環境音を再生できませんでした。');
  }
}

function playFallSound(stageId) {
  if (!state.soundOn) return;
  try {
    const audio = getAudioContext();
    const duration = stageId === 'lighthouse' ? 1.2 : stageId === 'beach' ? 0.85 : 0.58;
    const oscillator = audio.createOscillator();
    const gain = audio.createGain();
    const start = audio.currentTime;
    oscillator.type = stageId === 'beach' ? 'sine' : 'triangle';
    oscillator.frequency.setValueAtTime(stageId === 'lighthouse' ? 620 : 500, start);
    oscillator.frequency.exponentialRampToValueAtTime(115, start + duration);
    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.linearRampToValueAtTime(stageId === 'beach' ? 0.014 : 0.026, start + 0.05);
    gain.gain.exponentialRampToValueAtTime(0.0001, start + duration);
    oscillator.connect(gain).connect(audio.destination);
    oscillator.start(start);
    oscillator.stop(start + duration);
    playNoiseBurst(duration, stageId === 'beach' ? 0.007 : 0.014, 420, 1900);
  } catch (error) {
    disableSound(error, '落下音を再生できませんでした。');
  }
}

function playSplashSound() {
  if (!state.soundOn) return;
  playNoiseBurst(0.42, 0.065, 1700, 420);
  playTone(145, 0.24, 'sine', 0.04);
}

function startGame(stageId = state.stageId) {
  state.stageId = getStage(stageId).id;
  updateStageHeader();
  state.mode = state.stageId === 'lighthouse' ? 'intro' : 'playing';
  state.elapsed = 0;
  state.walkElapsed = 0;
  state.introStarted = performance.now();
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
  tauntButton.classList.toggle('hidden', state.mode === 'intro');
  overlay.classList.add('hidden');
  phaseLabel.textContent = state.mode === 'intro' ? '灯台にズーム中' : 'ロケ中';
  state.lastFrame = performance.now();
  playTone(620, 0.09);
}

function resultMood(score, isDive) {
  if (isDive) return score >= 180000 ? 'proud' : score >= 120000 ? 'happy' : 'sad';
  return score >= 70000 ? 'proud' : score >= 20000 ? 'happy' : 'sad';
}

function updateResultCast(card, score, isDive) {
  const mood = resultMood(score, isDive);
  const messages = {
    dike: isDive
      ? { sad: '止めそこねた……', happy: '落ち方、芸術的！', proud: '止める必要あった？' }
      : { sad: '止めそこねた……', happy: 'ええストップ！', proud: '完璧な止めっぷり！' },
    harbor: isDive
      ? { sad: 'イルカに完敗……', happy: 'イルカと接戦！', proud: '泳ぎ対決、まさかの勝利！' }
      : { sad: '間に合ったけど早かった……', happy: 'ええストップ！', proud: '完璧な止めっぷり！' },
    beach: { sad: 'カメさん、ありがとう……', happy: 'カメと無事に帰還！', proud: '救助の連携、完璧！' },
    lighthouse: { sad: '壁沿いに落ちた……', happy: '灯台ウォールライド！', proud: '空中演出、満点！' }
  };
  card.querySelector('.result-cast-message').textContent = messages[state.stageId][mood];
  drawResultCast(card.querySelector('.result-cast-canvas'), mood);
}

function drawResultCast(resultCanvas, mood) {
  const previousContext = ctx;
  const resultContext = resultCanvas.getContext('2d');
  resultContext.setTransform(1, 0, 0, 1, 0, 0);
  resultContext.clearRect(0, 0, resultCanvas.width, resultCanvas.height);
  ctx = resultContext;
  try {
    drawCharacter(44, 99, 'perry', 0, 0, mood);
    drawCharacter(132, 99, 'tokisuke', 0, 0, mood);
    drawCharacter(220, 99, 'penta', 0, 0, mood);
  } finally {
    ctx = previousContext;
  }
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
    <div class="result-cast">
      <canvas class="result-cast-canvas" width="264" height="112" aria-label="ペン太、トキ助、ペリーのリザルト表情"></canvas>
      <p class="result-cast-message"></p>
    </div>
    ${isDive && state.stageAssessment ? `<p class="stage-assessment">${state.stageAssessment}</p>` : ''}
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
  updateResultCast(resultCard, score, isDive);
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
  playMumble(state.tauntLine[1], state.tauntLine[0]);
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
      <div class="result-cast">
        <canvas class="result-cast-canvas" width="264" height="112" aria-label="ペン太、トキ助、ペリーのリザルト表情"></canvas>
        <p class="result-cast-message"></p>
      </div>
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
    updateResultCast(ceremonyCard, 0, true);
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
        updateResultCast(ceremonyCard, state.artResult.total, true);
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
  if (!state.diveSplashSoundPlayed) {
    state.diveSplashSoundPlayed = true;
    playSplashSound();
  }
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
  const worldScroll = progress * w * 0.2;
  for (let row = 0; row < 8; row++) {
    const y = horizon + 9 + row * h * 0.027;
    ctx.fillStyle = row % 2 ? 'rgba(255,255,255,.55)' : 'rgba(33,130,157,.33)';
    ctx.fillRect(-((time * 44 + row * 37 + worldScroll) % 116), y, w + 116, 2);
    for (let x = -50; x < w + 70; x += 116) {
      const waveX = x + ((time * 44 + row * 37 + worldScroll) % 116);
      ctx.fillRect(waveX, y + 6, 40 + (row % 3) * 8, 2);
    }
  }
  ctx.fillStyle = '#598b7e';
  ctx.fillRect(0, horizon - 7, w, 9);
  ctx.fillStyle = '#a6b2ae';
  ctx.fillRect(0, h * 0.72, w, h * 0.28);
  ctx.fillStyle = '#778984';
  ctx.fillRect(0, h * 0.72, w, 8);
  ctx.fillStyle = '#cbd3ca';
  for (let x = -32; x < w; x += 32) ctx.fillRect(x - (worldScroll % 32), h * 0.74, 16, 2);
  ctx.fillStyle = 'rgba(80, 99, 97, .22)';
  for (let x = 160; x < w; x += 192) ctx.fillRect(x - (worldScroll % 192), h * 0.76, 2, h * 0.24);
  const edgeX = getDikeEdgeX(w, progress);
  ctx.fillStyle = '#72c7d0';
  ctx.fillRect(edgeX, h * 0.72, w - edgeX, h * 0.28);
  for (let row = 0; row < 6; row++) {
    const y = h * 0.74 + row * h * 0.045;
    ctx.fillStyle = row % 2 ? 'rgba(255,255,255,.48)' : 'rgba(33,130,157,.3)';
    for (let x = edgeX + ((time * 44 + row * 37 + worldScroll) % 70); x < w + 60; x += 70) {
      ctx.fillRect(x, y, 34, 2);
    }
  }
  if (edgeX < w) {
    ctx.fillStyle = '#778984';
    ctx.fillRect(edgeX - 5, h * 0.72, 5, h * 0.28);
    ctx.fillStyle = '#cbd3ca';
    ctx.fillRect(edgeX - 7, h * 0.72, 11, 5);
    ctx.fillStyle = 'rgba(33, 54, 61, .2)';
    ctx.fillRect(edgeX + 1, h * 0.72, 4, h * 0.28);
  }

  const boatX = ((w + 130) - ((time * 24 + worldScroll * 0.45) % (w + 260)));
  drawBoat(boatX, horizon - 20);
  for (let i = 0; i < 3; i++) drawGull(((i * 320 + time * (14 + i * 4)) % (w + 60)) - 30, h * (0.18 + i * 0.07), time + i);
  drawDistantIsland(w, horizon, worldScroll * 0.38);
}

function getDikeEdgeX(w, progress) {
  const edgeTravel = portraitCanvas ? 0.48 * progress ** 0.36 : 0.6 * progress;
  return w * (1.12 - edgeTravel);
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
  const worldScroll = progress * w * (portraitCanvas ? 0.52 : 0.83);
  for (let row = 0; row < 8; row++) {
    const y = horizon + 18 + row * 15;
    ctx.fillStyle = row % 2 ? 'rgba(255,255,255,.46)' : 'rgba(16,91,117,.3)';
    for (let x = -50; x < w + 70; x += 112) {
      ctx.fillRect(x + ((time * 22 + row * 18 + worldScroll * 0.16) % 112), y, 42, 2);
    }
  }
  drawDistantIsland(w, horizon + 10, worldScroll * 0.1);
  const sway = Math.sin(time * 1.8) * 3;
  const pierEnd = w * 0.72 - worldScroll;
  const boatLeft = pierEnd;
  const boatRight = boatLeft + w * 0.62;
  const dockTop = h * 0.75;
  const deckTop = h * 0.67 + sway;
  ctx.fillStyle = '#9b7656';
  ctx.fillRect(0, dockTop, Math.max(0, pierEnd), h - dockTop);
  ctx.fillStyle = '#d7b98b';
  ctx.fillRect(0, dockTop - 8, Math.max(0, pierEnd), 10);
  for (let x = -45; x < pierEnd; x += 55) {
    ctx.fillStyle = x % 2 ? '#e8d0a6' : '#806747';
    ctx.fillRect(x - (worldScroll % 55), dockTop + 2, 3, h - dockTop);
  }

  ctx.fillStyle = '#f7f1df';
  ctx.beginPath();
  ctx.moveTo(boatLeft, deckTop);
  ctx.lineTo(boatRight, deckTop);
  ctx.lineTo(boatRight - 52, h * 0.79 + sway);
  ctx.lineTo(boatLeft + 26, h * 0.79 + sway);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = '#347a83';
  ctx.fillRect(boatLeft + 24, deckTop - 17, Math.max(0, boatRight - boatLeft - 84), 17);
  ctx.fillStyle = '#c95848';
  ctx.fillRect(boatLeft + 85, deckTop - 33, 54, 16);
  ctx.fillStyle = '#fff8e6';
  ctx.fillRect(boatLeft + 96, deckTop - 30, 13, 9);
  ctx.fillStyle = '#d7b98b';
  const bridgeWidthScale = 2;
  const dockBridgeCenterX = pierEnd - 16.5;
  const dockBridgeCenterY = dockTop - 3;
  const boatBridgeCenterX = pierEnd + 43;
  ctx.beginPath();
  ctx.moveTo(dockBridgeCenterX - 7.5 * bridgeWidthScale, dockBridgeCenterY - 5 * bridgeWidthScale);
  ctx.lineTo(boatBridgeCenterX - 10 * bridgeWidthScale, deckTop);
  ctx.lineTo(boatBridgeCenterX + 10 * bridgeWidthScale, deckTop);
  ctx.lineTo(dockBridgeCenterX + 7.5 * bridgeWidthScale, dockBridgeCenterY + 5 * bridgeWidthScale);
  ctx.closePath();
  ctx.fill();

  ctx.strokeStyle = '#e5c27e';
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(20 - worldScroll * 0.25, h * 0.9);
  ctx.bezierCurveTo(w * 0.22 - worldScroll * 0.25, h * 0.84, w * 0.17 - worldScroll * 0.25, h * 0.96, w * 0.39 - worldScroll * 0.25, h * 0.91);
  ctx.stroke();
  for (let i = 0; i < 4; i++) {
    const x = w * (0.1 + i * 0.16) - worldScroll;
    const y = dockTop - 34 + (i % 2) * 8;
    if (x < -55 || x > w + 20) continue;
    ctx.fillStyle = '#f1ead7';
    ctx.fillRect(x, y, 39, 28);
    ctx.fillStyle = '#d8d2c2';
    ctx.fillRect(x + 3, y + 3, 33, 5);
    ctx.fillStyle = '#58616a';
    ctx.fillRect(x + 8, y + 14, 18, 5);
    if (i % 2 === 0) drawFish(x + 18, y + 12, 0.6, '#f3d16f');
  }
  for (let i = 0; i < 3; i++) drawGull(((i * 350 + time * (18 + i * 4)) % (w + 60)) - 30, h * (0.17 + i * 0.07), time + i);
  if (progress > 0.45) {
    for (let i = 0; i < 5; i++) {
      const x = w * (0.82 + i * 0.06) - worldScroll;
      if (x < -20 || x > w + 20) continue;
      const bounce = Math.max(0, Math.sin(time * 8 + i * 1.7)) * 18;
      ctx.fillStyle = '#f3d16f';
      ctx.beginPath();
      ctx.ellipse(x, deckTop - 8 - bounce, 9, 5, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(x + 7, deckTop - 8 - bounce);
      ctx.lineTo(x + 13, deckTop - 10 - bounce);
      ctx.lineTo(x + 8, deckTop - 5 - bounce);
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
  const shoreX = getBeachShoreX(w, progress);
  const slope = Math.max(0, Math.min(1, (progress - 0.58) / 0.3));
  const shoreY = h * 0.68 + slope * h * 0.2 + Math.sin(time * 1.7) * 2;
  ctx.fillStyle = '#eccb93';
  ctx.beginPath();
  ctx.moveTo(0, h * 0.68);
  ctx.lineTo(shoreX, shoreY);
  ctx.lineTo(shoreX, h);
  ctx.lineTo(0, h);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = '#439fae';
  ctx.beginPath();
  ctx.moveTo(shoreX, shoreY);
  ctx.lineTo(w, h * 0.68);
  ctx.lineTo(w, h);
  ctx.lineTo(shoreX, h);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = '#fff0c9';
  ctx.fillRect(shoreX - 1, shoreY - 4, w - shoreX + 1, 7);
  ctx.fillStyle = '#d9b77f';
  for (let x = -30; x < Math.min(w, shoreX); x += 48) {
    const groundY = h * 0.68 + slope * h * 0.2 * (x / Math.max(shoreX, 1));
    ctx.fillRect(x - ((progress * w * 0.12) % 48), groundY + 45 + (x % 3) * 5, 18, 2);
  }
  for (let i = 0; i < 6; i++) {
    const x = 60 + i * 145 - progress * w * 0.34;
    if (x < -30 || x > shoreX) continue;
    const y = h * (0.76 + (i % 3) * 0.055) + slope * h * 0.12 * (x / Math.max(shoreX, 1));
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
  ctx.moveTo(w * 0.12 - progress * w * 0.34, h * 0.87);
  ctx.lineTo(w * 0.26 - progress * w * 0.34, h * 0.82);
  ctx.lineTo(w * 0.34 - progress * w * 0.34, h * 0.85);
  ctx.stroke();
  for (let i = 0; i < 4; i++) drawGull(((i * 280 + time * (12 + i * 3)) % (w + 60)) - 30, h * (0.2 + i * 0.06), time + i);
  const footprintCount = Math.min(20, Math.floor(progress * 25));
  ctx.fillStyle = 'rgba(141,105,66,.42)';
  for (let i = 0; i < footprintCount; i++) {
    const x = w * 0.55 - progress * w * 0.5 + i * 11;
    const y = h * 0.79 + (i % 2) * 9;
    ctx.fillRect(x, y, 5, 3);
  }
}

function getBeachShoreX(w, progress) {
  return w * (portraitCanvas ? 0.72 - progress * 0.24 : 1.12 - progress * 0.64);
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
  const towerX = w * (0.67 - progress * 0.15);
  const deckY = towerTop + 90;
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
  ctx.fillRect(towerX - 132, deckY - 8, 264, 12);
  ctx.fillStyle = '#566d78';
  ctx.fillRect(towerX - 128, deckY - 28, 4, 20);
  ctx.fillRect(towerX + 124, deckY - 28, 4, 20);
  ctx.fillRect(towerX - 128, deckY - 28, 256, 3);
  ctx.fillStyle = '#f9f0d8';
  for (let step = 0; step < 12; step++) {
    const x = towerX - 150 + step * 11;
    const y = towerBottom - step * 22;
    ctx.fillRect(x, y, 48, 4);
    ctx.fillRect(x + 42, y - 16, 4, 20);
  }
  ctx.fillStyle = '#b89c70';
  ctx.beginPath();
  ctx.moveTo(towerX - 58, towerBottom - 2);
  ctx.lineTo(towerX + 58, towerBottom - 2);
  ctx.lineTo(towerX + 250, h);
  ctx.lineTo(towerX - 250, h);
  ctx.closePath();
  ctx.fill();
  for (let i = 0; i < 3; i++) drawGull(((i * 340 + time * (17 + i * 4)) % (w + 50)) - 25, h * (0.15 + i * 0.08), time + i);
}

function drawLighthouseIntroCast(w, h, time, progress) {
  const towerX = w * (0.67 - progress * 0.15);
  const deckY = h * 0.23 - progress * h * 0.18 + 90;
  const scale = (0.36 + progress * 0.64) * (portraitCanvas ? 1 + progress * 0.3 : 1);
  ctx.save();
  ctx.translate(towerX, deckY);
  ctx.scale(scale, scale);
  drawCharacter(-61, 29, 'perry', time, 0);
  drawCharacter(-12, 29, 'tokisuke', time, 0);
  drawCharacter(38, 29, 'penta', time, 0);
  ctx.restore();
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

function drawDistantIsland(w, horizon, scroll = 0) {
  const offset = scroll % w;
  for (const shift of [-offset, w - offset]) {
    ctx.fillStyle = '#8bad9d';
    ctx.beginPath();
    ctx.moveTo(shift, horizon - 4);
    ctx.lineTo(shift, horizon - 25);
    ctx.lineTo(shift + w * 0.12, horizon - 36);
    ctx.lineTo(shift + w * 0.23, horizon - 12);
    ctx.lineTo(shift + w * 0.34, horizon - 28);
    ctx.lineTo(shift + w * 0.48, horizon - 5);
    ctx.fill();
  }
}

function pixel(x, y, width, height, color) {
  ctx.fillStyle = color;
  ctx.fillRect(Math.round(x), Math.round(y), width, height);
}

const SPRITE_PIXEL_SIZE = 1.25;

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
      const color = row === rows - 1 || column === 0 ? palette[2]
        : row === 0 || column === columns - 1 ? palette[1]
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
      const color = radius > 0.84 ? palette[2]
        : dy > 0.55 ? palette[3]
          : dy < -0.5 && dx < -0.25 ? palette[1]
            : palette[0];
      finePixel(x + column * cellWidth, y + row * cellHeight, cellWidth, cellHeight, color);
    }
  }
}

function drawCharacter(x, ground, kind, time, panic = 0, pose = 'walk', diveProgress = 0, characterScale = 1) {
  const phase = kind === 'penta' ? 0 : kind === 'tokisuke' ? 1 : 2;
  const step = pose === 'walk' ? Math.sin(time * (8 + panic * 9) + phase) : 0;
  const bob = pose === 'walk' ? Math.round(Math.sin(time * 8 + phase) * 2) : 0;
  const falling = pose === 'fall';
  const wallSliding = pose === 'wallslide';
  const moodWingLift = pose === 'sad' ? -9 : pose === 'happy' ? 8 : pose === 'proud' ? 5 : 0;
  const spriteScale = characterScale * (portraitCanvas ? 1.12 : 1);
  const anchorY = ground - 29 * spriteScale + bob * spriteScale + (falling
    ? (-Math.sin(diveProgress * Math.PI) * 38 + diveProgress ** 2 * 65) * spriteScale
    : wallSliding ? Math.sin(diveProgress * Math.PI * 5) * 3 * spriteScale
      : pose === 'sad' ? 3 * spriteScale : 0);
  const rotation = falling ? diveProgress * Math.PI * 2.5
    : wallSliding ? Math.sin(diveProgress * Math.PI * 5) * 0.16
      : pose === 'sad' ? (kind === 'penta' ? 0.1 : -0.07) : 0;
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
  ctx.scale(spriteScale, spriteScale);

  if (kind === 'penta') {
    drawFineBlock(-14, 20 + Math.max(0, footLift), 12, 6, ['#e7bf69', '#e9c777', '#c49e50']);
    drawFineBlock(3, 20 + Math.max(0, -footLift), 12, 6, ['#e7bf69', '#e9c777', '#c49e50']);
    drawFineOval(-25, -5 - moodWingLift + Math.round(step * 5), 10, 19, ['#71819a', '#7989a1', '#5a6c85', '#53647a']);
    drawFineOval(15, -5 - moodWingLift - Math.round(step * 5), 10, 19, ['#71819a', '#7989a1', '#5a6c85', '#53647a']);
    drawFineOval(-19, -10, 38, 31, ['#71819a', '#7989a1', '#5a6c85', '#53647a']);
    drawFineOval(-15, -30, 30, 25, ['#71819a', '#7989a1', '#5a6c85', '#53647a']);
    drawFineOval(-13, -8, 26, 27, ['#f2ede1', '#f4f0e7', '#dfd9cd', '#d8d1c5']);
    drawFineOval(-14, -24, 28, 17, ['#f2ede1', '#f4f0e7', '#dfd9cd', '#d8d1c5']);
    drawFineOval(-11, -20, 7, 9, ['#344052', '#344052', '#283345', '#283345']);
    drawFineOval(4, -20, 7, 9, ['#344052', '#344052', '#283345', '#283345']);
    finePixel(-9, -18, 2, 2, '#fffaf0');
    finePixel(6, -18, 2, 2, '#fffaf0');
    finePixel(-15, -8, 3, 2, '#e7aaa4');
    finePixel(11, -8, 3, 2, '#e7aaa4');
    p(-2, -9, 7, 5, '#e5b85e');
    drawFineBlock(-21, -3, 42, 7, ['#6c7d98', '#7888a1', '#586b85']);
    drawFineBlock(-3, 2, 9, 10, ['#6c7d98', '#7888a1', '#586b85']);
    drawFineBlock(3, 8, 6, 5, ['#7a8aa0', '#8694a7', '#65758d']);
  } else if (kind === 'tokisuke') {
    const wingLift = Math.round(panic * 10) + moodWingLift;
    drawFineBlock(-13, 20 + Math.max(0, footLift), 11, 6, ['#e4bc6c', '#e9c87a', '#bf9850']);
    drawFineBlock(3, 20 + Math.max(0, -footLift), 11, 6, ['#e4bc6c', '#e9c87a', '#bf9850']);
    drawFineOval(-23, -5 - wingLift + Math.round(step * 5), 10, 17, ['#f1ece2', '#f4f0e8', '#ded8ce', '#d3cdc3']);
    drawFineOval(14, -5 - wingLift - Math.round(step * 5), 10, 17, ['#f1ece2', '#f4f0e8', '#ded8ce', '#d3cdc3']);
    drawFineOval(-18, -13, 36, 34, ['#f1ece2', '#f4f0e8', '#ded8ce', '#d3cdc3']);
    drawFineOval(-16, -25, 32, 23, ['#f1ece2', '#f4f0e8', '#ded8ce', '#d3cdc3']);
    drawFineBlock(-10, -34, 8, 12, ['#dc929b', '#e09aa2', '#c27481']);
    drawFineBlock(-3, -39, 8, 17, ['#dc929b', '#e09aa2', '#c27481']);
    drawFineBlock(4, -35, 9, 12, ['#dc929b', '#e09aa2', '#c27481']);
    drawFineBlock(12, -14, 13, 7, ['#e7bd69', '#ebc577', '#c19b50']);
    drawFineBlock(17, -8, 9, 5, ['#d89b55', '#dfa962', '#b47c3e']);
    p(-10, -17, 4, 6, '#353d4c');
    p(4, -17, 4, 6, '#353d4c');
    p(-14, -8, 5, 3, '#e3a2a3');
    p(8, -8, 5, 3, '#e3a2a3');
    drawFineBlock(-20, -3, 40, 7, ['#cf8791', '#d38e98', '#ae6875']);
    drawFineBlock(4, 2, 8, 10, ['#cf8791', '#d38e98', '#ae6875']);
    p(-22, 1, 9, 5, '#e8c1c3');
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
    const wingLift = Math.round(panic * 12) + moodWingLift;
    drawFineBlock(-13, 20 + Math.max(0, footLift), 11, 6, ['#e2bb68', '#e8c776', '#bd9650']);
    drawFineBlock(4, 20 + Math.max(0, -footLift), 11, 6, ['#e2bb68', '#e8c776', '#bd9650']);
    drawFineOval(-23, -4 - wingLift + Math.round(step * 5), 10, 18, ['#f1ece2', '#f4f0e8', '#ded8ce', '#d3cdc3']);
    drawFineOval(14, -4 - wingLift - Math.round(step * 5), 10, 18, ['#f1ece2', '#f4f0e8', '#ded8ce', '#d3cdc3']);
    drawFineOval(-18, -12, 36, 33, ['#f1ece2', '#f4f0e8', '#ded8ce', '#d3cdc3']);
    drawFineOval(-16, -29, 32, 24, ['#f1ece2', '#f4f0e8', '#ded8ce', '#d3cdc3']);
    drawFineOval(-11, -24, 23, 16, ['#f1ece2', '#f4f0e8', '#ded8ce', '#d3cdc3']);
    p(-8, -21, 4, 6, '#353d4c');
    p(-6, -20, 2, 2, '#fff');
    drawFineBlock(8, -18, 27, 9, ['#d69d5d', '#ddaa68', '#b88049']);
    drawFineBlock(12, -10, 25, 10, ['#e6c16c', '#ebca79', '#c2a052']);
    drawFineBlock(15, -5, 18, 4, ['#d8a957', '#dfb563', '#b68c46']);
    drawFineBlock(-13, -4, 26, 7, ['#7484a1', '#7d8ca6', '#5c6e8a']);
    drawFineOval(-10, 2, 20, 17, ['#7484a1', '#7d8ca6', '#5c6e8a', '#536681']);
    drawFineBlock(-16, 8, 12, 9, ['#637796', '#71839e', '#4f6481']);
    drawFineBlock(4, 7, 10, 6, ['#8190a9', '#8997ad', '#687b98']);
    finePixel(-7, -19, 1.5, 1.5, '#fffdf5');
    finePixel(18, -16, 1.5, 1.5, '#c57931');
    finePixel(23, -16, 1.5, 1.5, '#c57931');
    finePixel(-8, 7, 2.5, 1.5, '#91a4cc');
    finePixel(-3, 12, 2.5, 1.5, '#91a4cc');
    finePixel(4, 11, 2.5, 1.5, '#91a4cc');
  }

  const featherColor = kind === 'penta' ? '#8996a9' : '#ded9d1';
  finePixel(-22.5, -1, 2.5, 1.25, featherColor);
  finePixel(20, 1, 2.5, 1.25, featherColor);

  if (pose === 'sad') {
    finePixel(-12, -10, 4, 9, '#77cde4');
    finePixel(8, -10, 4, 9, '#77cde4');
    p(-6, 2, 12, 3, '#8e5861');
  } else if (pose === 'happy') {
    p(-5, 0, 10, 3, '#d75d69');
    p(-15, -7, 4, 2, '#f4a1a1');
    p(11, -7, 4, 2, '#f4a1a1');
  } else if (pose === 'proud') {
    ctx.fillStyle = '#ffd45f';
    ctx.beginPath();
    ctx.moveTo(0, -50);
    for (let point = 1; point < 10; point++) {
      const angle = -Math.PI / 2 + point * Math.PI / 5;
      const radius = point % 2 ? 5 : 10;
      ctx.lineTo(Math.cos(angle) * radius, -50 + Math.sin(angle) * radius);
    }
    ctx.closePath();
    ctx.fill();
    p(-18, -13, 5, 3, '#f6d46e');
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

function drawSpeech(x, y, name, text, w, h, tailUp = false) {
  if (!text) return;
  ctx.font = 'bold 15px "Hiragino Kaku Gothic ProN", "Yu Gothic", Meiryo, sans-serif';
  const transform = ctx.getTransform();
  const viewLeft = Math.max(0, -transform.e / transform.a);
  const viewRight = Math.min(w, (ctx.canvas.width - transform.e) / transform.a);
  const viewWidth = viewRight - viewLeft;
  const maxWidth = Math.min(290, w * 0.39, viewWidth - 20);
  const measured = Math.min(ctx.measureText(text).width + 25, maxWidth);
  const boxW = Math.min(maxWidth, Math.max(115, measured));
  const boxH = 43;
  const pointerX = Math.max(viewLeft + 7, Math.min(viewRight - 7, x));
  const left = Math.max(viewLeft + 10, Math.min(viewRight - boxW - 10, pointerX - boxW / 2));
  const top = tailUp
    ? Math.min((ctx.canvas.height - transform.f) / transform.d - boxH - 10, y + 18)
    : Math.max(75, y - boxH - 18);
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
  ctx.moveTo(pointerX - 5, tailUp ? top : top + boxH - 1);
  ctx.lineTo(pointerX + 5, tailUp ? top : top + boxH - 1);
  ctx.lineTo(pointerX, tailUp ? top - 8 : top + boxH + 7);
  ctx.fill();
}

function drawCaption(w, h, text, danger = false) {
  if (!text) return;
  ctx.save();
  if (cameraZoom > 1) ctx.setTransform(viewportScale, 0, 0, viewportScale, 0, 0);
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
  ctx.restore();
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

function drawDolphin(x, y, scale = 1, tint = '#83cbd2') {
  ctx.fillStyle = tint;
  ctx.beginPath();
  ctx.ellipse(x, y, 23 * scale, 9 * scale, -0.08, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(x + 18 * scale, y);
  ctx.lineTo(x + 32 * scale, y - 10 * scale);
  ctx.lineTo(x + 29 * scale, y + 9 * scale);
  ctx.closePath();
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(x - 4 * scale, y - 7 * scale);
  ctx.lineTo(x + 5 * scale, y - 18 * scale);
  ctx.lineTo(x + 10 * scale, y - 6 * scale);
  ctx.closePath();
  ctx.fill();
  ctx.beginPath();
  ctx.moveTo(x + 4 * scale, y + 4 * scale);
  ctx.lineTo(x + 15 * scale, y + 13 * scale);
  ctx.lineTo(x - 1 * scale, y + 8 * scale);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = '#263d55';
  ctx.fillRect(x + 11 * scale, y - 3 * scale, 2 * scale, 2 * scale);
  ctx.fillStyle = '#f4ffff';
  ctx.fillRect(x + 28 * scale, y - 2 * scale, 4 * scale, 2 * scale);
}

function drawTurtle(x, y, scale = 1) {
  ctx.fillStyle = '#69a96e';
  ctx.beginPath();
  ctx.ellipse(x, y, 31 * scale, 13 * scale, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#d1a96b';
  ctx.beginPath();
  ctx.ellipse(x - 2 * scale, y - 4 * scale, 23 * scale, 15 * scale, 0, Math.PI, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#946e48';
  ctx.lineWidth = Math.max(1, 2 * scale);
  ctx.beginPath();
  ctx.moveTo(x - 15 * scale, y - 9 * scale);
  ctx.lineTo(x - 3 * scale, y - 18 * scale);
  ctx.lineTo(x + 11 * scale, y - 9 * scale);
  ctx.stroke();
  ctx.fillStyle = '#79bd79';
  for (const side of [-1, 1]) {
    ctx.beginPath();
    ctx.ellipse(x + side * 19 * scale, y + 9 * scale, 12 * scale, 5 * scale, side * 0.35, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.beginPath();
  ctx.ellipse(x + 29 * scale, y - 1 * scale, 10 * scale, 8 * scale, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.fillStyle = '#263d47';
  ctx.fillRect(x + 31 * scale, y - 4 * scale, 2 * scale, 2 * scale);
  ctx.fillStyle = '#fff';
  ctx.fillRect(x + 32 * scale, y - 4 * scale, 1 * scale, 1 * scale);
}

function drawBeachWalkWater(w, h, x, ground, progress, time, shoreX) {
  const submerge = Math.max(0, Math.min(1, (progress - 0.58) / 0.42));
  if (submerge <= 0 || shoreX > x + 20) return;
  const surface = ground + 8 - submerge * 64;
  ctx.fillStyle = 'rgba(47,151,171,.86)';
  ctx.fillRect(shoreX, surface, w - shoreX, h - surface);
  ctx.fillStyle = '#d7faf1';
  for (let wave = 0; wave < 5; wave++) {
    ctx.fillRect(shoreX + ((time * 24 + wave * 69) % Math.max(1, w - shoreX)), surface + wave * 7, 24, 2);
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
  const grand = state.divePresses >= 8;
  const dolphinCount = 2 + quality + (grand ? 3 : 0);
  const pentaX = w * 0.51;
  const surface = h * 0.67;
  drawCharacter(w * 0.22, h * 0.76, 'perry', time, 0.8);
  drawCharacter(w * 0.29, h * 0.76, 'tokisuke', time, 1);

  for (let i = 0; i < dolphinCount; i++) {
    const lane = i % 3;
    const cycle = (time * (0.12 + lane * 0.015) + i * 0.29) % 1;
    const x = w * (0.04 + cycle * 0.94);
    const y = surface + 25 + lane * 25 + Math.sin(time * 5 + i) * 5;
    drawDolphin(x, y, i === 0 ? 1 : 0.72, i % 2 ? '#83cbd2' : '#a2d9d4');
    if (progress < 0.5 && Math.sin(time * 5 + i) > 0.82) {
      drawSplash(w, h, x, y - 10, 0.38, 0.45);
    }
  }

  if (progress < 0.24) {
    const leap = progress / 0.24;
    drawCharacter(pentaX, h * 0.73 - Math.sin(leap * Math.PI) * 45, 'penta', time, 0, leap > 0.25 ? 'fall' : 'walk', leap);
    drawSplash(w, h, pentaX, surface + 4, leap, 0.8);
  } else {
    const race = Math.min(1, (progress - 0.24) / 0.62);
    const dolphinY = surface + 18 + Math.sin(time * 4) * 4;
    drawDolphin(pentaX - 10, dolphinY, 1.05, '#74bfcc');
    drawCharacter(pentaX - 30, dolphinY - 5, 'penta', time, 0, progress > 0.86 ? 'proud' : 'happy');
    ctx.strokeStyle = grand ? '#ffe4a0' : 'rgba(255,255,255,.65)';
    ctx.lineWidth = grand ? 5 : 2;
    ctx.beginPath();
    ctx.moveTo(pentaX - 115 - race * 70, dolphinY + 13);
    ctx.lineTo(pentaX - 55, dolphinY + 13);
    ctx.stroke();
    if (progress > 0.72) {
      const finishX = w * 0.84;
      ctx.fillStyle = '#fff4d3';
      ctx.fillRect(finishX, h * 0.51, 5, h * 0.18);
      ctx.fillStyle = '#df6158';
      ctx.fillRect(finishX, h * 0.51, 68, 18);
      if (grand) {
        for (let i = 0; i < 12; i++) {
          pixel((i * 73 + Math.floor(time * 35)) % w, (i * 37 + Math.floor(time * 19)) % Math.max(1, Math.floor(h * 0.7)), 4, 5, i % 2 ? '#ffe078' : '#fff');
        }
      }
    }
  }
  if (progress > 0.58) {
    drawCaption(w, h, progress > 0.88 && grand ? 'ペン太、イルカに勝った！？' : 'イルカとの泳ぎ対決');
  }
}

function drawBeachFinale(w, h, time, progress) {
  const x = w * 0.52;
  const shoreX = w * 0.48;
  const waterline = h * 0.67;
  ctx.fillStyle = '#439fae';
  ctx.fillRect(shoreX, waterline, w - shoreX, h - waterline);
  ctx.fillStyle = '#eccb93';
  ctx.beginPath();
  ctx.moveTo(0, h * 0.68);
  ctx.lineTo(shoreX, h * 0.84);
  ctx.lineTo(shoreX, h);
  ctx.lineTo(0, h);
  ctx.closePath();
  ctx.fill();
  ctx.fillStyle = '#fff0c9';
  ctx.fillRect(shoreX, waterline - 4, w - shoreX, 7);

  if (progress < 0.43) {
    drawCharacter(portraitCanvas ? w * 0.32 : w * 0.2, h * 0.77, 'perry', time, 0.5);
    drawCharacter(portraitCanvas ? w * 0.42 : w * 0.28, h * 0.77, 'tokisuke', time, 0.6);
    const submerge = Math.min(1, progress / 0.43);
    const sinkingGround = h * (0.71 + submerge * 0.23);
    drawCharacter(x, sinkingGround, 'penta', time, 0, 'walk');
    ctx.fillStyle = 'rgba(47,151,171,.9)';
    ctx.fillRect(shoreX, waterline, w - shoreX, h - waterline);
    ctx.fillRect(x - 25, waterline, 50, h - waterline);
    ctx.fillStyle = '#d7faf1';
    for (let wave = 0; wave < 6; wave++) {
      ctx.fillRect(shoreX + ((time * 24 + wave * 69) % Math.max(1, w - shoreX)), waterline + wave * 7, 24, 2);
    }
    if (progress > 0.32) drawCaption(w, h, '……妙に静かな時間');
    return;
  }

  const rescue = Math.max(0, Math.min(1, (progress - 0.43) / 0.48));
  const turtleY = h * (1.12 - rescue * 0.42);
  drawTurtle(x - 4, turtleY, 1.15);
  const helpers = Math.floor(state.stageQuality / 2);
  for (let i = 0; i < helpers; i++) {
    const side = i % 2 ? 1 : -1;
    drawTurtle(x + side * (55 + Math.floor(i / 2) * 34), turtleY + 13, 0.48);
  }
  if (rescue < 0.84) {
    drawCharacter(portraitCanvas ? w * 0.32 : w * 0.2, h * 0.77, 'perry', time, 0.5);
    drawCharacter(portraitCanvas ? w * 0.42 : w * 0.28, h * 0.77, 'tokisuke', time, 0.6);
    drawCharacter(x - 12, turtleY - 14, 'penta', time, 0, rescue > 0.55 ? 'happy' : 'walk');
    if (progress > 0.57) drawCaption(w, h, `カメが救助中${helpers ? `（仲間 ${helpers}匹）` : ''}`);
  } else {
    const landX = portraitCanvas ? w * 0.5 : w * 0.41;
    const ground = h * 0.77;
    drawCharacter(landX, ground, 'penta', time, 0, 'happy');
    drawCharacter(landX - (portraitCanvas ? 105 : 58), ground, 'tokisuke', time, 0, 'happy');
    drawCharacter(landX - (portraitCanvas ? 210 : 112), ground, 'perry', time, 0, 'happy');
    drawCaption(w, h, 'カメに迷惑かけんな！');
  }
}

function drawLighthouseFinale(w, h, time, progress) {
  const grand = state.divePresses >= 8;
  drawLighthouseBackground(w, h, time, 0);
  const towerX = w * 0.67;
  const deckY = h * 0.23 + 90;
  const slide = Math.min(1, progress / 0.76);
  const wallX = towerX + 52;
  drawCharacter(towerX - 56, deckY, 'perry', time, 1);
  drawCharacter(towerX - 8, deckY, 'tokisuke', time, 1);

  ctx.strokeStyle = grand ? '#ffe4a0' : '#f5f0df';
  ctx.lineWidth = grand ? 7 : 4;
  ctx.beginPath();
  ctx.moveTo(wallX - 5, deckY + 18);
  ctx.lineTo(wallX + 3, h * 0.72);
  ctx.stroke();
  const pentaY = deckY + slide * h * 0.42;
  if (progress < 0.89) {
    drawCharacter(wallX, pentaY + 29, 'penta', time, 0, 'wallslide', slide);
    for (let i = 0; i < (grand ? 8 : 3); i++) {
      const sparkX = wallX + Math.sin(time * 5 + i) * (14 + i * 2);
      const sparkY = pentaY - (i * 31 + Math.floor(time * 16) % 31);
      pixel(sparkX, sparkY, 4, 4, grand && i % 2 ? '#f6a8e8' : '#fff1a8');
    }
    if (progress > 0.3) drawCaption(w, h, '灯台の壁をすべり落ちる！');
  }
  const seaX = wallX + 24;
  if (progress > 0.76) {
    const splash = Math.min(1, (progress - 0.76) / 0.15);
    drawSplash(w, h, seaX, h * 0.76, splash, grand ? 1.65 : 1);
  }
  if (progress > 0.89) {
    ctx.fillStyle = '#f0d477';
    ctx.beginPath();
    ctx.ellipse(seaX, h * 0.76, 33, 10, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#fff2bb';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.ellipse(seaX, h * 0.73, 33, 8, 0, 0, Math.PI * 2);
    ctx.stroke();
    drawCharacter(seaX, h * 0.76, 'penta', time, 0, grand ? 'proud' : 'happy');
    if (grand) {
      for (let i = 0; i < 18; i++) {
        const fx = (i * 73 + Math.floor(time * 42)) % w;
        const fy = (i * 37 + Math.floor(time * 25)) % Math.max(1, Math.floor(h * 0.8));
        pixel(fx, fy, 4, 5, i % 2 ? '#ffe078' : '#fff');
      }
    }
    drawCaption(w, h, grand ? '灯台ウォールライド、満点！' : '浮き輪で無事帰還');
  }
}

function prepareStageAssessment() {
  if (state.stageId === 'dike') return;
  const label = getStage(state.stageId).assessment;
  const flow = (state.taunts * 0.58) + (state.conversationIndex >= 4 ? 0.65 : 0) + Math.random() * 1.25;
  state.stageQuality = Math.max(0, Math.min(3, Math.floor(flow)));
  if (state.stageId === 'harbor') {
    const results = ['イルカに完敗', '水しぶき賞', '鼻先の接戦', 'まさかの一着！'];
    state.stageAssessment = `${label}：${results[state.stageQuality]}`;
  } else if (state.stageId === 'beach') {
    const rescues = ['甲羅でひと休み', '無事に救助', '仲間も加勢', '大救助隊が出動'];
    state.stageAssessment = `${label}：${rescues[state.stageQuality]}`;
  } else {
    const ratings = ['一回転', 'なかなかの二回転', '鳥との編隊飛行', '虹色三回転・満点級'];
    state.stageAssessment = `${label}：${ratings[state.stageQuality]}`;
  }
}

function render(time) {
  const { width: w, height: h } = dimensions();
  const stage = getStage(state.stageId);
  const closeGameplayCamera = state.mode === 'playing' || state.mode === 'stopping';
  cameraZoom = state.mode === 'title' || state.mode === 'intro'
    ? 1
    : closeGameplayCamera ? 2.3 : 1.4;
  const elapsed = state.mode === 'playing' || state.mode === 'stopping'
    ? state.elapsed
    : state.mode === 'title' ? 0 : state.elapsed;
  const walkProgress = Math.min(1, state.walkElapsed / state.duration);

  if (state.stageId === 'lighthouse' && state.mode === 'intro') {
    const introProgress = Math.max(0, Math.min(1, (time * 1000 - state.introStarted) / 2400));
    drawLighthouseBackground(w, h, time, introProgress);
    drawLighthouseIntroCast(w, h, time, introProgress);
    drawCaption(w, h, introProgress < 0.65 ? '灯台のてっぺんへズーム！' : 'さあ、展望台ロケ開始');
    return;
  }

  ctx.save();
  if (cameraZoom > 1) {
    const focusY = h * (state.stageId === 'lighthouse' ? 0.02 : 0.73);
    const focusX = closeGameplayCamera
      ? portraitCanvas
        ? state.stageId === 'beach' ? w * 0.55 : w / 2
        : (cameraZoom * (w / 2 - 104) - w * 0.1) / (cameraZoom - 1)
      : w / 2;
    ctx.translate(focusX, focusY);
    ctx.scale(cameraZoom, cameraZoom);
    ctx.translate(-focusX, -focusY);
  }

  if (state.stageId === 'dike') drawBackground(w, h, elapsed, walkProgress);
  else if (state.stageId === 'harbor') drawHarborBackground(w, h, elapsed, walkProgress);
  else if (state.stageId === 'beach') drawBeachBackground(w, h, elapsed, walkProgress);
  else drawLighthouseBackground(w, h, elapsed, state.mode === 'title' ? 0 : 1);
  const pentaX = portraitCanvas
    ? w * (state.stageId === 'lighthouse' ? 0.6 : 0.65)
    : w * 0.5;
  let ground = h * 0.78;
  if (state.stageId === 'harbor') {
    const boarding = Math.max(0, Math.min(1, (walkProgress - 0.25) / 0.2));
    ground = h * (0.75 - boarding * 0.08) + Math.sin(time * 1.8) * boarding * 3;
  } else if (state.stageId === 'beach') {
    const shoreX = getBeachShoreX(w, walkProgress);
    const slope = Math.max(0, Math.min(1, (walkProgress - 0.58) / 0.3));
    const slopeAtPenta = Math.max(0, Math.min(1, pentaX / Math.max(shoreX, 1)));
    ground = h * 0.68 + slope * h * 0.2 * slopeAtPenta;
  } else if (state.stageId === 'lighthouse') {
    ground = h * 0.05 + 90;
  }
  const panic = state.mode === 'playing' ? Math.max(0, 1 - (state.duration - state.walkElapsed) / 5) : 0;
  const diveProgress = state.mode === 'diving'
    ? Math.max(0, Math.min(1, (time * 1000 - state.diveStarted) / stage.finaleDuration))
    : 0;
  const edgeX = getDikeEdgeX(w, walkProgress);
  const portraitCharacterScale = portraitCanvas ? state.stageId === 'lighthouse' ? 1.5 : 2 : 1;
  const characterDrawScale = portraitCharacterScale * (portraitCanvas ? 1.12 : 1);
  let pentaPose = 'walk';
  let tokisukePose = 'walk';
  let characterPentaX = pentaX;
  let tokisukeX = portraitCanvas ? w * 0.5 : pentaX - 52;
  let perryX = portraitCanvas
    ? w * (state.stageId === 'lighthouse' ? 0.4 : state.stageId === 'beach' ? 0.4 : 0.35)
    : pentaX - 104;
  if (portraitCanvas && state.stageId === 'beach') tokisukeX = w * 0.52;
  if (portraitCanvas && state.stageId === 'beach') {
    const shoreX = getBeachShoreX(w, walkProgress);
    perryX = Math.max(w * 0.37, Math.min(perryX, shoreX - w * 0.16));
    tokisukeX = Math.max(w * 0.47, Math.min(tokisukeX, shoreX - w * 0.07));
  }
  if (state.mode === 'stopping') {
    pentaPose = 'brace';
    tokisukePose = 'grab';
    characterPentaX -= 8;
    tokisukeX -= 23;
  }
  const stageFinale = state.mode === 'diving' && state.stageId !== 'dike';
  const characterTime = state.mode === 'playing' ? state.walkElapsed : time;
  if (stageFinale) {
    if (state.stageId === 'harbor') drawHarborFinale(w, h, time, diveProgress);
    else if (state.stageId === 'beach') drawBeachFinale(w, h, time, diveProgress);
    else drawLighthouseFinale(w, h, time, diveProgress);
  } else {
    if (state.mode === 'diving' && diveProgress > 0.06) pentaPose = 'fall';
    if (state.mode === 'diving') drawDiveSplash(w, h, edgeX, diveProgress);
    const reaction = state.mode === 'diving' ? 1 : panic;
    drawCharacter(perryX, ground, 'perry', characterTime, reaction * 0.8, 'walk', 0, portraitCharacterScale);
    drawCharacter(tokisukeX, ground, 'tokisuke', characterTime, reaction, tokisukePose, 0, portraitCharacterScale);
    drawCharacter(characterPentaX, ground, 'penta', characterTime, 0, pentaPose, diveProgress, portraitCharacterScale);
    if (state.stageId === 'beach' && state.mode !== 'diving') {
      const shoreX = getBeachShoreX(w, walkProgress);
      drawBeachWalkWater(w, h, characterPentaX, ground, walkProgress, time, shoreX);
    }

    const activeLine = state.tauntHoldActive ? state.tauntLine : state.currentLine;
    if (activeLine && state.mode === 'playing') {
      const speakerX = {
        'ペン太': characterPentaX,
        'トキ助': tokisukeX,
        'ペリー': perryX
      }[activeLine[0]] ?? tokisukeX;
        const speechY = portraitCanvas && state.stageId === 'lighthouse'
          ? ground + 15
          : ground - 63 * characterDrawScale;
        drawSpeech(
          speakerX,
          speechY,
          activeLine[0],
          activeLine[1],
          w,
          h,
          portraitCanvas && state.stageId === 'lighthouse'
        );
    }
  }

  ctx.restore();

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
    drawCharacter(w * 0.34, ground, 'perry', time, 0);
    drawCharacter(w * 0.42, ground, 'tokisuke', time, 0);
    drawCharacter(w * 0.5, ground, 'penta', time, 0);
  }
}

function tick(now) {
  const delta = Math.min((now - state.lastFrame) / 1000, 0.05);
  state.lastFrame = now;
  if (state.mode === 'intro') {
    if (now - state.introStarted >= 2400) {
      state.mode = 'playing';
      phaseLabel.textContent = 'ロケ中';
      tauntButton.classList.remove('hidden');
    }
  } else if (state.mode === 'playing') {
    const alertLines = STAGE_ALERT_LINES[state.stageId];
    const previousElapsed = state.elapsed;
    state.elapsed += delta;
    const movementRate = GAME.walkSpeed
      * (state.tauntHoldActive ? GAME.tauntSpeedMultiplier : 1);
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
      playMumble(state.currentLine[1], state.currentLine[0]);
    }
    if (remaining <= 5 && remaining > 0 && !state.warningPlayed) {
      state.warningPlayed = true;
      state.alertIndex = 0;
      state.currentLine = alertLines[state.alertIndex];
      state.nextAlertAt = state.elapsed + 0.8;
      phaseLabel.textContent = '異変に気付いた';
      playMumble(state.currentLine[1], state.currentLine[0]);
      playTone(600, 0.08);
    } else if (state.warningPlayed && state.alertIndex < alertLines.length - 1
      && state.elapsed >= state.nextAlertAt && remaining > 0.7) {
      state.alertIndex += 1;
      state.currentLine = alertLines[state.alertIndex];
      state.nextAlertAt += 0.8;
      playMumble(state.currentLine[1], state.currentLine[0]);
    }
    if (remaining <= 5 && remaining > 0) {
      tapHint.classList.remove('hidden');
    }
    if (state.walkElapsed >= state.duration) {
      stopTaunting();
      state.mode = 'diving';
      state.diveStarted = now;
      state.diveSplashSoundPlayed = false;
      state.special = state.taunts >= 2 || state.conversationIndex >= 4;
      prepareStageAssessment();
      phaseLabel.textContent = 'まさかの展開';
      tapHint.classList.add('hidden');
      skipButton.classList.add('hidden');
      titleReturnButton.classList.remove('hidden');
      tauntButton.classList.add('hidden');
      state.currentLine = STAGE_ALERT_LINES[state.stageId][Math.max(0, state.alertIndex)];
      startDiveQuickTime(now);
      playMumble(state.currentLine[1], state.currentLine[0]);
      playFallSound(state.stageId);
      playTone(state.diveStyle === 4 ? 880 : 140, 0.55, state.diveStyle === 4 ? 'triangle' : 'sawtooth', 0.035);
    }
  } else if (state.mode === 'diving' && state.diveQuickTimeActive) {
    if (now >= state.diveQuickTimeEndsAt) finishDiveQuickTime();
    else updateDiveQuickTime(now);
  }
  if (state.mode === 'diving' && !state.diveSplashSoundPlayed) {
    const progress = (now - state.diveStarted) / (getStage(state.stageId).finaleDuration * 1000);
    const splashAt = { dike: 0.58, harbor: 0.3, beach: 0.34, lighthouse: 0.78 }[state.stageId];
    if (progress >= splashAt) {
      state.diveSplashSoundPlayed = true;
      playSplashSound();
    }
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
  if (state.soundOn) {
    startWaveAmbience();
    playTone(660, 0.08);
  } else {
    stopWaveAmbience();
  }
});
window.addEventListener('resize', dimensions);

state.lastFrame = performance.now();
requestAnimationFrame(tick);
