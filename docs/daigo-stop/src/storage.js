const BEST_KEY = 'daigo-stop-best-v2';
const PREVIOUS_BEST_KEY = 'daigo-stop-best-v1';

export function loadBest() {
  try {
    const value = Number(localStorage.getItem(BEST_KEY));
    if (Number.isFinite(value) && value > 0) return value;
    const previousValue = Number(localStorage.getItem(PREVIOUS_BEST_KEY));
    if (!Number.isFinite(previousValue) || previousValue <= 0) return 0;
    const migratedValue = previousValue * 10;
    localStorage.setItem(BEST_KEY, String(migratedValue));
    return migratedValue;
  } catch (error) {
    console.warn('ベストスコアを読み込めませんでした。', error);
    return 0;
  }
}

export function saveBest(score) {
  try {
    localStorage.setItem(BEST_KEY, String(score));
  } catch (error) {
    console.warn('ベストスコアを保存できませんでした。', error);
  }
}
