const BEST_KEY = 'daigo-stop-best-v1';

export function loadBest() {
  try {
    const value = Number(localStorage.getItem(BEST_KEY));
    return Number.isFinite(value) && value > 0 ? value : 0;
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
