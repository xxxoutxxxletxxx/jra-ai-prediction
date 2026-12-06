export const CONVERSATIONS = [
  [['ノブ', '最近、炊飯器買うたんよ'], ['大悟', '何合炊き？'], ['ノブ', '五合や'], ['大悟', '五合も炊くことある？'], ['ノブ', '家族がおるからな'], ['大悟', 'ワシ、一合でも余るんよ'], ['ノブ', '知らんがな']],
  [['ノブ', 'この前、長い傘買うたんよ'], ['大悟', '傘って長いやろ'], ['ノブ', '折りたたみじゃないって意味や'], ['大悟', '折りたたんだら短なるん？'], ['ノブ', '傘の話を難しくするな']],
  [['ノブ', '冷蔵庫にプリン入れとったんよ'], ['大悟', '誰の？'], ['ノブ', 'ワシのや'], ['大悟', '食べたん？'], ['ノブ', 'まだや'], ['大悟', '冷蔵庫の気持ちも考ええよ'], ['ノブ', '何の話や']],
  [['ノブ', '目覚ましを二個にしたんよ'], ['大悟', '朝が二回来るん？'], ['ノブ', '一回や'], ['大悟', 'ほな一個でええやん'], ['ノブ', '保険や、保険']],
  [['ノブ', '最近、靴ひも結ぶの早なった'], ['大悟', '靴が待ってくれるん？'], ['ノブ', 'ワシが急いどるんや'], ['大悟', '靴も気ぃ使うなあ'], ['ノブ', '靴に気ぃ使うな']],
  [['ノブ', 'コンビニで水買うたんよ'], ['大悟', '家に水ないん？'], ['ノブ', 'あるけど冷えてなかった'], ['大悟', 'コンビニの水も最初ぬるいで'], ['ノブ', '買った瞬間の話やない']],
  [['ノブ', '昨日、うどん食べたんよ'], ['大悟', '箸で？'], ['ノブ', '箸やろ普通'], ['大悟', 'フォークの可能性あるやん'], ['ノブ', 'ないわ']],
  [['ノブ', '新しいタオル買うた'], ['大悟', '前のタオルどうしたん？'], ['ノブ', '使うとるわ'], ['大悟', 'タオル増えただけやん'], ['ノブ', '買い替えや言うとるやろ']],
  [['ノブ', '最近、時計を見んようにしとる'], ['大悟', '時間気にせんの？'], ['ノブ', '気にするけど時計見んのよ'], ['大悟', '時間のほうから来るん？'], ['ノブ', '来んわ']],
  [['ノブ', '家の電球、LEDにしたんよ'], ['大悟', '家じゅう光っとる？'], ['ノブ', '一個だけや'], ['大悟', 'そこだけ未来やな'], ['ノブ', '他もそのうち変えるわ']]
];

export const TAUNTS = [
  'まさか行かんよな？', '今日は普通のロケやからな', '絶対に何も起きません',
  '※この先は海です', 'ここまで極めて順調', '本人はいたって冷静',
  'スタッフも異変に気付いていない'
];

export const DIVE_STYLES = [
  '会話を続けたまま消える', '無表情で進み続ける', 'ツッコミと同時に落下',
  '急にスローモーション', '無駄に壮大なファンファーレ', '一瞬だけモノクロ',
  'カモメが驚いて飛び立つ', '謎の審査員が採点開始'
];

export function scoreStop(secondsRemaining) {
  if (secondsRemaining <= 0) return { score: 0, grade: '落ちたがな！', success: false };
  if (secondsRemaining < 0.05) return { score: 10000, grade: '神ストップ', success: true };
  if (secondsRemaining < 0.2) return { score: 5000, grade: 'ギリギリやないか！', success: true };
  if (secondsRemaining < 0.5) return { score: 3000, grade: 'ええタイミング', success: true };
  if (secondsRemaining < 1) return { score: 1500, grade: 'まあまあ', success: true };
  if (secondsRemaining < 2) return { score: 500, grade: '普通', success: true };
  return { score: 100, grade: '早すぎるわ！', success: true };
}

export function calculateArtScore({ conversationProgress = 0, tauntCount = 0, retortSync = false, diveStyle = 0, special = false } = {}) {
  const clamp = (value, max) => Math.max(0, Math.min(max, Math.round(value)));
  const natural = clamp(650 + conversationProgress * 420, 3000);
  const retort = retortSync ? 3000 : clamp(conversationProgress * 250, 3000);
  const taunt = clamp(tauntCount * 1250, 4000);
  const dive = clamp(1500 + (diveStyle % 4) * 500, 3000);
  const surprise = tauntCount === 0 ? 2000 : (special ? 2000 : 1200);
  const specialBonus = special ? 5000 : (tauntCount >= 2 ? 2100 : 700);
  const categories = [
    { label: '自然な会話からの落差', score: natural, max: 3000 },
    { label: 'ノブのツッコミとの同期', score: retort, max: 3000 },
    { label: '煽り演出', score: taunt, max: 4000 },
    { label: '飛び込みアニメーション', score: dive, max: 3000 },
    { label: '不意打ち演出', score: surprise, max: 2000 },
    { label: '特殊演出ボーナス', score: specialBonus, max: 5000 }
  ];
  const total = Math.min(20000, categories.reduce((sum, item) => sum + item.score, 0));
  return { total, categories, highest: total >= 15000 };
}

export function pickConversation(random = Math.random) {
  return CONVERSATIONS[Math.floor(random() * CONVERSATIONS.length)];
}

export function pickDiveStyle(random = Math.random) {
  return Math.floor(random() * DIVE_STYLES.length);
}
