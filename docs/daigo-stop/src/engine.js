export const CONVERSATIONS = [
  [['トキ助', '最近、炊飯器買うたんよ'], ['ペン太', '何合炊き？'], ['トキ助', '五合や'], ['ペン太', '五合も炊くことある？'], ['トキ助', '家族がおるからな'], ['ペン太', 'ワシ、一合でも余るんよ'], ['ペリー', '米粒ならくちばしに隠せるで']],
  [['トキ助', 'この前、長い傘買うたんよ'], ['ペン太', '傘って長いやろ'], ['トキ助', '折りたたみじゃないって意味や'], ['ペン太', '折りたたんだら短なるん？'], ['トキ助', '傘の話を難しくするな'], ['ペリー', 'ワシのくちばし、ちょっと傘っぽいやろ']],
  [['トキ助', '冷蔵庫にプリン入れとったんよ'], ['ペン太', '誰の？'], ['トキ助', 'ワシのや'], ['ペン太', '食べたん？'], ['トキ助', 'まだや'], ['ペン太', '冷蔵庫の気持ちも考ええよ'], ['ペリー', 'プリンは冷やしてからやで']],
  [['トキ助', '目覚ましを二個にしたんよ'], ['ペン太', '朝が二回来るん？'], ['トキ助', '一回や'], ['ペン太', 'ほな一個でええやん'], ['トキ助', '保険や、保険'], ['ペリー', 'ワシは目覚まし鳴る前に起きるで']],
  [['トキ助', '最近、靴ひも結ぶの早なった'], ['ペン太', '靴が待ってくれるん？'], ['トキ助', 'ワシが急いどるんや'], ['ペン太', '靴も気ぃ使うなあ'], ['トキ助', '靴に気ぃ使うな'], ['ペリー', 'ワシ、靴ひも結べへんねん']],
  [['トキ助', 'コンビニで水買うたんよ'], ['ペン太', '家に水ないん？'], ['トキ助', 'あるけど冷えてなかった'], ['ペン太', 'コンビニの水も最初ぬるいで'], ['トキ助', '買った瞬間の話やない'], ['ペリー', 'ワシは水なら何でもうれしい']],
  [['トキ助', '昨日、うどん食べたんよ'], ['ペン太', '箸で？'], ['トキ助', '箸やろ普通'], ['ペン太', 'フォークの可能性あるやん'], ['トキ助', 'ないわ'], ['ペリー', 'くちばしは箸に入りますか？']],
  [['トキ助', '新しいタオル買うた'], ['ペン太', '前のタオルどうしたん？'], ['トキ助', '使うとるわ'], ['ペン太', 'タオル増えただけやん'], ['トキ助', '買い替えや言うとるやろ'], ['ペリー', 'ワシのタオル、吸水力すごいで']],
  [['トキ助', '最近、時計を見んようにしとる'], ['ペン太', '時間気にせんの？'], ['トキ助', '気にするけど時計見んのよ'], ['ペン太', '時間のほうから来るん？'], ['トキ助', '来んわ'], ['ペリー', 'ワシは腹時計しか持っとらん']],
  [['トキ助', '家の電球、LEDにしたんよ'], ['ペン太', '家じゅう光っとる？'], ['トキ助', '一個だけや'], ['ペン太', 'そこだけ未来やな'], ['トキ助', '他もそのうち変えるわ'], ['ペリー', '明るいとごはんも見やすいで']]
];

export const TAUNTS = [
  'まさか行かんよな？', '今日は普通のロケやからな', '絶対に何も起きません',
  '※この先は海です', 'ここまで極めて順調', '本人はいたって冷静',
  'スタッフも異変に気付いていない'
];

export const DIVE_STYLES = [
  '会話を続けたまま消える', '無表情で進み続ける', 'トキ助のツッコミと同時に落下',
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
    { label: 'トキ助のツッコミとの同期', score: retort, max: 3000 },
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
