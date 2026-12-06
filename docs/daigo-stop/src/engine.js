const SCORE_MULTIPLIER = 10;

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

export const HOLD_TAUNTS = [
  ['トキ助', '止める気あるんか？'],
  ['ペリー', 'そのまま行く気なん？'],
  ['トキ助', '押すなら今やで！'],
  ['ペリー', '見送ってええんかい！'],
  ['トキ助', 'なんで煽ったら速なるん！'],
  ['ペリー', 'まだ間に合う、たぶん！'],
  ['トキ助', 'そのボタン離したら止まるんか？']
];

export const DIVE_STYLES = [
  '会話を続けたまま消える', '無表情で進み続ける', 'トキ助のツッコミと同時に落下',
  '急にスローモーション', '無駄に壮大なファンファーレ', '一瞬だけモノクロ',
  'カモメが驚いて飛び立つ', '謎の審査員が採点開始'
];

export function scoreStop(secondsRemaining, tauntSeconds = 0) {
  if (secondsRemaining <= 0) return { score: 0, grade: '落ちたがな！', success: false };
  const remaining = Math.min(2, secondsRemaining);
  const timingProgress = Math.max(0, Math.min(1, (2 - remaining) / 1.95));
  const timingScore = Math.round(100 * (1000 ** timingProgress));
  const tauntProgress = Math.max(0, Math.min(10, tauntSeconds));
  const tauntBonus = Math.round(10 * (2 ** tauntProgress - 1));
  const score = Math.min(100000 * SCORE_MULTIPLIER, (timingScore + tauntBonus) * SCORE_MULTIPLIER);
  const grade = secondsRemaining <= 0.05 ? '神ストップ'
    : secondsRemaining < 0.2 ? 'ギリギリやないか！'
      : secondsRemaining < 0.5 ? 'ええタイミング'
        : secondsRemaining < 1 ? 'まあまあ'
          : secondsRemaining < 2 ? '普通'
            : '早すぎるわ！';
  return { score, grade, success: true };
}

export function calculateArtScore({ conversationProgress = 0, tauntCount = 0, tauntSeconds = 0, retortSync = false, diveStyle = 0, special = false, stageQuality = null, divePresses = 0 } = {}) {
  const clamp = (value, max) => Math.max(0, Math.min(max, Math.round(value)));
  const natural = 100 + clamp(conversationProgress * 10, 150);
  const retort = 100 + (retortSync ? 200 : 0);
  const tauntProgress = Math.max(0, Math.min(5, tauntSeconds));
  const taunt = Math.min(9200, clamp(tauntCount * 1100, 9200) + Math.round(250 * (2 ** tauntProgress - 1)));
  const diveQuality = stageQuality === null ? diveStyle % 4 : clamp(stageQuality, 3);
  const dive = 150 + diveQuality * 50;
  const surprise = 100 + (special ? 150 : 0);
  const specialBonus = special ? 500 : 0;
  const baseTotal = natural + retort + taunt + dive + surprise + specialBonus;
  const presses = Math.max(0, Math.min(10, Math.floor(divePresses)));
  const buttonBonus = Math.min(
    Math.round(9200 * ((2 ** presses - 1) / (2 ** 10 - 1))),
    Math.max(0, 20000 - baseTotal)
  );
  const categories = [
    { label: '自然な会話からの落差', score: natural * SCORE_MULTIPLIER, max: 250 * SCORE_MULTIPLIER },
    { label: 'トキ助のツッコミとの同期', score: retort * SCORE_MULTIPLIER, max: 300 * SCORE_MULTIPLIER },
    { label: '煽り演出', score: taunt * SCORE_MULTIPLIER, max: 9200 * SCORE_MULTIPLIER },
    { label: '飛び込みアニメーション', score: dive * SCORE_MULTIPLIER, max: 300 * SCORE_MULTIPLIER },
    { label: '不意打ち演出', score: surprise * SCORE_MULTIPLIER, max: 250 * SCORE_MULTIPLIER },
    { label: '特殊演出ボーナス', score: specialBonus * SCORE_MULTIPLIER, max: 500 * SCORE_MULTIPLIER },
    { label: '光るボタンの芸術点', score: buttonBonus * SCORE_MULTIPLIER, max: 9200 * SCORE_MULTIPLIER }
  ];
  const total = categories.reduce((sum, item) => sum + item.score, 0);
  return { total, categories, highest: total >= 18000 * SCORE_MULTIPLIER };
}

export function pickConversation(random = Math.random) {
  return CONVERSATIONS[Math.floor(random() * CONVERSATIONS.length)];
}

export function pickDiveStyle(random = Math.random) {
  return Math.floor(random() * DIVE_STYLES.length);
}
