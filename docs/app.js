/* 競馬AI予想 - 静的サイト用 JS (vanilla JS / フレームワーク不使用) */

var appState = {
  latest: null,          // data/latest.json の中身
  currentDate: null,     // 選択中の日付 "YYYY-MM-DD"
  currentTrack: null,    // 選択中の競馬場コード
  currentGoing: "good",
  isArchive: false,
  archiveIndex: null,    // data/archive/index.json の中身
  archiveDateData: null, // 選択中の archive 日付データ
  currentArchiveDate: null,
  conditionRoi: null,
};

function escapeHtml(str) {
  return String(str == null ? "" : str).replace(/[&<>"']/g, function (c) {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
  });
}

function formatScore(score) {
  var n = Number(score);
  if (isNaN(n)) return "-";
  return (n * 100).toFixed(1) + "%";
}

function formatOdds(odds) {
  if (odds === null || odds === undefined) return "未取得";
  var n = Number(odds);
  if (isNaN(n) || n <= 0) return "未取得";
  return n.toFixed(1) + "倍";
}

function formatExpectedValue(ev, odds) {
  if (odds === null || odds === undefined) return "未取得";
  if (ev === null || ev === undefined) return "未取得";
  var n = Number(ev);
  if (isNaN(n)) return "未取得";
  return n.toFixed(2);
}

function renderAttentionBadge(entry, compact) {
  if (!entry || entry.attention_flag !== true) return "";
  var count = Number(entry.attention_signal_count);
  var label = "注意" + (isFinite(count) ? " " + count + "/5" : "");
  var className = compact ? "attention-badge-sm" : "attention-badge";
  return '<span class="' + className + '" title="探索的な注意表示です。自動見送りや順位・勝率補正は行いません。">' +
    escapeHtml(label) + "</span>";
}

var GOING_OPTIONS = [
  { key: "good", label: "良" },
  { key: "yielding", label: "稍重" },
  { key: "soft", label: "重" },
  { key: "heavy", label: "不良" },
];

function modelDisplayName(modelId, isFallback, configuredLabel) {
  var label = configuredLabel || (modelId === "ranker_b0_115" ? "Ranker B0" :
    modelId === "raceverse_formation_bias" ? "RACEVERSE Formation Bias" : modelId || "");
  return label && isFallback ? label + "（代替）" : label;
}

function horsesForGoing(horses, going) {
  return (horses || []).map(function (horse) {
    var entry = Object.assign({}, horse);
    if (entry.going_probabilities && entry.going_probabilities[going] != null) {
      entry.score = Number(entry.going_probabilities[going]);
      entry.expected_value = entry.odds ? entry.score * Number(entry.odds) : null;
      if (entry.going_bet_decisions) {
        entry.bet_decision = entry.going_bet_decisions[going] || null;
        entry.bet_reason = entry.going_bet_reasons ? entry.going_bet_reasons[going] || "" : "";
      } else {
        delete entry.bet_decision;
        delete entry.bet_reason;
      }
    }
    return entry;
  }).sort(function (a, b) {
    return (Number(b.score) || 0) - (Number(a.score) || 0) ||
      Number(a.umaban) - Number(b.umaban);
  }).map(function (horse, index) {
    horse.rank = index + 1;
    return horse;
  });
}

function hasGoingScenarios(dateData) {
  if (!dateData || !dateData.tracks) return false;
  return Object.keys(dateData.tracks).some(function (trackCode) {
    var races = dateData.tracks[trackCode].races || {};
    return Object.keys(races).some(function (raceNum) {
      return races[raceNum].some(function (horse) {
        return horse.going_probabilities;
      });
    });
  });
}

function renderGoingTabs(dateData) {
  var container = document.getElementById("goingTabs");
  if (!container) return;
  if (!hasGoingScenarios(dateData)) {
    container.hidden = true;
    container.innerHTML = "";
    return;
  }
  container.hidden = false;
  container.innerHTML = "";
  GOING_OPTIONS.forEach(function (going) {
    var btn = document.createElement("button");
    btn.className = "tab-btn" + (going.key === appState.currentGoing ? " active" : "");
    btn.textContent = going.label;
    btn.addEventListener("click", function () {
      appState.currentGoing = going.key;
      if (appState.isArchive) {
        renderGoingTabs(appState.archiveDateData);
        if (appState.currentTrack) selectArchiveTrack(appState.currentTrack);
      } else {
        var currentDateData = appState.latest.dates[appState.currentDate];
        renderGoingTabs(currentDateData);
        renderRecommendCard(
          document.getElementById("recommendCard"),
          recommendationForGoing(currentDateData, going.key)
        );
        if (appState.currentTrack) selectTrack(appState.currentTrack);
      }
    });
    container.appendChild(btn);
  });
}

function recommendationForGoing(dateData, going) {
  if (!hasGoingScenarios(dateData)) return dateData.recommendation;
  var candidates = [];
  Object.keys(dateData.tracks).forEach(function (trackCode) {
    var track = dateData.tracks[trackCode];
    Object.keys(track.races).forEach(function (raceNum) {
      horsesForGoing(track.races[raceNum], going).forEach(function (horse) {
        candidates.push(Object.assign({
          jyo_cd: trackCode,
          jyo_name: track.name,
          race_num: raceNum,
        }, horse));
      });
    });
  });
  candidates.sort(function (a, b) {
    return b.score - a.score || Number(a.umaban) - Number(b.umaban);
  });
  return candidates[0] || dateData.recommendation;
}

function minimumBuyOdds(score) {
  var probability = Number(score);
  if (!isFinite(probability) || probability <= 0) return null;
  return Math.ceil((1 / probability) * 10 - 1e-9) / 10;
}

function oddsGuidance(entry) {
  if (entry.odds !== null && entry.odds !== undefined) return null;
  var minimumOdds = minimumBuyOdds(entry.score);
  return minimumOdds === null ? null : "単勝" + minimumOdds.toFixed(1) + "倍以上なら買い";
}

function markForRank(rank) {
  if (rank === 1) return "◎";
  if (rank === 2) return "○";
  if (rank === 3) return "▲";
  return "";
}

function dateLabelShort(dateStr) {
  // "2026-08-15" -> "8/15"
  var parts = dateStr.split("-");
  if (parts.length !== 3) return dateStr;
  return parseInt(parts[1], 10) + "/" + parseInt(parts[2], 10);
}

function weekdayJp(dateStr) {
  var d = new Date(dateStr + "T00:00:00");
  var w = ["日", "月", "火", "水", "木", "金", "土"];
  return w[d.getDay()];
}

function fetchJSON(url) {
  return fetch(url, { cache: "no-store" }).then(function (res) {
    if (!res.ok) throw new Error("HTTP " + res.status + " for " + url);
    return res.json();
  });
}

/* ==================== 推奨馬カード ==================== */

function renderRecommendCard(containerEl, rec) {
  if (!rec) {
    containerEl.innerHTML = '<div class="empty">推奨馬データがありません</div>';
    return;
  }
  var oddsText = formatOdds(rec.odds);
  var evText = formatExpectedValue(rec.expected_value, rec.odds);
  var betHtml = "";
  var attentionHtml = renderAttentionBadge(rec, false);
  var guidance = oddsGuidance(rec);
  if (guidance) {
    betHtml =
      '<div class="bet-judgment">' +
        '<span class="bet-badge bet-yes">' + escapeHtml(guidance) + "</span>" +
      "</div>";
  } else if (rec.bet_decision) {
    var betClass = rec.bet_decision === "BET" ? "bet-yes" : "bet-no";
    var betLabel = rec.bet_decision === "BET" ? "買い" : "見送り";
    betHtml =
      '<div class="bet-judgment ' + betClass + '">' +
        '<span class="bet-badge">' + betLabel + "</span>" +
        (rec.bet_reason ? '<span class="bet-reason">' + escapeHtml(rec.bet_reason) + "</span>" : "") +
      "</div>";
  }

  containerEl.innerHTML =
    '<p class="rc-title">今日のAI推奨馬</p>' +
    '<p class="rc-place">' + escapeHtml(rec.jyo_name) + " " + escapeHtml(rec.race_num) + "R" +
      (modelDisplayName(rec.model_id, rec.routing_fallback, rec.model_label) ? ' <span class="race-model">' + escapeHtml(modelDisplayName(rec.model_id, rec.routing_fallback, rec.model_label)) + "</span>" : "") +
    "</p>" +
    '<div class="rc-horse">' +
      '<span class="rc-mark">' + markForRank(1) + "</span>" +
      '<span class="rc-umaban">' + escapeHtml(rec.umaban) + "</span>" +
      '<span class="rc-name">' + escapeHtml(rec.bamei) + "</span>" +
    "</div>" +
    (attentionHtml ? '<div class="attention-note">' + attentionHtml + "</div>" : "") +
    betHtml +
    '<div class="rc-stats">' +
      '<div class="rc-stat"><span class="label">AIスコア</span><span class="value">' + formatScore(rec.score) + "</span></div>" +
      '<div class="rc-stat"><span class="label">単勝オッズ</span><span class="value' + (rec.odds ? "" : " na") + '">' + oddsText + "</span></div>" +
      '<div class="rc-stat"><span class="label">期待値</span><span class="value' + (rec.odds && rec.expected_value != null ? "" : " na") + '">' + evText + "</span></div>" +
    "</div>";
}

/* ==================== 競馬場タブ ==================== */

function renderTrackTabs(tracksObj, containerEl, selectedCd, onSelect) {
  var codes = Object.keys(tracksObj).sort();
  containerEl.innerHTML = "";
  codes.forEach(function (cd) {
    var btn = document.createElement("button");
    btn.className = "tab-btn" + (cd === selectedCd ? " active" : "");
    btn.textContent = tracksObj[cd].name;
    btn.addEventListener("click", function () {
      onSelect(cd);
    });
    containerEl.appendChild(btn);
  });
}

/* ==================== レース一覧 ==================== */

function renderRaceList(track, containerEl, going) {
  if (!track) {
    containerEl.innerHTML = '<div class="empty">レースデータがありません</div>';
    return;
  }
  var raceNums = Object.keys(track.races).sort(function (a, b) {
    return parseInt(a, 10) - parseInt(b, 10);
  });

  var html = "";
  raceNums.forEach(function (raceNum) {
    var horses = horsesForGoing(track.races[raceNum], going || appState.currentGoing);
    var top3 = horses.slice(0, 3);
    var raceId = track.name + "-" + raceNum;
    var modelName = modelDisplayName(
      horses.length ? horses[0].model_id : "",
      horses.length ? horses[0].routing_fallback : false,
      horses.length ? horses[0].model_label : ""
    );

    html += '<article class="race-card">';
    html += '<div class="race-card-header"><span>' + escapeHtml(track.name) + " " + escapeHtml(raceNum) + "R</span>" +
      (modelName ? '<span class="race-model">' + escapeHtml(modelName) + "</span>" : "") + "</div>";
    html += '<div class="top3-list">';
    top3.forEach(function (h) {
      var betBadge = "";
      var guidance = oddsGuidance(h);
      if (h.rank === 1 && guidance) {
        betBadge = '<span class="bet-badge-sm bet-yes">' + escapeHtml(guidance) + "</span>";
      } else if (h.rank === 1 && h.bet_decision) {
        betBadge = '<span class="bet-badge-sm ' + (h.bet_decision === "BET" ? "bet-yes" : "bet-no") + '">' +
          (h.bet_decision === "BET" ? "買い" : "見送り") + "</span>";
      }
      html +=
        '<div class="top3-row mark-' + h.rank + '">' +
          '<span class="mark">' + markForRank(h.rank) + "</span>" +
          '<span class="umaban-badge">' + escapeHtml(h.umaban) + "</span>" +
          '<span class="horse-name">' + escapeHtml(h.bamei) + "</span>" +
          '<span class="horse-badges">' + renderAttentionBadge(h, true) + betBadge + "</span>" +
          '<span class="score">' + formatScore(h.score) + "</span>" +
        "</div>";
    });
    html += "</div>";

    html += '<button class="toggle-all-btn" data-target="all-' + raceId + '">全頭を見る</button>';
    html += '<div class="all-horses" id="all-' + raceId + '">';
    horses.forEach(function (h) {
      html +=
        '<div class="all-horse-row">' +
          '<span class="all-rank">' + (h.rank || "-") + "</span>" +
          '<span class="all-umaban">' + escapeHtml(h.umaban) + "</span>" +
          '<div class="all-horse-main">' +
            '<span class="name-line"><span class="name-line-text">' + escapeHtml(h.bamei) +
            '</span>' + renderAttentionBadge(h, true) + "</span>" +
            '<span class="sub-line">' +
              "騎手コード " + escapeHtml(h.kisyu_code || "-") + " ・ " +
              "AIスコア " + formatScore(h.score) + " ・ " +
              "オッズ " + formatOdds(h.odds) + " ・ " +
              "期待値 " + formatExpectedValue(h.expected_value, h.odds) +
            "</span>" +
          "</div>" +
        "</div>";
    });
    html += "</div>";
    html += "</article>";
  });

  containerEl.innerHTML = html;

  // 全頭を見る トグル
  var buttons = containerEl.querySelectorAll(".toggle-all-btn");
  buttons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      var targetId = btn.getAttribute("data-target");
      var target = document.getElementById(targetId);
      if (!target) return;
      var isOpen = target.classList.toggle("open");
      btn.textContent = isOpen ? "閉じる" : "全頭を見る";
    });
  });
}

/* ==================== トップページ (latest.json) ==================== */

function selectTrack(cd) {
  appState.currentTrack = cd;
  var dateData = appState.latest.dates[appState.currentDate];
  renderTrackTabs(dateData.tracks, document.getElementById("trackTabs"), cd, selectTrack);
  renderRaceList(dateData.tracks[cd], document.getElementById("raceList"), appState.currentGoing);
}

function selectDate(dateStr) {
  appState.isArchive = false;
  appState.currentDate = dateStr;
  var dateData = appState.latest.dates[dateStr];
  renderModelConditionRoi(dateData);

  // 日付タブの選択状態を更新
  var tabButtons = document.querySelectorAll("#dateTabs .tab-btn");
  tabButtons.forEach(function (btn) {
    btn.classList.toggle("active", btn.getAttribute("data-date") === dateStr);
  });

  renderGoingTabs(dateData);
  renderRecommendCard(
    document.getElementById("recommendCard"),
    recommendationForGoing(dateData, appState.currentGoing)
  );

  var trackCodes = Object.keys(dateData.tracks).sort();
  var defaultTrack = trackCodes[0];
  selectTrack(defaultTrack);
}

function renderModelConditionRoi(dateData) {
  var note = document.getElementById("conditionRoiNote");
  var content = document.getElementById("conditionRoiContent");
  if (!note || !content || !appState.conditionRoi || !dateData) return;

  var usedTracks = {};
  Object.keys(dateData.tracks || {}).forEach(function (trackCode) {
    var track = dateData.tracks[trackCode];
    Object.keys(track.races || {}).forEach(function (raceNum) {
      var horses = track.races[raceNum] || [];
      var modelId = horses.length ? horses[0].model_id : null;
      if (!modelId) return;
      if (!usedTracks[modelId]) usedTracks[modelId] = {};
      usedTracks[modelId][track.name] = true;
    });
  });

  var models = (appState.conditionRoi.models || []).filter(function (model) {
    return usedTracks[model.model_id];
  });
  if (!models.length) {
    note.textContent = "今回の予想で使用したモデルの条件別データはありません。";
    content.innerHTML = "";
    return;
  }

  note.textContent = appState.conditionRoi.note || "";
  content.innerHTML = models.map(function (model) {
    var conditions = (model.conditions || []).filter(function (condition) {
      return usedTracks[model.model_id][condition.track];
    });
    var rows = conditions.map(function (condition) {
      return "<tr>" +
        "<td>" + escapeHtml([
          condition.class, condition.track, condition.surface,
          condition.distance, condition.going
        ].join(" ・ ")) + "</td>" +
        "<td>" + escapeHtml(condition.bets) + "</td>" +
        '<td class="condition-roi-positive">' + Number(condition.win_roi_pct).toFixed(1) + "%</td>" +
        "<td>" + Number(condition.place_roi_pct).toFixed(1) + "%</td>" +
        "</tr>";
    }).join("");
    return '<section class="condition-roi-model">' +
      "<h3>" + escapeHtml(model.label) + "</h3>" +
      '<p class="condition-roi-period">評価期間: ' + escapeHtml(model.evaluation_period) +
      " ・ 対象 " + escapeHtml(model.races) + "レース</p>" +
      (rows
        ? '<div class="condition-roi-table-wrap"><table class="condition-roi-table">' +
          "<thead><tr><th>クラス・競馬場・条件</th><th>件数</th><th>単勝</th><th>複勝</th></tr></thead>" +
          "<tbody>" + rows + "</tbody></table></div>"
        : '<p class="condition-roi-empty">今回の予想に使う開催地では、掲載基準を満たす条件がありません。</p>') +
      "</section>";
  }).join("");
}

function loadModelConditionRoi() {
  fetchJSON("data/model-condition-roi.json")
    .then(function (data) {
      appState.conditionRoi = data;
      if (appState.currentDate && appState.latest) {
        renderModelConditionRoi(appState.latest.dates[appState.currentDate]);
      }
    })
    .catch(function (err) {
      var note = document.getElementById("conditionRoiNote");
      if (note) note.textContent = "条件別回収率データを読み込めませんでした。";
      console.error(err);
    });
}

function loadLatestAndRender() {
  fetchJSON("data/latest.json")
    .then(function (data) {
      appState.latest = data;

      document.getElementById("updatedAt").textContent = "最終更新: " + data.updated_at;

      var dateKeys = Object.keys(data.dates).sort();
      if (dateKeys.length === 0) {
        document.getElementById("targetDates").textContent = "予測対象: データなし";
        document.getElementById("recommendCard").innerHTML = '<div class="empty">予測データがありません</div>';
        return;
      }

      var targetLabels = dateKeys.map(function (d) { return data.dates[d].label; });
      document.getElementById("targetDates").textContent = "予測対象: " + targetLabels.join(" / ");

      var dateTabsEl = document.getElementById("dateTabs");
      dateTabsEl.innerHTML = "";
      dateKeys.forEach(function (dateStr) {
        var btn = document.createElement("button");
        btn.className = "tab-btn";
        btn.setAttribute("data-date", dateStr);
        btn.textContent = dateLabelShort(dateStr) + " " + weekdayJp(dateStr);
        btn.addEventListener("click", function () {
          selectDate(dateStr);
        });
        dateTabsEl.appendChild(btn);
      });

      selectDate(dateKeys[0]);
      loadModelConditionRoi();
    })
    .catch(function (err) {
      document.getElementById("recommendCard").innerHTML = '<div class="empty">データ読み込みに失敗しました</div>';
      console.error(err);
    });
}

/* ==================== 過去の予想ページ (archive) ==================== */

function selectArchiveTrack(cd) {
  var dateData = appState.archiveDateData;
  appState.currentTrack = cd;
  renderTrackTabs(dateData.tracks, document.getElementById("trackTabs"), cd, selectArchiveTrack);
  renderRaceList(dateData.tracks[cd], document.getElementById("raceList"), appState.currentGoing);
}

function selectArchiveDate(dateStr) {
  appState.isArchive = true;
  appState.currentGoing = "good";
  appState.currentArchiveDate = dateStr;

  var buttons = document.querySelectorAll("#archiveDateList .archive-date-btn");
  buttons.forEach(function (btn) {
    btn.classList.toggle("active", btn.getAttribute("data-date") === dateStr);
  });

  fetchJSON("data/archive/" + dateStr + ".json")
    .then(function (data) {
      appState.archiveDateData = data;
      appState.currentTrack = null;
      renderGoingTabs(data);
      var trackCodes = Object.keys(data.tracks).sort();
      if (trackCodes.length === 0) {
        document.getElementById("trackTabs").innerHTML = "";
        document.getElementById("goingTabs").hidden = true;
        document.getElementById("raceList").innerHTML = '<div class="empty">レースデータがありません</div>';
        return;
      }
      selectArchiveTrack(trackCodes[0]);
    })
    .catch(function (err) {
      document.getElementById("raceList").innerHTML = '<div class="empty">データ読み込みに失敗しました</div>';
      console.error(err);
    });
}

function loadArchiveAndRender() {
  fetchJSON("data/archive/index.json")
    .then(function (data) {
      appState.archiveIndex = data;
      var listEl = document.getElementById("archiveDateList");

      if (!data.dates || data.dates.length === 0) {
        listEl.innerHTML = '<div class="empty">過去の予想データがありません</div>';
        return;
      }

      listEl.innerHTML = "";
      data.dates.forEach(function (entry) {
        var btn = document.createElement("button");
        btn.className = "archive-date-btn";
        btn.setAttribute("data-date", entry.date);
        btn.innerHTML =
          "<span>" + escapeHtml(entry.label) + "</span>" +
          '<span class="count">' + entry.race_count + "レース / " + entry.horse_count + "頭</span>";
        btn.addEventListener("click", function () {
          selectArchiveDate(entry.date);
        });
        listEl.appendChild(btn);
      });

      selectArchiveDate(data.dates[0].date);
    })
    .catch(function (err) {
      document.getElementById("archiveDateList").innerHTML = '<div class="empty">データ読み込みに失敗しました</div>';
      console.error(err);
    });
}
