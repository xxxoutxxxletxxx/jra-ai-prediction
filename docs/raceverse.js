/* RACEVERSE prediction page. */

(function () {
  "use strict";

  var data;
  var selectedDate;
  var selectedTrack;
  var selectedGoing = "good";
  var conditionsData;
  var script = document.currentScript;
  var predictionsUrl = script && script.getAttribute("data-predictions-url") ||
    "data/raceverse/latest.json";
  var conditionsUrl = script && script.getAttribute("data-conditions-url") ||
    "data/raceverse/conditions.json";
  var paceLabels = ["超ハイ", "ハイ", "ミドル", "スロー", "超スロー"];
  var goingColumns = [
    { key: "good", label: "良", code: 1 },
    { key: "yielding", label: "稍重", code: 2 },
    { key: "soft", label: "重", code: 3 },
    { key: "heavy", label: "不良", code: 4 }
  ];

  function element(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }

  function percent(value) {
    var number = Number(value);
    return isFinite(number) ? (number * 100).toFixed(1) + "%" : "未取得";
  }

  function placePercent(value) {
    return value == null || !isFinite(Number(value)) ? "対象外" : percent(value);
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function renderDates() {
    var container = document.getElementById("rvDateTabs");
    clear(container);
    data.dates.forEach(function (dateEntry) {
      var button = element("button", "tab-btn" + (dateEntry.date === selectedDate ? " active" : ""), dateEntry.label);
      button.type = "button";
      button.addEventListener("click", function () {
        selectedDate = dateEntry.date;
        selectedTrack = null;
        render();
      });
      container.appendChild(button);
    });
  }

  function renderTracks(dateEntry) {
    var container = document.getElementById("rvTrackTabs");
    clear(container);
    dateEntry.tracks.forEach(function (track) {
      var button = element("button", "tab-btn" + (track.code === selectedTrack ? " active" : ""), track.name);
      button.type = "button";
      button.addEventListener("click", function () {
        selectedTrack = track.code;
        render();
      });
      container.appendChild(button);
    });
  }

  function renderGoings(track) {
    var container = document.getElementById("rvGoingTabs");
    clear(container);
    var hasScenarios = track.races.some(function (race) { return Boolean(race.going_scenarios); });
    container.hidden = !hasScenarios;
    if (!hasScenarios) return;

    goingColumns.forEach(function (column) {
      var button = element("button", "tab-btn" + (column.key === selectedGoing ? " active" : ""), column.label);
      button.type = "button";
      button.setAttribute("aria-pressed", String(column.key === selectedGoing));
      button.addEventListener("click", function () {
        selectedGoing = column.key;
        render();
      });
      container.appendChild(button);
    });
  }

  function addHorseRow(list, horse, rank) {
    var row = element("li", "rv-horse");
    var marks = ["◎", "○", "▲"];
    row.appendChild(element("span", "rv-mark", marks[rank - 1] || String(rank)));
    row.appendChild(element("span", "rv-number", String(horse.umaban)));
    row.appendChild(element("span", "rv-horse-name", horse.name));
    row.appendChild(element("span", "rv-probability", "勝率 " + percent(horse.win_probability)));
    row.appendChild(element("span", "rv-place-probability", "複勝率 " + placePercent(horse.place_probability)));
    list.appendChild(row);
  }

  function distanceMatches(conditionDistance, raceDistance) {
    var exact = /^(\d+)m$/.exec(conditionDistance);
    if (exact) return Number(exact[1]) === Number(raceDistance);
    if (conditionDistance === "1000m以下") return raceDistance <= 1000;
    if (conditionDistance === "1150m") return raceDistance > 1000 && raceDistance <= 1150;
    if (conditionDistance === "1200〜1600m") return raceDistance > 1150 && raceDistance <= 1600;
    if (conditionDistance === "1700m") return raceDistance > 1600 && raceDistance <= 1700;
    if (conditionDistance === "1800〜2500m") return raceDistance > 1700 && raceDistance <= 2500;
    if (conditionDistance === "2600m以上") return raceDistance > 2500;
    return false;
  }

  function hasHighRoiCondition(track, race) {
    if (!conditionsData || !race.race_class_name || !race.distance_m) return false;
    var threshold = Number(conditionsData.highlight_roi_pct) || 100;
    var going = selectedGoing === "good" ? "良" : "良以外";
    return conditionsData.conditions.some(function (condition) {
      return condition.class === race.race_class_name &&
        condition.track === track.name &&
        condition.surface === race.surface &&
        distanceMatches(condition.distance, race.distance_m) &&
        condition.going === going &&
        Number(condition.win_roi_pct) > threshold;
    });
  }

  function renderRace(track, race) {
    var card = element("article", "rv-race-card");
    var highRoi = hasHighRoiCondition(track, race);
    var heading = element("div", "rv-race-heading" + (highRoi ? " rv-race-heading-positive" : ""));
    heading.appendChild(element("span", "", track.name + " " + race.race_num + "R"));
    if (race.race_name) {
      var raceName = race.race_name;
      if (race.age_label && race.race_class_name) {
        raceName += "（" + race.age_label + race.race_class_name + "）";
      }
      heading.appendChild(element(
        "span",
        "rv-race-name" + (highRoi ? " rv-race-name-positive" : ""),
        raceName
      ));
    }
    var conditions = race.distance_m ? race.distance_m + "m " + race.surface : "";
    heading.appendChild(element("span", "rv-race-conditions", conditions));
    card.appendChild(heading);

    if (race.going_scenarios) {
      var selectedColumn = goingColumns.find(function (column) { return column.key === selectedGoing; });
      var favoriteNumbers = goingColumns.map(function (column) {
        return race.going_scenarios[column.key].top_umaban;
      });
      var forecast = new Set(favoriteNumbers).size > 1;
      card.appendChild(element(
        "p", "rv-going-status",
        race.published_going
          ? "公表馬場状態: " + (race.going_label || goingColumns.find(function (column) {
              return column.code === race.published_going;
            }).label)
        : "公表馬場状態: 未発表"
      ));
      if (race.missing_ability_count > 0) {
        card.appendChild(element(
          "p", "rv-data-warning",
          "Ranker能力値未取得: " + race.missing_ability_count + "頭（能力は中立補完）"
        ));
      }
      if (forecast) {
        card.appendChild(element("p", "rv-favorite-change", "馬場状態によって本命馬が変わります。"));
      }
      var wrapper = element("div", "rv-going-table-wrap");
      var table = element("table", "rv-going-table");
      var head = element("thead");
      var headerRow = element("tr");
      ["馬番", "馬名", selectedColumn.label + " 勝率", "複勝率"].forEach(function (label, index) {
        var header = element("th", index === 2 && race.published_going === selectedColumn.code
          ? "rv-going-published" : "", label);
        header.scope = "col";
        headerRow.appendChild(header);
      });
      head.appendChild(headerRow);
      table.appendChild(head);
      var body = element("tbody");
      race.horses.slice().sort(function (a, b) {
        var probabilityA = Number(a.going_probabilities[selectedGoing]);
        var probabilityB = Number(b.going_probabilities[selectedGoing]);
        if (!isFinite(probabilityA)) probabilityA = -Infinity;
        if (!isFinite(probabilityB)) probabilityB = -Infinity;
        return probabilityB - probabilityA || a.umaban - b.umaban;
      }).forEach(function (horse) {
        var row = element("tr");
        row.appendChild(element("th", "rv-number", String(horse.umaban)));
        row.lastChild.scope = "row";
        row.appendChild(element("td", "rv-horse-name", horse.name));
        var cell = element("td", "rv-going-probability");
        if (race.going_scenarios[selectedGoing].top_umaban === horse.umaban) {
          cell.classList.add("rv-going-top");
        }
        if (race.published_going === selectedColumn.code) cell.classList.add("rv-going-published");
        cell.textContent = percent(horse.going_probabilities[selectedGoing]);
        row.appendChild(cell);
        row.appendChild(element(
          "td",
          "rv-going-place-probability",
          placePercent(horse.going_place_probabilities && horse.going_place_probabilities[selectedGoing])
        ));
        body.appendChild(row);
      });
      table.appendChild(body);
      wrapper.appendChild(table);
      card.appendChild(wrapper);
      return card;
    }

    if (race.going_label) {
      heading.appendChild(element("span", "rv-going-status", "実馬場: " + race.going_label));
    }
    var forecastParts = [];
    if (race.pace_label) forecastParts.push("想定ペース: " + race.pace_label);
    if (race.predicted_early_split_mean_sec != null) {
      forecastParts.push("前半" + Math.round(race.early_section_m) + "m " + Number(race.predicted_early_split_mean_sec).toFixed(1) + "秒");
    }
    if (race.expected_winning_time_sec != null) {
      forecastParts.push("決着時計目安 " + Number(race.expected_winning_time_sec).toFixed(1) + "秒");
    }
    card.appendChild(element("p", "rv-race-forecast", forecastParts.join(" ・ ")));

    var top = element("ol", "rv-horses");
    race.horses.slice(0, 3).forEach(function (horse, index) {
      addHorseRow(top, horse, index + 1);
    });
    card.appendChild(top);

    var details = element("details", "rv-all-horses");
    details.appendChild(element("summary", "", "全出走馬の勝率を見る"));
    var all = element("ol", "rv-horses");
    race.horses.forEach(function (horse, index) {
      addHorseRow(all, horse, index + 1);
    });
    details.appendChild(all);
    card.appendChild(details);
    return card;
  }

  function render() {
    var dateEntry = data.dates.find(function (entry) { return entry.date === selectedDate; });
    if (!dateEntry) return;
    if (!selectedTrack || !dateEntry.tracks.some(function (track) { return track.code === selectedTrack; })) {
      selectedTrack = dateEntry.tracks.length ? dateEntry.tracks[0].code : null;
    }
    renderDates();
    renderTracks(dateEntry);

    var list = document.getElementById("rvRaceList");
    clear(list);
    var track = dateEntry.tracks.find(function (entry) { return entry.code === selectedTrack; });
    if (!track) {
      list.appendChild(element("p", "rv-notice", "この日の予測データはありません。"));
      return;
    }
    renderGoings(track);
    if (conditionsData) renderConditions(conditionsData, track.name);
    track.races.forEach(function (race) {
      list.appendChild(renderRace(track, race));
    });
  }

  function showError(error) {
    var notice = document.getElementById("rvNotice");
    clear(notice);
    notice.appendChild(element("p", "", "RACEVERSE予測の読み込みに失敗しました。ページを再読み込みしてください。"));
    console.error("Failed to load RACEVERSE predictions:", error);
  }

  function renderConditions(payload, selectedTrackName) {
    var note = document.getElementById("rvConditionNote");
    var container = document.getElementById("rvConditionTable");
    clear(container);
    var title = document.getElementById("rvConditionTitle");
    var conditions = payload.conditions.filter(function (condition) {
      return !selectedTrackName || condition.track === selectedTrackName;
    });
    var threshold = Number(payload.highlight_roi_pct) || 100;
    if (title) {
      title.textContent = "formation：" +
        (selectedTrackName || "競馬場") + "の条件別成績";
    }
    note.textContent = "評価期間: " + payload.evaluation_period +
      " ・ クラス・芝ダート・距離・馬場の組み合わせを表示（" + payload.minimum_bets +
      "件以上(重賞G1〜G3は" + (payload.minimum_bets_graded || payload.minimum_bets) +
      "件以上）。対象クラスは2勝クラス以上、距離は実距離単位です。件数が少ない条件ほど偶然の影響が大きくなります。クラスはレース名・GradeCDに基づく実クラス名です。" +
      "回収率は確定払戻を使った事後集計で、多数の条件の探索による偏りがあります。将来の利益を保証しません。" +
      (payload.highlight_roi_pct ? " 回収率" + threshold + "%超の条件は色付きで強調しています。" : "");

    if (!conditions.length) {
      container.appendChild(element("p", "rv-condition-empty", "条件に該当するデータはありません。"));
      return;
    }

    var table = element("table", "rv-condition-table");
    var head = element("thead");
    var headerRow = element("tr");
    ["クラス", "芝/ダ", "距離", "馬場", "件数", "単勝的中率", "複勝的中率", "単勝回収率", "複勝回収率"]
      .forEach(function (label) {
        var header = element("th", "", label);
        header.scope = "col";
        headerRow.appendChild(header);
      });
    head.appendChild(headerRow);
    table.appendChild(head);

    var body = element("tbody");
    conditions.forEach(function (condition) {
      var roiValue = Number(condition.win_roi_pct);
      var over = roiValue > threshold;
      var row = element("tr", over ? "rv-condition-over" : "");
      [
        condition.class,
        condition.surface,
        condition.distance,
        condition.going,
        Number(condition.bets).toLocaleString("ja-JP"),
        Number(condition.win_hit_rate_pct).toFixed(1) + "%",
        Number(condition.place_hit_rate_pct).toFixed(1) + "%"
      ].forEach(function (value) {
        row.appendChild(element("td", "", String(value)));
      });
      var winRoiCell = element("td", over ? "rv-roi-positive" : "");
      winRoiCell.appendChild(roiButton(condition, "win_roi_pct", "単勝回収率"));
      row.appendChild(winRoiCell);
      var placeRoi = Number(condition.place_roi_pct);
      var placeRoiCell = element("td", placeRoi > threshold ? "rv-roi-positive" : "");
      placeRoiCell.appendChild(roiButton(condition, "place_roi_pct", "複勝回収率"));
      row.appendChild(placeRoiCell);
      body.appendChild(row);
    });
    table.appendChild(body);
    var wrapper = element("div", "rv-condition-table-scroll");
    wrapper.appendChild(table);
    container.appendChild(wrapper);
  }

  function roiButton(condition, metric, label) {
    var value = Number(condition[metric]);
    var button = element("button", "rv-roi-button", value.toFixed(1) + "%");
    button.type = "button";
    button.setAttribute("aria-label", label + " " + value.toFixed(1) + "%、年別成績を表示");
    button.addEventListener("click", function () {
      showYearlyResults(condition, label);
    });
    return button;
  }

  function showYearlyResults(condition, selectedMetric) {
    var dialog = document.getElementById("rvYearlyDialog");
    if (!dialog) {
      dialog = element("dialog", "rv-yearly-dialog");
      dialog.id = "rvYearlyDialog";
      dialog.addEventListener("click", function (event) {
        if (event.target === dialog) dialog.close();
      });
      document.body.appendChild(dialog);
    }
    clear(dialog);
    var heading = element(
      "h2",
      "",
      condition.class + "・" + condition.surface + " " +
        condition.distance + "・" + condition.going + "の年別成績"
    );
    dialog.appendChild(heading);
    dialog.appendChild(element(
      "p",
      "rv-yearly-dialog-note",
      selectedMetric + "から表示しています。年別件数と単勝・複勝回収率を掲載します。" +
        "対象期間: " + conditionsData.evaluation_period + "（初年・最終年は期間内のみ）。"
    ));

    var close = element("button", "rv-yearly-dialog-close", "閉じる");
    close.type = "button";
    close.addEventListener("click", function () { dialog.close(); });
    dialog.appendChild(close);

    var table = element("table", "rv-yearly-table");
    var head = element("thead");
    var header = element("tr");
    ["年", "件数", "単勝回収率", "複勝回収率"].forEach(function (label) {
      var cell = element("th", "", label);
      cell.scope = "col";
      header.appendChild(cell);
    });
    head.appendChild(header);
    table.appendChild(head);
    var body = element("tbody");
    condition.yearly.forEach(function (year) {
      var row = element("tr");
      [
        year.year + "年",
        Number(year.bets).toLocaleString("ja-JP"),
        Number(year.win_roi_pct).toFixed(1) + "%",
        Number(year.place_roi_pct).toFixed(1) + "%"
      ].forEach(function (value) {
        row.appendChild(element("td", "", String(value)));
      });
      body.appendChild(row);
    });
    table.appendChild(body);
    dialog.appendChild(table);
    if (typeof dialog.showModal === "function") dialog.showModal();
  }

  function loadConditions() {
    fetch(conditionsUrl, { cache: "no-store" })
      .then(function (response) {
        if (!response.ok) throw new Error("HTTP " + response.status);
        return response.json();
      })
      .then(function (payload) {
        if (!payload || !Array.isArray(payload.conditions) || !payload.evaluation_period ||
            payload.conditions.some(function (condition) {
              return !Array.isArray(condition.yearly) ||
                !isFinite(Number(condition.win_roi_pct)) ||
                !isFinite(Number(condition.place_roi_pct));
            })) {
          throw new Error("Invalid RACEVERSE condition data");
        }
        conditionsData = payload;
        if (data) render();
      })
      .catch(function (error) {
        document.getElementById("rvConditionNote").textContent =
          "条件別成績の読み込みに失敗しました。ページを再読み込みしてください。";
        console.error("Failed to load RACEVERSE condition data:", error);
      });
  }

  loadConditions();

  fetch(predictionsUrl, { cache: "no-store" })
    .then(function (response) {
      if (!response.ok) throw new Error("HTTP " + response.status);
      return response.json();
    })
    .then(function (payload) {
      data = payload;
      if (data.engine !== "RACEVERSE" || !Array.isArray(data.dates) || !data.dates.length) {
        throw new Error("Invalid RACEVERSE site data");
      }
      document.getElementById("rvUpdatedAt").textContent = "最終更新: " + data.generated_at;
      document.getElementById("rvModelDate").textContent = "モデル基準日: " + data.model_as_of +
        (data.training_data_through ? " / 確定結果: " + data.training_data_through : "");
      var notice = document.getElementById("rvNotice");
      clear(notice);
      notice.appendChild(element(
        "p", "",
        "対象レース " + data.predicted_race_count + " / " + data.scheduled_race_count +
          "（未勝利・新馬 " + (data.excluded_race_count || 0) + " レースを除外、出馬表未登録・能力スコア不足などで " +
          data.not_predicted_race_count + " レースは未予測）"
      ));
      notice.appendChild(element(
        "p", "",
        "各レース " + Number(data.simulations_per_race).toLocaleString("ja-JP") +
          " 回シミュレーション。勝率は推定値であり、的中や利益を保証しません。"
      ));
      selectedDate = data.dates[0].date;
      render();
    })
    .catch(showError);
})();
