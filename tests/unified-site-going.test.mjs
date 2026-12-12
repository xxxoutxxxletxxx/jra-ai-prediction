import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import vm from "node:vm";

const context = {};
vm.runInNewContext(
  readFileSync(new URL("../docs/app.js", import.meta.url), "utf8"),
  context,
);

test("going selection changes horse order and date recommendation", () => {
  const dateData = {
    tracks: {
      "06": {
        name: "中山",
        races: {
          "1": [
            {
              umaban: 1,
              bamei: "Horse 1",
              score: 0.7,
              going_probabilities: { good: 0.7, yielding: 0.5, soft: 0.3, heavy: 0.2 },
            },
            {
              umaban: 2,
              bamei: "Horse 2",
              score: 0.3,
              going_probabilities: { good: 0.3, yielding: 0.5, soft: 0.7, heavy: 0.8 },
            },
          ],
        },
      },
    },
  };

  const good = context.horsesForGoing(dateData.tracks["06"].races["1"], "good");
  const soft = context.horsesForGoing(dateData.tracks["06"].races["1"], "soft");
  assert.deepEqual(Array.from(good, (horse) => horse.umaban), [1, 2]);
  assert.deepEqual(Array.from(soft, (horse) => horse.umaban), [2, 1]);
  assert.equal(context.recommendationForGoing(dateData, "good").umaban, 1);
  assert.equal(context.recommendationForGoing(dateData, "soft").umaban, 2);
});

test("legacy archive data without scenarios keeps its saved recommendation", () => {
  const recommendation = { umaban: 3, score: 0.5 };
  const dateData = { recommendation, tracks: {} };
  assert.equal(context.recommendationForGoing(dateData, "heavy"), recommendation);
});
