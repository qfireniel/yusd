import assert from "node:assert/strict";
import test from "node:test";

import { estimatePrice } from "./model.js";

const model = {
  numeric_columns: ["ram_gb", "touchscreen", "is_laptop_type"],
  numeric_medians: [8, 0, 1],
  numeric_missing_indices: [0],
  categorical_columns: ["brand"],
  categorical_categories: [["dell", "hp"]],
  trees: [
    {
      left: Int32Array.from([1, -1, -1]),
      right: Int32Array.from([2, -1, -1]),
      feature: Int32Array.from([5, -2, -2]),
      threshold: Float32Array.from([0.5, -2, -2]),
      value: Float32Array.from([0, 100, 200]),
    },
    {
      left: Int32Array.from([1, -1, -1]),
      right: Int32Array.from([2, -1, -1]),
      feature: Int32Array.from([3, -2, -2]),
      threshold: Float32Array.from([0.5, -2, -2]),
      value: Float32Array.from([0, 100, 300]),
    },
  ],
};

test("estimates locally using categorical and missing-value features", () => {
  assert.equal(estimatePrice(model, { brand: "hp", ram_gb: "" }), 250);
});

test("validates numeric values before estimating", () => {
  assert.throws(
    () => estimatePrice(model, { brand: "dell", ram_gb: "0" }),
    /ram gb must be at least 1/,
  );
});
