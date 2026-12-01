const NUMERIC_LIMITS = {
  cpu_generation: [1, 30],
  cpu_speed_ghz: [0.1, 10],
  ram_gb: [1, 128],
  ssd_gb: [1, 100000],
  hdd_gb: [1, 100000],
  screen_inch: [7, 20],
  resolution_width: [320, 10000],
  num_features: [0, 100],
};

const LOWERCASE_CATEGORIES = new Set(["brand", "gpu", "os", "storage_type"]);
const NODE_BYTES = 20;

export async function decodeModel(payload) {
  if (payload.version !== 1 || typeof DecompressionStream === "undefined") {
    throw new Error("This browser cannot load the price model.");
  }

  const compressed = Uint8Array.from(atob(payload.forest_gzip_base64), (char) =>
    char.charCodeAt(0),
  );
  const decompressed = await new Response(
    new Blob([compressed]).stream().pipeThrough(new DecompressionStream("gzip")),
  ).arrayBuffer();

  const expectedNodes = payload.trees.reduce(
    (total, tree) => total + tree.node_count,
    0,
  );
  if (decompressed.byteLength !== expectedNodes * NODE_BYTES) {
    throw new Error("The downloaded price model is incomplete.");
  }

  const left = new Int32Array(decompressed, 0, expectedNodes);
  const right = new Int32Array(decompressed, expectedNodes * 4, expectedNodes);
  const feature = new Int32Array(decompressed, expectedNodes * 8, expectedNodes);
  const threshold = new Float32Array(decompressed, expectedNodes * 12, expectedNodes);
  const value = new Float32Array(decompressed, expectedNodes * 16, expectedNodes);
  const trees = payload.trees.map(({ offset, node_count }) => {
    const end = offset + node_count;
    return {
      left: left.subarray(offset, end),
      right: right.subarray(offset, end),
      feature: feature.subarray(offset, end),
      threshold: threshold.subarray(offset, end),
      value: value.subarray(offset, end),
    };
  });

  return { ...payload, trees };
}

function prepareFeatures(model, form) {
  const input = { ...form, is_laptop_type: 1 };
  const numericValues = model.numeric_columns.map((column) => {
    if (column === "touchscreen" || column === "backlit_keyboard" || column === "is_laptop_type") {
      return Number(Boolean(input[column]));
    }

    const rawValue = input[column];
    if (rawValue === "" || rawValue === null || rawValue === undefined) {
      return null;
    }

    const value = Number(rawValue);
    if (!Number.isFinite(value)) {
      throw new Error(`${column.replaceAll("_", " ")} must be a number.`);
    }
    const limits = NUMERIC_LIMITS[column];
    if (limits && value < limits[0]) {
      throw new Error(`${column.replaceAll("_", " ")} must be at least ${limits[0]}.`);
    }
    if (limits && value > limits[1]) {
      throw new Error(`${column.replaceAll("_", " ")} must be no more than ${limits[1]}.`);
    }
    return value;
  });

  const features = numericValues.map((value, index) =>
    value === null ? model.numeric_medians[index] : value,
  );
  for (const index of model.numeric_missing_indices) {
    features.push(numericValues[index] === null ? 1 : 0);
  }

  model.categorical_columns.forEach((column, index) => {
    const rawValue = input[column];
    if (typeof rawValue !== "string" || !rawValue.trim()) {
      throw new Error(`${column.replaceAll("_", " ")} is required.`);
    }
    const value = LOWERCASE_CATEGORIES.has(column)
      ? rawValue.trim().toLowerCase()
      : rawValue.trim();
    for (const category of model.categorical_categories[index]) {
      features.push(category === value ? 1 : 0);
    }
  });

  return features;
}

export function estimatePrice(model, form) {
  const features = prepareFeatures(model, form);
  let total = 0;

  for (const tree of model.trees) {
    let node = 0;
    while (tree.left[node] !== -1) {
      const featureIndex = tree.feature[node];
      node =
        features[featureIndex] <= tree.threshold[node]
          ? tree.left[node]
          : tree.right[node];
    }
    total += tree.value[node];
  }

  return Math.round((total / model.trees.length) * 100) / 100;
}
