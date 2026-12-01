import base64
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import app


OUTPUT = ROOT / "web" / "public" / "model.json"
NODE_DTYPE = np.dtype(
    [
        ("left", "<i4"),
        ("right", "<i4"),
        ("feature", "<i4"),
        ("threshold", "<f4"),
        ("value", "<f4"),
    ]
)


def json_category(value):
    if pd.isna(value):
        return None
    return str(value)


def main():
    if not app.DATASET.exists():
        raise FileNotFoundError("Dataset not found: {}".format(app.DATASET))

    app.train_model()
    if not app.MODEL_STATE["ready"]:
        raise RuntimeError(
            "Could not train the browser model: {}".format(
                app.MODEL_STATE["error"] or "unknown training error"
            )
        )

    model = app.MODEL_STATE["model"]
    preprocessor = model.named_steps["columntransformer"]
    numeric_imputer = preprocessor.named_transformers_["num"].named_steps["impute"]
    encoder = preprocessor.named_transformers_["cat"]
    forest = model.named_steps["randomforestregressor"]

    trees = []
    total_nodes = 0
    for estimator in forest.estimators_:
        tree = estimator.tree_
        trees.append(
            {
                "offset": total_nodes,
                "node_count": int(tree.node_count),
            }
        )
        total_nodes += tree.node_count

    nodes = np.empty(total_nodes, dtype=NODE_DTYPE)
    for tree_info, estimator in zip(trees, forest.estimators_):
        tree = estimator.tree_
        start = tree_info["offset"]
        end = start + tree.node_count
        nodes["left"][start:end] = tree.children_left
        nodes["right"][start:end] = tree.children_right
        nodes["feature"][start:end] = tree.feature
        nodes["threshold"][start:end] = tree.threshold
        nodes["value"][start:end] = tree.value[:, 0, 0]

    forest_bytes = b"".join(
        nodes[column].tobytes()
        for column in ("left", "right", "feature", "threshold", "value")
    )
    compressed_forest = gzip.compress(forest_bytes, compresslevel=9, mtime=0)
    payload = {
        "version": 1,
        "training_rows": int(app.MODEL_STATE["rows"]),
        "numeric_columns": app.NUMERIC_COLUMNS,
        "numeric_medians": numeric_imputer.statistics_.tolist(),
        "numeric_missing_indices": numeric_imputer.indicator_.features_.tolist(),
        "categorical_columns": app.CATEGORICAL_COLUMNS,
        "categorical_categories": [
            [json_category(value) for value in categories]
            for categories in encoder.categories_
        ],
        "options": app.MODEL_STATE["options"],
        "trees": trees,
        "forest_gzip_base64": base64.b64encode(compressed_forest).decode("ascii"),
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(
        "Wrote {} ({} trees, {} nodes).".format(
            OUTPUT, len(trees), total_nodes
        )
    )


if __name__ == "__main__":
    main()
