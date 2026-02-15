import json
from pathlib import Path

import matplotlib.pyplot as plt
import yaml
from tqdm import tqdm

from alphaslab.evaluators import VoronoiEvaluator
from alphaslab.mcts import MCTSNode, generate_attention_heatmap
from alphaslab.assets.slab import Slab
from alphaslab.assets.slab_library import L_shape

############################################################
NUM_SAMPLES = 5
ROLLOUT_DEPTH = 8
MCTS_ITERATIONS = 100000
MAX_CHILDREN = 20

CONFIG_PATH = Path(__file__).parent / "configs" / "default.yaml"
RESULTS_DIR = Path(__file__).parent / "results"
############################################################


# load config
with CONFIG_PATH.open() as f:
    config = yaml.safe_load(f)

# initialise slab object
slab_config = config["slab_params"]
shape_config = slab_config["shape"]
material_config = slab_config["material"]
column_config = slab_config["columns"]
loading_config = config["loading"]

slab_geometry = L_shape(
    rows=shape_config["height"],
    cols=shape_config["width"],
    cutout_cols=shape_config["cutout_w"],
    cutout_rows=shape_config["cutout_h"],
)

slab = Slab(slab_geometry=slab_geometry, column_spacing=column_config["spacing"])


def save_heatmap(root: MCTSNode, grid_shape: tuple[int, int], path: Path, title: str = "") -> None:
    heatmap = generate_attention_heatmap(root, grid_shape)
    fig, ax = plt.subplots()
    ax.imshow(heatmap, cmap="hot", origin="upper")
    ax.set_title(f"{title} — MCTS visits")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_dataset(slab: Slab, num_samples: int = NUM_SAMPLES):
    """ """

    # Determine next run ID (e.g. 001, 002, ...)
    heatmaps_root = RESULTS_DIR / "heatmaps"
    heatmaps_root.mkdir(parents=True, exist_ok=True)
    existing = sorted(p.name for p in heatmaps_root.iterdir() if p.is_dir() and p.name.isdigit())
    run_id = f"{int(existing[-1]) + 1:03d}" if existing else "001"
    run_dir = heatmaps_root / run_id
    run_dir.mkdir()

    dataset = []

    evaluator = VoronoiEvaluator(
        shear_limit=material_config["max_shear"],
        bending_limit=material_config["max_moment"],
        moment_k=loading_config["moment_k"],
        load_density=loading_config["load_density"],
        grid_scale=loading_config["grid_scale"],
    )

    for i in tqdm(range(num_samples), "Generating dataset..."):
        root = MCTSNode(
            columns=[],
            slab_geometry=slab.geometry,
            evaluator=evaluator,
            min_radius=column_config["spacing"],
            max_children=MAX_CHILDREN,
        )

        # Run MCTS for fixed iterations per sample
        for _ in tqdm(range(MCTS_ITERATIONS), f"Running simulation no. {i}..."):
            node = root

            while not node.get_legal_actions() and node.children:
                node = node.best_child()

            if node.get_legal_actions():
                node = node.expand()

            score = node.rollout(rollout_depth=ROLLOUT_DEPTH)
            node.backpropagate(score)

        # Save attention heatmap for this sample
        save_heatmap(root, slab.geometry.shape, run_dir / f"sample_{i + 1}.png", title=f"Sample {i + 1}")

        # Pick the best result by greedily traversing the tree
        best_node = root
        while best_node.children:
            best_node = best_node.best_child(c_param=0.0)

        # Verify it passes the geometric check
        final_score = evaluator.evaluate(slab.geometry, best_node.columns)

        if final_score > 0:
            print(f"  [Sample {i + 1}] SUCCESS: Found layout with {len(best_node.columns)} cols.")  # noqa: T201

            # Save render of the valid configuration
            slab.columns = best_node.columns
            slab.render(save_path=run_dir / f"solution_{i + 1}.png")
            slab.columns = []

            entry = {
                "slab_shape": slab.geometry.tolist(),  # Convert numpy to list for JSON
                "columns": [c.to_dict() for c in best_node.columns],
                "score": final_score,
            }
            dataset.append(entry)
        else:
            print(f"  [Sample {i + 1}] FAIL: Could not converge.")  # noqa: T201

    # Save to file
    with Path.open(RESULTS_DIR / "mcts_candidates.json", "w") as f:
        json.dump(dataset, f)
    print(f"Dataset saved. Heatmaps written to {run_dir}")  # noqa: T201


if __name__ == "__main__":
    generate_dataset(slab=slab, num_samples=NUM_SAMPLES)
