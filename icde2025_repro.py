import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


BASE_DIR = Path(__file__).resolve().parent


DATASETS = {
    "facebook": {
        "path": BASE_DIR / "facebook_combined-data" / "facebook_combined.txt",
        "limit": None,
    },
    "lastfm": {
        "path": BASE_DIR / "lastfm-data" / "lastfm.txt",
        "limit": None,
    },
}


@dataclass
class ExperimentResult:
    dataset: str
    metric: str
    attack: str
    defense: str
    epsilon: float
    beta: float
    gamma: float
    n_genuine: int
    n_fake: int
    n_total: int
    n_targets: int
    edge_budget: int
    baseline_sum: float
    attacked_sum: float
    gain: float
    mean_gain: float
    relative_gain: float
    detected: int
    detection_precision: float
    detection_recall: float


def load_edge_list(path, limit=None):
    edges = []
    max_node = -1
    suffix = Path(path).suffix.lower()
    with open(path, "r", newline="") as f:
        if suffix == ".csv":
            reader = csv.reader(f)
            header = next(reader, None)
            for row_idx, row in enumerate(reader):
                if limit is not None and row_idx >= limit:
                    break
                if not row:
                    continue
                i, j = int(row[0]), int(row[1])
                edges.append((i, j))
                max_node = max(max_node, i, j)
        else:
            for row_idx, line in enumerate(f):
                if limit is not None and len(edges) >= limit:
                    break
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                i, j = map(int, line.split()[:2])
                edges.append((i, j))
                max_node = max(max_node, i, j)
    return edges, max_node + 1


def build_adjacency(edges, n):
    adj = np.zeros((n, n), dtype=bool)
    for i, j in edges:
        if i == j:
            continue
        adj[i, j] = True
        adj[j, i] = True
    return adj


def rr_keep_probability(epsilon):
    return math.exp(epsilon) / (math.exp(epsilon) + 1.0)


def perturb_bits(bits, epsilon, rng):
    keep = rr_keep_probability(epsilon)
    flips = rng.random(bits.shape) > keep
    return np.logical_xor(bits, flips)


def perturb_degree(degree, epsilon, rng, min_value=0, max_value=None):
    noisy = degree + rng.laplace(0.0, 1.0 / max(epsilon, 1e-12), size=np.shape(degree))
    if max_value is None:
        return np.maximum(min_value, noisy)
    return np.clip(noisy, min_value, max_value)


def estimate_degree_from_rr(perturbed_adj, epsilon):
    n = perturbed_adj.shape[0]
    keep = rr_keep_probability(epsilon)
    flip = 1.0 - keep
    raw = perturbed_adj.sum(axis=1).astype(float)
    denom = keep - flip
    return (raw - flip * (n - 1)) / denom


def degree_centrality_from_degree(degrees, n):
    if n <= 1:
        return np.zeros_like(degrees, dtype=float)
    return degrees.astype(float) / (n - 1)


def local_clustering(adj, nodes):
    coeffs = np.zeros(len(nodes), dtype=float)
    for out_idx, node in enumerate(nodes):
        neigh = np.flatnonzero(adj[node])
        d = len(neigh)
        if d < 2:
            coeffs[out_idx] = 0.0
            continue
        sub = adj[np.ix_(neigh, neigh)]
        triangles_twice = sub.sum()
        coeffs[out_idx] = triangles_twice / (d * (d - 1))
    return coeffs


def defend_graph(attacked, targets, n_genuine, defense):
    total = attacked.shape[0]
    if defense == "none":
        return attacked, np.zeros(total, dtype=bool)

    detected = np.zeros(total, dtype=bool)
    if defense == "oracle":
        detected[n_genuine:] = True
    elif defense == "target-overlap":
        target_set = np.zeros(total, dtype=bool)
        target_set[targets] = True
        scores = attacked[:, targets].sum(axis=1).astype(float)
        degrees = attacked.sum(axis=1).astype(float)
        target_ratio = scores / np.maximum(degrees, 1.0)
        detected = (target_ratio >= 0.9) & (degrees >= 10) & ~target_set
    else:
        raise ValueError(f"unknown defense: {defense}")

    defended = attacked.copy()
    defended[detected, :] = False
    defended[:, detected] = False
    return defended, detected


def detection_metrics(detected, n_genuine):
    if detected.size == 0:
        return 0, float("nan"), float("nan")
    fake_mask = np.zeros_like(detected, dtype=bool)
    fake_mask[n_genuine:] = True
    tp = int(np.sum(detected & fake_mask))
    fp = int(np.sum(detected & ~fake_mask))
    fake_count = int(np.sum(fake_mask))
    detected_count = int(np.sum(detected))
    precision = tp / detected_count if detected_count else float("nan")
    recall = tp / fake_count if fake_count else float("nan")
    return detected_count, precision, recall


def choose_targets(adj, gamma, rng, mode="top-degree"):
    n = adj.shape[0]
    count = max(1, int(round(gamma * n)))
    count = min(count, n)
    if mode == "random":
        return np.sort(rng.choice(n, count, replace=False))
    degrees = adj.sum(axis=1)
    return np.argsort(degrees)[-count:]


def average_perturbed_degree(adj, epsilon, rng, sample_size=256):
    n = adj.shape[0]
    if n <= sample_size:
        sample = np.arange(n)
    else:
        sample = rng.choice(n, sample_size, replace=False)
    perturbed = perturb_bits(adj[sample], epsilon, rng)
    return float(perturbed.sum(axis=1).mean())


def init_attacked_graph(genuine_adj, n_fake):
    n = genuine_adj.shape[0]
    total = n + n_fake
    attacked = np.zeros((total, total), dtype=bool)
    attacked[:n, :n] = genuine_adj
    return attacked


def add_edge(adj, i, j):
    if i == j:
        return
    adj[i, j] = True
    adj[j, i] = True


def apply_degree_attack(genuine_adj, targets, attack, epsilon, beta, rng):
    n = genuine_adj.shape[0]
    n_fake = max(1, int(round(beta * n)))
    total = n + n_fake
    attacked = init_attacked_graph(genuine_adj, n_fake)
    fake_nodes = np.arange(n, total)
    edge_budget = max(1, min(total - 1, int(math.floor(average_perturbed_degree(genuine_adj, epsilon, rng)))))

    all_nodes = np.arange(total)
    for fake in fake_nodes:
        if attack == "rva":
            candidates = all_nodes[all_nodes != fake]
            chosen = rng.choice(candidates, min(edge_budget, len(candidates)), replace=False)
        elif attack == "rna":
            chosen = np.array([rng.choice(targets)])
            base = np.zeros(total, dtype=bool)
            base[chosen] = True
            base = perturb_bits(base, epsilon, rng)
            base[fake] = False
            chosen = np.flatnonzero(base)
        elif attack == "mga":
            budget = min(edge_budget, len(targets))
            chosen = rng.choice(targets, budget, replace=False)
        else:
            raise ValueError(f"unknown attack: {attack}")

        for node in chosen:
            add_edge(attacked, fake, int(node))

    before = degree_centrality_from_degree(genuine_adj.sum(axis=1), total)[targets]
    after = degree_centrality_from_degree(attacked.sum(axis=1), total)[targets]
    return before, after, n_fake, edge_budget, attacked


def apply_clustering_attack(genuine_adj, targets, attack, epsilon, beta, rng):
    n = genuine_adj.shape[0]
    n_fake = max(2, int(round(beta * n)))
    total = n + n_fake
    attacked = init_attacked_graph(genuine_adj, n_fake)
    fake_nodes = np.arange(n, total)
    edge_budget = max(2, min(total - 1, int(math.floor(average_perturbed_degree(genuine_adj, epsilon, rng)))))

    all_nodes = np.arange(total)
    if attack == "mga":
        # Prioritize fake-fake links, then attach fake pairs to target nodes.
        for idx in range(0, len(fake_nodes) - 1, 2):
            u, v = int(fake_nodes[idx]), int(fake_nodes[idx + 1])
            add_edge(attacked, u, v)
            target_order = rng.permutation(targets)
            for t in target_order[: max(1, edge_budget - 1)]:
                add_edge(attacked, u, int(t))
                add_edge(attacked, v, int(t))
    else:
        for fake in fake_nodes:
            if attack == "rva":
                candidates = all_nodes[all_nodes != fake]
                chosen = rng.choice(candidates, min(edge_budget, len(candidates)), replace=False)
            elif attack == "rna":
                chosen = np.array([rng.choice(targets)])
                base = np.zeros(total, dtype=bool)
                base[chosen] = True
                base = perturb_bits(base, epsilon, rng)
                base[fake] = False
                chosen = np.flatnonzero(base)
            else:
                raise ValueError(f"unknown attack: {attack}")
            for node in chosen:
                add_edge(attacked, fake, int(node))

    before = local_clustering(init_attacked_graph(genuine_adj, n_fake), targets)
    after = local_clustering(attacked, targets)
    return before, after, n_fake, edge_budget, attacked


def run_one(dataset, metric, attack, defense, epsilon, beta, gamma, seed, target_mode):
    info = DATASETS[dataset]
    edges, n = load_edge_list(info["path"], info["limit"])
    genuine_adj = build_adjacency(edges, n)
    rng = np.random.default_rng(seed)
    targets = choose_targets(genuine_adj, gamma, rng, target_mode)

    if metric == "degree":
        before, after, n_fake, edge_budget, attacked = apply_degree_attack(
            genuine_adj, targets, attack, epsilon, beta, rng
        )
        defended, detected = defend_graph(attacked, targets, n, defense)
        if defense != "none":
            after = degree_centrality_from_degree(defended.sum(axis=1), defended.shape[0])[targets]
    elif metric == "clustering":
        before, after, n_fake, edge_budget, attacked = apply_clustering_attack(
            genuine_adj, targets, attack, epsilon, beta, rng
        )
        defended, detected = defend_graph(attacked, targets, n, defense)
        if defense != "none":
            after = local_clustering(defended, targets)
    else:
        raise ValueError(f"unknown metric: {metric}")

    deltas = np.abs(after - before)
    gain = float(deltas.sum())
    baseline_sum = float(before.sum())
    attacked_sum = float(after.sum())
    relative_gain = gain / baseline_sum if baseline_sum > 0 else float("nan")
    detected_count, det_precision, det_recall = detection_metrics(detected, n)
    return ExperimentResult(
        dataset=dataset,
        metric=metric,
        attack=attack,
        defense=defense,
        epsilon=epsilon,
        beta=beta,
        gamma=gamma,
        n_genuine=n,
        n_fake=n_fake,
        n_total=n + n_fake,
        n_targets=len(targets),
        edge_budget=edge_budget,
        baseline_sum=baseline_sum,
        attacked_sum=attacked_sum,
        gain=gain,
        mean_gain=float(deltas.mean()),
        relative_gain=float(relative_gain),
        detected=detected_count,
        detection_precision=float(det_precision),
        detection_recall=float(det_recall),
    )


def print_results(results):
    header = (
        "dataset,metric,attack,defense,epsilon,beta,gamma,n,m,N,targets,"
        "edge_budget,baseline_sum,attacked_sum,gain,mean_gain,relative_gain,"
        "detected,det_precision,det_recall"
    )
    print(header)
    for r in results:
        print(
            f"{r.dataset},{r.metric},{r.attack},{r.defense},"
            f"{r.epsilon:.4g},{r.beta:.4g},{r.gamma:.4g},"
            f"{r.n_genuine},{r.n_fake},{r.n_total},{r.n_targets},{r.edge_budget},"
            f"{r.baseline_sum:.8g},{r.attacked_sum:.8g},{r.gain:.8g},"
            f"{r.mean_gain:.8g},{r.relative_gain:.8g},"
            f"{r.detected},{r.detection_precision:.8g},{r.detection_recall:.8g}"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reproduce ICDE 2025 RVA/RNA/MGA attacks on graph LDP metrics."
    )
    parser.add_argument("--dataset", choices=DATASETS, default="facebook")
    parser.add_argument("--metric", choices=["degree", "clustering", "both"], default="both")
    parser.add_argument("--attack", choices=["rva", "rna", "mga", "all"], default="all")
    parser.add_argument(
        "--defense",
        choices=["none", "oracle", "target-overlap", "all"],
        default="none",
        help="defense to apply before metric estimation",
    )
    parser.add_argument("--epsilon", type=float, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--beta", type=float, default=0.001, help="fraction of fake users")
    parser.add_argument("--gamma", type=float, default=0.05, help="fraction of target users")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--target-mode", choices=["top-degree", "random"], default="top-degree")
    return parser.parse_args()


def main():
    args = parse_args()
    metrics = ["degree", "clustering"] if args.metric == "both" else [args.metric]
    attacks = ["rva", "rna", "mga"] if args.attack == "all" else [args.attack]
    defenses = ["none", "target-overlap", "oracle"] if args.defense == "all" else [args.defense]
    results = []
    for epsilon in args.epsilon:
        for metric in metrics:
            for attack in attacks:
                for defense in defenses:
                    results.append(
                        run_one(
                            dataset=args.dataset,
                            metric=metric,
                            attack=attack,
                            defense=defense,
                            epsilon=epsilon,
                            beta=args.beta,
                            gamma=args.gamma,
                            seed=args.seed,
                            target_mode=args.target_mode,
                        )
                    )
    print_results(results)


if __name__ == "__main__":
    main()
