import argparse
import math
from dataclasses import dataclass

import numpy as np

import check_eval as check
import icde2025_repro as base


DEFAULT_EPSILONS = [2.5, 4.5]
DEFAULT_ATTACKS = ["rva", "rna", "mga"]
DEFAULT_METRICS = ["degree", "clustering"]


@dataclass
class Row:
    dataset: str
    metric: str
    attack: str
    defense: str
    epsilon: float
    beta: float
    gamma: float
    n: int
    m: int
    total: int
    targets: int
    edge_budget: int
    baseline_sum: float
    result_sum: float
    gain: float
    mean_gain: float
    relative_gain: float
    detected: int
    precision: float
    recall: float
    f1: float
    l_inf_error: float
    beta_hat: float = 0.0


def rr_keep_probability(epsilon):
    return math.exp(epsilon) / (math.exp(epsilon) + 1.0)


def split_epsilon(epsilon, split):
    split = min(max(float(split), 1e-6), 1.0 - 1e-6)
    return epsilon * split, epsilon * (1.0 - split)


def two_round_genuine_agreement(epsilon1, epsilon2):
    keep1 = rr_keep_probability(epsilon1)
    keep2 = rr_keep_probability(epsilon2)
    flip1 = 1.0 - keep1
    flip2 = 1.0 - keep2
    return keep1 * keep2 + flip1 * flip2


def normalize01(values):
    values = np.asarray(values, dtype=float)
    out = np.zeros_like(values, dtype=float)
    finite = np.isfinite(values)
    if not np.any(finite):
        return out
    lo = float(np.min(values[finite]))
    hi = float(np.max(values[finite]))
    if hi - lo < 1e-12:
        return out
    out[finite] = (values[finite] - lo) / (hi - lo)
    return out


def symmetrize(report):
    graph = np.logical_or(report, report.T)
    np.fill_diagonal(graph, False)
    return graph


def row_agreements(a, b):
    same = a == b
    np.fill_diagonal(same, False)
    return same.sum(axis=1).astype(float) / max(a.shape[0] - 1, 1)


def sample_fake_row(total, fake_node, targets, genuine_adj, attack, metric, epsilon, edge_budget, rng):
    row = np.zeros(total, dtype=bool)
    candidates = np.arange(total)
    candidates = candidates[candidates != fake_node]

    if attack == "rva":
        chosen = rng.choice(candidates, min(edge_budget, len(candidates)), replace=False)
        row[chosen] = True
        return row

    if attack == "rna":
        row[int(rng.choice(targets))] = True
        row = base.perturb_bits(row, epsilon, rng)
        row[fake_node] = False
        return row

    if attack == "mga" and metric == "degree":
        chosen = rng.choice(targets, min(edge_budget, len(targets)), replace=False)
        row[chosen] = True
        return row

    if attack == "mga" and metric == "clustering":
        target = int(rng.choice(targets))
        row[target] = True
        fake_nodes = np.arange(genuine_adj.shape[0], total)
        fake_nodes = fake_nodes[fake_nodes != fake_node]
        if len(fake_nodes):
            row[int(rng.choice(fake_nodes))] = True
        neighbors = np.flatnonzero(genuine_adj[target])
        if len(neighbors):
            rng.shuffle(neighbors)
            row[neighbors[: max(0, edge_budget - 2)]] = True
        row[fake_node] = False
        return row

    raise ValueError(f"unknown attack/metric combination: {attack}/{metric}")


def estimate_fake_agreement(total, targets, genuine_adj, attack, metric, epsilon1, epsilon2,
                            edge_budget, rng, samples=256):
    fake_node = total - 1
    mask = np.ones(total, dtype=bool)
    mask[fake_node] = False
    values = []
    for _ in range(max(16, samples)):
        row1 = sample_fake_row(total, fake_node, targets, genuine_adj, attack, metric,
                               epsilon1, edge_budget, rng)
        row2 = sample_fake_row(total, fake_node, targets, genuine_adj, attack, metric,
                               epsilon2, edge_budget, rng)
        values.append(float(np.mean(row1[mask] == row2[mask])))
    return float(np.mean(values))


def estimate_beta_hat(uploaded1, uploaded2, p_genuine, p_fake, beta_prior_total):
    observed = float(np.mean(row_agreements(uploaded1, uploaded2)))
    denom = p_genuine - p_fake
    if abs(denom) < 1e-9:
        return float(beta_prior_total)
    beta_hat = float(np.clip((p_genuine - observed) / denom, 0.0, 0.5))
    if beta_prior_total > 0 and beta_hat <= 0.25 * beta_prior_total:
        return float(beta_prior_total)
    return beta_hat


def attack_distribution_score(uploaded, targets, attack, metric, edge_budget):
    n = uploaded.shape[0]
    x = uploaded.astype(float)
    degree = x.sum(axis=1)
    target_hits = x[:, targets].sum(axis=1)
    target_ratio = target_hits / np.maximum(degree, 1.0)
    density = degree / max(n - 1, 1)
    expected_density = edge_budget / max(n - 1, 1)
    density_match = 1.0 - np.minimum(
        1.0, np.abs(density - expected_density) / max(expected_density, 1e-6)
    )
    outgoing_unrecip = (x * (1.0 - x.T)).sum(axis=1)
    unrecip_ratio = outgoing_unrecip / np.maximum(degree, 1.0)

    if attack == "rva":
        return 0.65 * normalize01(unrecip_ratio) + 0.35 * normalize01(density_match)

    if attack == "rna":
        target_lift = target_hits - density * len(targets)
        return (
            0.55 * normalize01(density_match)
            + 0.25 * normalize01(target_ratio)
            + 0.10 * normalize01(target_lift)
            + 0.10 * normalize01(unrecip_ratio)
        )

    if attack == "mga" and metric == "degree":
        return 0.70 * normalize01(target_ratio) + 0.20 * normalize01(target_hits) + 0.10 * normalize01(unrecip_ratio)

    if attack == "mga" and metric == "clustering":
        graph = check.symmetrize_reports(uploaded)
        triangle_score = np.zeros(n, dtype=float)
        candidate_count = min(n, max(20, len(targets) * 4))
        for node in np.argsort(target_ratio)[-candidate_count:]:
            triangles, closure = check.triangle_count_for_node(graph, int(node))
            triangle_score[node] = math.log1p(triangles) * (1.0 + closure)
        return 0.45 * normalize01(target_ratio) + 0.45 * normalize01(triangle_score) + 0.10 * normalize01(unrecip_ratio)

    raise ValueError(f"unknown attack/metric combination: {attack}/{metric}")


def ldpguard_detect(uploaded1, uploaded2, genuine_adj, targets, attack, metric,
                    epsilon1, epsilon2, beta_prior_total, max_suspects, edge_budget, rng):
    total = uploaded1.shape[0]
    p_genuine = two_round_genuine_agreement(epsilon1, epsilon2)
    p_fake = estimate_fake_agreement(total, targets, genuine_adj, attack, metric,
                                     epsilon1, epsilon2, edge_budget, rng)
    beta_hat = estimate_beta_hat(uploaded1, uploaded2, p_genuine, p_fake, beta_prior_total)
    m_hat = max(0, min(int(round(beta_hat * total)), int(max_suspects)))
    detected = np.zeros(total, dtype=bool)
    if m_hat == 0:
        return detected, beta_hat

    sims = row_agreements(uploaded1, uploaded2)
    denom = max(abs(p_fake - p_genuine), 1e-9)
    if p_fake >= p_genuine:
        stability_score = (sims - p_genuine) / denom
    else:
        stability_score = (p_genuine - sims) / denom
    distribution_score = attack_distribution_score(uploaded1, targets, attack, metric, edge_budget)
    if attack == "rna":
        combined = normalize01(distribution_score)
    else:
        combined = 0.55 * normalize01(stability_score) + 0.45 * normalize01(distribution_score)

    combined[np.asarray(targets, dtype=int)] = -np.inf
    detected[np.argsort(combined)[::-1][:m_hat]] = True
    return detected, beta_hat


def metric_values(graph, nodes, metric):
    if metric == "degree":
        return base.degree_centrality_from_degree(graph.sum(axis=1), graph.shape[0])[nodes]
    if metric == "clustering":
        return base.local_clustering(graph, nodes)
    raise ValueError(f"unknown metric: {metric}")


def detection_stats(detected, n_genuine):
    fake = np.zeros_like(detected, dtype=bool)
    fake[n_genuine:] = True
    tp = int(np.sum(detected & fake))
    fp = int(np.sum(detected & ~fake))
    fn = int(np.sum(~detected & fake))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return int(np.sum(detected)), float(precision), float(recall), float(f1)


def make_row(dataset, metric, attack, defense, epsilon, beta, gamma, n, m, total, targets,
             edge_budget, before, after, honest_before, honest_after, detected, beta_hat=0.0):
    delta = np.abs(after - before)
    gain = float(delta.sum())
    detected_count, precision, recall, f1 = detection_stats(detected, n)
    l_inf = float(np.nanmax(np.abs(honest_after - honest_before))) if len(honest_before) else float("nan")
    baseline_sum = float(before.sum())
    return Row(
        dataset=dataset,
        metric=metric,
        attack=attack,
        defense=defense,
        epsilon=epsilon,
        beta=beta,
        gamma=gamma,
        n=n,
        m=m,
        total=total,
        targets=len(targets),
        edge_budget=edge_budget,
        baseline_sum=baseline_sum,
        result_sum=float(after.sum()),
        gain=gain,
        mean_gain=float(delta.mean()) if len(delta) else float("nan"),
        relative_gain=gain / baseline_sum if baseline_sum > 0 else float("nan"),
        detected=detected_count,
        precision=precision,
        recall=recall,
        f1=f1,
        l_inf_error=l_inf,
        beta_hat=beta_hat,
    )


def evaluate_one(dataset, metric, attack, epsilon, beta, gamma, seed, target_mode,
                 epsilon_split, l_inf_scope):
    info = base.DATASETS[dataset]
    edges, n = base.load_edge_list(info["path"], info["limit"])
    genuine_adj = base.build_adjacency(edges, n)
    rng = np.random.default_rng(seed)
    targets = base.choose_targets(genuine_adj, gamma, rng, target_mode)
    report, reported_degree, m, edge_budget = check.make_report_matrix(
        genuine_adj, targets, attack, metric, epsilon, beta, rng
    )

    total = n + m
    baseline = np.zeros((total, total), dtype=bool)
    baseline[:n, :n] = genuine_adj
    attacked_graph = symmetrize(report)
    honest_nodes = np.arange(n) if l_inf_scope == "all-honest" else targets
    baseline_values = metric_values(baseline, targets, metric)
    honest_baseline = metric_values(baseline, honest_nodes, metric)

    uploaded = check.make_uploaded_matrix(report, epsilon, n, rng)
    rows = []

    rr_detected = check.rrcheck_plus_global_detect(uploaded, epsilon, n, beta)
    rr_graph = attacked_graph.copy()
    rr_graph[rr_detected, :] = False
    rr_graph[:, rr_detected] = False
    rows.append(make_row(
        dataset, metric, attack, "rrcheck_plus_global", epsilon, beta, gamma,
        n, m, total, targets, edge_budget, baseline_values,
        metric_values(rr_graph, targets, metric), honest_baseline,
        metric_values(rr_graph, honest_nodes, metric), rr_detected
    ))

    hybrid_detected = check.hybridcheck_plus_global_detect(uploaded, reported_degree, epsilon, n, beta)
    hybrid_graph = attacked_graph.copy()
    hybrid_graph[hybrid_detected, :] = False
    hybrid_graph[:, hybrid_detected] = False
    rows.append(make_row(
        dataset, metric, attack, "hybridcheck_plus_global", epsilon, beta, gamma,
        n, m, total, targets, edge_budget, baseline_values,
        metric_values(hybrid_graph, targets, metric), honest_baseline,
        metric_values(hybrid_graph, honest_nodes, metric), hybrid_detected
    ))

    epsilon1, epsilon2 = split_epsilon(epsilon, epsilon_split)
    report2, _, _, _ = check.make_report_matrix(
        genuine_adj, targets, attack, metric, epsilon, beta, np.random.default_rng(seed + 202)
    )
    uploaded1 = check.make_uploaded_matrix(report, epsilon1, n, np.random.default_rng(seed + 101))
    uploaded2 = check.make_uploaded_matrix(report2, epsilon2, n, np.random.default_rng(seed + 202))
    ldp_detected, beta_hat = ldpguard_detect(
        uploaded1, uploaded2, genuine_adj, targets, attack, metric, epsilon1, epsilon2,
        beta_prior_total=m / total if total else 0.0,
        max_suspects=m,
        edge_budget=edge_budget,
        rng=np.random.default_rng(seed + 303),
    )
    ldp_graph = attacked_graph.copy()
    ldp_graph[ldp_detected, :] = False
    ldp_graph[:, ldp_detected] = False
    rows.append(make_row(
        dataset, metric, attack, "ldpguard", epsilon, beta, gamma,
        n, m, total, targets, edge_budget, baseline_values,
        metric_values(ldp_graph, targets, metric), honest_baseline,
        metric_values(ldp_graph, honest_nodes, metric), ldp_detected, beta_hat
    ))

    return rows


def fmt(value):
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.6g}"
    return str(value)


def print_metric_table(metric, rows):
    print(f"\n------------------------------ {metric} ------------------------------")
    print(
        "attack       defense                   budget      gain        mean_gain   rel_gain    "
        "precision   recall      f1          l_inf_error detected"
    )
    print("-" * 113)
    for row in rows:
        print(
            f"{row.attack:<12} "
            f"{row.defense:<24} "
            f"{row.edge_budget:>8} "
            f"{fmt(row.gain):>10} "
            f"{fmt(row.mean_gain):>10} "
            f"{fmt(row.relative_gain):>10} "
            f"{fmt(row.precision):>10} "
            f"{fmt(row.recall):>10} "
            f"{fmt(row.f1):>10} "
            f"{fmt(row.l_inf_error):>12} "
            f"{row.detected:>8}",
            flush=True,
        )


def run_grouped(dataset, epsilons, metrics, attacks, beta, gamma, seed, target_mode,
                epsilon_split, l_inf_scope):
    for epsilon in epsilons:
        grouped = {metric: [] for metric in metrics}
        meta = None
        for metric in metrics:
            for attack in attacks:
                rows = evaluate_one(
                    dataset=dataset,
                    metric=metric,
                    attack=attack,
                    epsilon=epsilon,
                    beta=beta,
                    gamma=gamma,
                    seed=seed,
                    target_mode=target_mode,
                    epsilon_split=epsilon_split,
                    l_inf_scope=l_inf_scope,
                )
                grouped[metric].extend(rows)
                meta = rows[0]

        print("\n" + "=" * 112)
        print(
            f"dataset={dataset}  epsilon={fmt(epsilon)}  beta={fmt(beta)}  gamma={fmt(gamma)}  "
            f"n={meta.n}  m={meta.m}  N={meta.total}  targets={meta.targets}"
        )
        print("defense=rrcheck_plus_global vs hybridcheck_plus_global vs ldpguard")
        print(f"l_inf_scope={l_inf_scope}")
        print("=" * 112, flush=True)
        for metric in metrics:
            print_metric_table(metric, grouped[metric])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Graph LDPGuard defense for RVA/RNA/MGA poisoning attacks."
    )
    parser.add_argument("--dataset", choices=["facebook", "lastfm"], default="facebook")
    parser.add_argument("--epsilon", type=float, nargs="+", default=DEFAULT_EPSILONS)
    parser.add_argument("--metric", choices=["degree", "clustering", "both"], default="both")
    parser.add_argument("--attack", choices=["rva", "rna", "mga", "all"], default="all")
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--target-mode", choices=["top-degree", "random"], default="top-degree")
    parser.add_argument("--epsilon-split", type=float, default=0.5)
    parser.add_argument("--linf-scope", choices=["targets", "all-honest"], default="targets")
    return parser.parse_args()


def main():
    args = parse_args()
    metrics = DEFAULT_METRICS if args.metric == "both" else [args.metric]
    attacks = DEFAULT_ATTACKS if args.attack == "all" else [args.attack]
    run_grouped(
        dataset=args.dataset,
        epsilons=args.epsilon,
        metrics=metrics,
        attacks=attacks,
        beta=args.beta,
        gamma=args.gamma,
        seed=args.seed,
        target_mode=args.target_mode,
        epsilon_split=args.epsilon_split,
        l_inf_scope=args.linf_scope,
    )


if __name__ == "__main__":
    main()
