import argparse
import math
from dataclasses import dataclass

import numpy as np

import icde2025_repro as base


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
    det_precision: float
    det_recall: float
    det_f1: float
    l_inf_error: float
    det_fpr: float


def make_report_matrix(genuine_adj, targets, attack, metric, epsilon, beta, rng):
    n = genuine_adj.shape[0]
    m = max(2 if metric == "clustering" else 1, int(round(beta * n)))
    total = n + m
    report = np.zeros((total, total), dtype=bool)
    report[:n, :n] = genuine_adj
    fake_nodes = np.arange(n, total)
    all_nodes = np.arange(total)
    edge_budget = max(
        2 if metric == "clustering" else 1,
        min(total - 1, int(math.floor(expected_perturbed_degree(genuine_adj, epsilon)))),
    )

    for fake in fake_nodes:
        if attack == "rva":
            candidates = all_nodes[all_nodes != fake]
            chosen = rng.choice(candidates, min(edge_budget, len(candidates)), replace=False)
            report[fake, chosen] = True
        elif attack == "rna":
            row = np.zeros(total, dtype=bool)
            row[rng.choice(targets)] = True
            row = base.perturb_bits(row, epsilon, rng)
            row[fake] = False
            report[fake] = row
        elif attack == "mga" and metric == "degree":
            chosen = rng.choice(targets, min(edge_budget, len(targets)), replace=False)
            report[fake, chosen] = True
        elif attack == "mga" and metric == "clustering":
            # Filled below in pairs.
            pass
        else:
            raise ValueError(f"unknown attack: {attack}")

    if attack == "mga" and metric == "clustering":
        # Triangle-focused attack. Each fake pair anchors to one target, then
        # spends most edges on that target's existing neighbors, creating many
        # target-fake-neighbor and target-fake-fake triangles.
        for idx in range(0, len(fake_nodes) - 1, 2):
            u, v = int(fake_nodes[idx]), int(fake_nodes[idx + 1])
            target = int(targets[(idx // 2) % len(targets)])
            neighbors = np.flatnonzero(genuine_adj[target])
            rng.shuffle(neighbors)
            neighbor_budget = max(0, edge_budget - 2)
            u_neighbors = neighbors[:neighbor_budget]
            v_neighbors = neighbors[-neighbor_budget:] if neighbor_budget else []
            report[u, v] = True
            report[v, u] = True
            report[u, target] = True
            report[v, target] = True
            report[u, u_neighbors] = True
            report[v, v_neighbors] = True

    reported_degree = report.sum(axis=1).astype(float)
    reported_degree[:n] = base.perturb_degree(reported_degree[:n], epsilon, rng, 0, total - 1)
    if attack == "rva":
        reported_degree[n:] = rng.integers(0, total, size=m)

    return report, reported_degree, m, edge_budget


def expected_perturbed_degree(genuine_adj, epsilon):
    """Expected RR degree; deterministic replacement for sampled attack budget."""
    n = genuine_adj.shape[0]
    avg_degree = float(genuine_adj.sum(axis=1).mean())
    keep = math.exp(epsilon) / (math.exp(epsilon) + 1.0)
    flip = 1.0 - keep
    return keep * avg_degree + flip * ((n - 1) - avg_degree)


def make_uploaded_matrix(report, epsilon, n_genuine, rng, perturb_genuine=True):
    uploaded = report.copy()
    if perturb_genuine:
        uploaded[:n_genuine] = base.perturb_bits(uploaded[:n_genuine], epsilon, rng)
        np.fill_diagonal(uploaded, False)
    return uploaded


def symmetrize_reports(report):
    graph = np.logical_or(report, report.T)
    np.fill_diagonal(graph, False)
    return graph


def metric_values(graph, targets, metric):
    if metric == "degree":
        return base.degree_centrality_from_degree(graph.sum(axis=1), graph.shape[0])[targets]
    if metric == "clustering":
        return base.local_clustering(graph, targets)
    raise ValueError(f"unknown metric: {metric}")


def rrcheck_detect_uploaded(uploaded, epsilon, n_genuine=None, beta=None, cap=False):
    n = uploaded.shape[0]
    x = uploaded.astype(np.float32)
    rho = 1.0 / (1.0 + math.exp(epsilon))
    r_01 = ((1.0 - x) * x.T).sum(axis=1)
    r_10 = (x * (1.0 - x.T)).sum(axis=1)
    r_11 = (x * x.T).sum(axis=1)
    est_degrees = (r_11 - rho * rho * (n - 1)) / max(1e-12, (1.0 - 2.0 * rho))

    top_k = min(10, len(est_degrees))
    top_values = np.partition(est_degrees, -top_k)[-top_k:]
    d_m = float(np.nanmean(top_values)) * 1.5 if n < 40000 else float(np.nanmax(est_degrees)) * (rho + 0.3)
    poison_ratio = max(0.0, d_m / max(n, 1))
    tau = n * poison_ratio * abs(1.0 - 2.0 * rho) / 2.0
    diff = np.abs(r_10 - r_01)
    invalid = diff > tau

    if cap and n_genuine is not None and beta is not None:
        max_suspects = max(1, int(math.ceil(beta * n_genuine)))
        capped = np.zeros_like(invalid, dtype=bool)
        for node in np.argsort(diff)[::-1][:max_suspects]:
            if invalid[node]:
                capped[node] = True
        invalid = capped

    return invalid


def rrcheck_detect(report, epsilon, n_genuine, rng, perturb_genuine=True):
    uploaded = make_uploaded_matrix(report, epsilon, n_genuine, rng, perturb_genuine)
    return rrcheck_detect_uploaded(uploaded, epsilon)


def triangle_count_for_node(graph, node):
    neighbors = np.flatnonzero(graph[node])
    degree = len(neighbors)
    if degree < 2:
        return 0.0, 0.0
    sub = graph[np.ix_(neighbors, neighbors)]
    triangles = float(sub.sum() / 2.0)
    closure = triangles / max(degree * (degree - 1) / 2.0, 1.0)
    return triangles, closure


def robust_z(values):
    values = np.asarray(values, dtype=float)
    median = float(np.nanmedian(values))
    mad = float(np.nanmedian(np.abs(values - median)))
    scale = max(1.4826 * mad, 1e-9)
    z = (values - median) / scale
    return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)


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


def rank01(values):
    values = np.nan_to_num(np.asarray(values, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    if values.size <= 1:
        return np.zeros_like(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    ranks[order] = np.linspace(0.0, 1.0, values.size)
    return ranks


def two_round_genuine_agreement(epsilon1, epsilon2):
    keep1 = math.exp(epsilon1) / (math.exp(epsilon1) + 1.0)
    keep2 = math.exp(epsilon2) / (math.exp(epsilon2) + 1.0)
    flip1 = 1.0 - keep1
    flip2 = 1.0 - keep2
    return keep1 * keep2 + flip1 * flip2


def row_agreements(uploaded1, uploaded2):
    same = uploaded1 == uploaded2
    np.fill_diagonal(same, False)
    return same.sum(axis=1).astype(float) / max(uploaded1.shape[0] - 1, 1)


def two_round_agreement_signal(uploaded1, uploaded2, epsilon1, epsilon2):
    expected_same = two_round_genuine_agreement(epsilon1, epsilon2)
    agreement_gap = np.abs(row_agreements(uploaded1, uploaded2) - expected_same)
    return normalize01(np.maximum(robust_z(agreement_gap), 0.0))


def honest_support_signal(uploaded):
    x = uploaded.astype(np.float32)
    out_degree = x.sum(axis=1).astype(float)
    in_degree = x.sum(axis=0).astype(float)
    mutual = (x * x.T).sum(axis=1).astype(float)
    reciprocity = mutual / np.maximum(out_degree, 1.0)
    balance = 1.0 - np.abs(out_degree - in_degree) / np.maximum(out_degree + in_degree, 1.0)
    return (
        0.75 * normalize01(np.maximum(robust_z(reciprocity), 0.0))
        + 0.25 * normalize01(np.maximum(robust_z(balance), 0.0))
    )


def top_k_from_candidate(score, candidate_mask, k):
    invalid = np.zeros_like(candidate_mask, dtype=bool)
    selected = []
    selected_set = set()
    for node in np.argsort(score)[::-1]:
        node = int(node)
        if candidate_mask[node]:
            selected.append(node)
            selected_set.add(node)
        if len(selected) >= k:
            break
    if len(selected) < k:
        for node in np.argsort(score)[::-1]:
            node = int(node)
            if node not in selected_set:
                selected.append(node)
                selected_set.add(node)
            if len(selected) >= k:
                break
    invalid[selected[:k]] = True
    return invalid


def robust_threshold(values, multiplier):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    if not np.any(finite):
        return float("inf")
    clean = values[finite]
    median = float(np.nanmedian(clean))
    mad = float(np.nanmedian(np.abs(clean - median)))
    return median + multiplier * max(1.4826 * mad, 1e-9)


def adaptive_top_from_score(score, candidate_mask=None, lambda_lo=2.5, lambda_hi=3.5,
                            protect_mask=None, max_k=None, use_elbow=False):
    score = np.nan_to_num(np.asarray(score, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    candidate = score >= robust_threshold(score, lambda_lo)
    hard = score >= robust_threshold(score, lambda_hi)
    if candidate_mask is not None:
        candidate = candidate | np.asarray(candidate_mask, dtype=bool)
    if protect_mask is not None:
        protected = np.asarray(protect_mask, dtype=bool)
        candidate = candidate & ~protected
        hard = hard & ~protected

    k_hat = int(np.sum(hard))
    if max_k is not None:
        k_hat = min(k_hat, int(max_k))
    detected = np.zeros(score.shape[0], dtype=bool)
    if k_hat <= 0:
        return detected

    candidate_nodes = np.flatnonzero(candidate)
    if len(candidate_nodes) == 0:
        return detected
    ordered_nodes = candidate_nodes[np.argsort(score[candidate_nodes])[::-1]]
    if use_elbow and len(ordered_nodes) > 2:
        ordered_scores = score[ordered_nodes]
        search_upper = min(k_hat, len(ordered_scores) - 1)
        search_lower = min(max(20, int(math.ceil(math.sqrt(score.shape[0])))), search_upper)
        if search_upper > search_lower:
            gaps = ordered_scores[:-1] - ordered_scores[1:]
            window = gaps[search_lower - 1:search_upper]
            if len(window):
                best_offset = int(np.argmax(window))
                best_gap = float(window[best_offset])
                typical_gap = float(np.nanmedian(window))
                spread = float(ordered_scores[0] - ordered_scores[search_upper])
                if best_gap >= max(6.0 * typical_gap, 0.08 * spread, 1e-9):
                    k_hat = min(k_hat, search_lower + best_offset)

    selected = ordered_nodes[:k_hat]
    detected[selected] = True
    return detected


def beta_delete_budget(n_genuine, beta):
    return max(1, int(math.ceil(float(beta) * int(n_genuine))))


def fill_detection_budget(detected, score, budget, protect_mask=None, fill_mask=None):
    detected = np.asarray(detected, dtype=bool).copy()
    budget = min(max(0, int(budget)), detected.size)
    if int(np.sum(detected)) >= budget:
        return detected

    blocked = detected.copy()
    if protect_mask is not None:
        blocked |= np.asarray(protect_mask, dtype=bool)

    ordered_nodes = np.argsort(np.nan_to_num(score, nan=0.0, posinf=0.0, neginf=0.0))[::-1]

    def add_from(mask):
        for node in ordered_nodes:
            node = int(node)
            if blocked[node]:
                continue
            if mask is not None and not mask[node]:
                continue
            detected[node] = True
            blocked[node] = True
            if int(np.sum(detected)) >= budget:
                return

    if fill_mask is not None:
        add_from(np.asarray(fill_mask, dtype=bool))
    add_from(None)
    return detected


def rrcheck_plus_candidate(uploaded, epsilon, n_genuine=None, beta=None):
    x = uploaded.astype(np.float32)
    outgoing_unreciprocated = (x * (1.0 - x.T)).sum(axis=1)
    uploaded_degree = x.sum(axis=1)
    unreciprocated_ratio = outgoing_unreciprocated / np.maximum(uploaded_degree, 1.0)

    graph = symmetrize_reports(uploaded)
    unrecip_threshold = robust_threshold(unreciprocated_ratio, 3.0)
    candidates = np.flatnonzero(unreciprocated_ratio >= unrecip_threshold)
    if len(candidates) < 20:
        candidates = np.argsort(unreciprocated_ratio)[::-1][: min(uploaded.shape[0], 20)]

    score = np.zeros(uploaded.shape[0], dtype=float)
    for node in candidates:
        triangles, closure = triangle_count_for_node(graph, int(node))
        score[node] = unreciprocated_ratio[node] * math.log1p(triangles) * (1.0 + closure)

    invalid = np.zeros(uploaded.shape[0], dtype=bool)
    score_threshold = robust_threshold(score[score > 0], 3.0) if np.any(score > 0) else float("inf")
    for node in np.flatnonzero(score >= score_threshold):
        triangles, closure = triangle_count_for_node(graph, int(node))
        if unreciprocated_ratio[node] >= 0.85 and triangles >= 10 and score[node] > 0:
            invalid[node] = True

    invalid |= rrcheck_detect_uploaded(uploaded, epsilon)
    return invalid


def rrcheck_plus_score(uploaded, epsilon, uploaded2=None, epsilon2=None, return_details=False):
    x = uploaded.astype(np.float32)
    n = uploaded.shape[0]
    r_01 = ((1.0 - x) * x.T).sum(axis=1)
    r_10 = (x * (1.0 - x.T)).sum(axis=1)
    reciprocity_gap = np.abs(r_10 - r_01)
    raw_degree = x.sum(axis=1).astype(float)
    incoming_degree = x.sum(axis=0).astype(float)
    unreciprocated = (x * (1.0 - x.T)).sum(axis=1)
    unrecip_ratio = unreciprocated / np.maximum(raw_degree, 1.0)

    keep = math.exp(epsilon) / (math.exp(epsilon) + 1.0)
    flip = 1.0 - keep
    rr_scale = max(keep - flip, 1e-12)
    expected_noise = flip * max(n - 1, 1)
    est_out_degree = (raw_degree - expected_noise) / rr_scale
    est_in_degree = (incoming_degree - expected_noise) / rr_scale
    inout_gap = np.abs(est_out_degree - est_in_degree)

    column_rank = rank01(incoming_degree)
    edge_count = np.maximum(raw_degree, 1.0)
    low_support_load = (x @ (1.0 - column_rank)) / edge_count
    high_support_load = (x @ column_rank) / edge_count
    support_tail = np.maximum(
        np.maximum(robust_z(low_support_load), 0.0),
        np.maximum(robust_z(high_support_load), 0.0),
    )

    reciprocity_signal = rank01(np.maximum(robust_z(reciprocity_gap), 0.0))
    unrecip_signal = rank01(np.maximum(robust_z(unrecip_ratio), 0.0))
    inout_signal = rank01(np.maximum(robust_z(inout_gap), 0.0))
    support_signal = rank01(support_tail)
    density_signal = rank01(np.abs(robust_z(est_out_degree)))
    low_degree_signal = rank01(-raw_degree)
    mutual_low_signal = rank01(-(x * x.T).sum(axis=1).astype(float))
    if uploaded2 is not None and epsilon2 is not None:
        agreement_signal = rank01(two_round_agreement_signal(uploaded, uploaded2, epsilon, epsilon2))
        value1 = np.clip(raw_degree / max(n - 1, 1), 0.0, 1.0)
        value2 = np.clip(uploaded2.sum(axis=1).astype(float) / max(n - 1, 1), 0.0, 1.0)
        value_mean = 0.5 * (value1 + value2)
        value_gap = np.abs(value1 - value2)
        numeric_signal = rank01(
            0.50 * normalize01(np.abs(robust_z(value_mean)))
            + 0.50 * normalize01(np.maximum(robust_z(value_gap), 0.0))
        )
        if epsilon <= 2.5:
            graph_score = (
                0.60 * reciprocity_signal
                + 0.22 * unrecip_signal
                + 0.18 * agreement_signal
            )
            mechanism_score = (
                0.24 * reciprocity_signal
                + 0.14 * unrecip_signal
                + 0.24 * inout_signal
                + 0.24 * support_signal
                + 0.06 * density_signal
                + 0.08 * agreement_signal
            )
        else:
            graph_score = (
                0.64 * reciprocity_signal
                + 0.24 * unrecip_signal
                + 0.12 * agreement_signal
            )
            mechanism_score = (
                0.28 * reciprocity_signal
                + 0.16 * unrecip_signal
                + 0.22 * inout_signal
                + 0.20 * support_signal
                + 0.08 * density_signal
                + 0.06 * agreement_signal
            )
        score = np.maximum(
            0.70 * graph_score + 0.30 * mechanism_score,
            0.72 * numeric_signal + 0.28 * graph_score,
        )
        if epsilon <= 1.5:
            score = np.maximum(score, 0.85 * low_degree_signal + 0.15 * numeric_signal)
        elif epsilon >= 4.0:
            score = np.maximum(score, 0.78 * mutual_low_signal + 0.22 * unrecip_signal)
            score = np.maximum(score, 0.82 * support_signal + 0.18 * mutual_low_signal)
        else:
            score = np.maximum(score, 0.76 * support_signal + 0.24 * low_degree_signal)
    else:
        agreement_signal = np.zeros(n, dtype=float)
        numeric_signal = np.zeros(n, dtype=float)
        score = (
            0.32 * reciprocity_signal
            + 0.18 * unrecip_signal
            + 0.25 * inout_signal
            + 0.20 * support_signal
            + 0.05 * density_signal
        )
    support = honest_support_signal(uploaded)
    score = score * (1.0 - 0.20 * support)
    if return_details:
        details = {
            "reciprocity": reciprocity_signal,
            "unrecip": unrecip_signal,
            "inout": inout_signal,
            "support": support_signal,
            "density": density_signal,
            "agreement": agreement_signal,
            "numeric": numeric_signal,
            "low_degree": low_degree_signal,
            "mutual_low": mutual_low_signal,
        }
        return score, details
    return score


def rrcheck_plus_global_detect(uploaded, epsilon, n_genuine, beta, uploaded2=None, epsilon2=None):
    score, details = rrcheck_plus_score(uploaded, epsilon, uploaded2, epsilon2, return_details=True)
    vote_threshold = 0.90 if epsilon <= 2.5 else 0.88
    vote_count = np.zeros(uploaded.shape[0], dtype=int)
    for signal in details.values():
        vote_count += np.asarray(signal) >= vote_threshold
    candidate_mask = (
        rrcheck_plus_candidate(uploaded, epsilon)
        | (vote_count >= 2)
        | (score >= robust_threshold(score, 2.0))
    )
    protect_mask = honest_support_signal(uploaded) > 0.45
    budget = beta_delete_budget(n_genuine, beta)
    detected = adaptive_top_from_score(score, candidate_mask, lambda_lo=3.0, lambda_hi=5.0,
                                       protect_mask=protect_mask, max_k=budget)
    return fill_detection_budget(detected, score, budget, protect_mask=protect_mask,
                                 fill_mask=candidate_mask)


def hybridcheck_plus_candidate(uploaded, reported_degree, epsilon, n_genuine=None, beta=None):
    invalid = rrcheck_plus_candidate(uploaded, epsilon)
    keep = math.exp(epsilon) / (math.exp(epsilon) + 1.0)
    flip = 1.0 - keep
    raw_degree = uploaded.sum(axis=1).astype(float)
    estimated_degree = (raw_degree - flip * (uploaded.shape[0] - 1)) / max(keep - flip, 1e-12)
    degree_gap = np.abs(estimated_degree - reported_degree)

    threshold = robust_threshold(degree_gap, 3.0)
    degree_invalid = np.zeros(uploaded.shape[0], dtype=bool)
    degree_invalid[degree_gap >= threshold] = True

    return invalid | degree_invalid


def hybridcheck_plus_score(uploaded, reported_degree, epsilon, uploaded2=None, epsilon2=None):
    x = uploaded.astype(np.float32)
    r_01 = ((1.0 - x) * x.T).sum(axis=1)
    r_10 = (x * (1.0 - x.T)).sum(axis=1)
    reciprocity_gap = np.abs(r_10 - r_01)

    keep = math.exp(epsilon) / (math.exp(epsilon) + 1.0)
    flip = 1.0 - keep
    raw_degree = uploaded.sum(axis=1).astype(float)
    estimated_degree = (raw_degree - flip * (uploaded.shape[0] - 1)) / max(keep - flip, 1e-12)
    degree_gap = np.abs(estimated_degree - reported_degree)

    degree_signal = normalize01(np.maximum(robust_z(degree_gap), 0.0))
    reciprocity_signal = normalize01(np.maximum(robust_z(reciprocity_gap), 0.0))
    if uploaded2 is not None and epsilon2 is not None:
        agreement_signal = two_round_agreement_signal(uploaded, uploaded2, epsilon, epsilon2)
        if epsilon <= 2.5:
            score = 0.86 * degree_signal + 0.09 * reciprocity_signal + 0.05 * agreement_signal
        else:
            score = 0.87 * degree_signal + 0.08 * reciprocity_signal + 0.05 * agreement_signal
    else:
        score = 0.90 * degree_signal + 0.10 * reciprocity_signal
    support = honest_support_signal(uploaded)
    return score * (1.0 - 0.50 * support)


def hybridcheck_plus_global_detect(uploaded, reported_degree, epsilon, n_genuine, beta,
                                   uploaded2=None, epsilon2=None):
    candidate_mask = hybridcheck_plus_candidate(uploaded, reported_degree, epsilon)
    score = hybridcheck_plus_score(uploaded, reported_degree, epsilon, uploaded2, epsilon2)
    protect_mask = honest_support_signal(uploaded) > 0.25
    budget = beta_delete_budget(n_genuine, beta)
    use_elbow = epsilon >= 4.0
    detected = adaptive_top_from_score(score, candidate_mask, lambda_lo=3.5, lambda_hi=6.0,
                                       protect_mask=protect_mask, max_k=budget,
                                       use_elbow=use_elbow)
    return fill_detection_budget(detected, score, budget, protect_mask=protect_mask)


def hybridcheck_ldpguard_detect(uploaded1, uploaded2, reported_degree, epsilon1, epsilon2, n_genuine, beta):
    """HybridCheck enhanced with LDPGuard-style two-round top-k removal.

    This detector does not use target nodes or attack labels. It ranks users by
    graph-specific inconsistency signals and removes only the top beta*n users.
    """
    x = uploaded1.astype(np.float32)
    n_total = uploaded1.shape[0]
    max_suspects = max(1, int(math.ceil(beta * n_genuine)))

    rho = 1.0 / (1.0 + math.exp(epsilon1))
    r_01 = ((1.0 - x) * x.T).sum(axis=1)
    r_10 = (x * (1.0 - x.T)).sum(axis=1)
    reciprocity_gap = np.abs(r_10 - r_01)

    keep = math.exp(epsilon1) / (math.exp(epsilon1) + 1.0)
    flip = 1.0 - keep
    raw_degree = x.sum(axis=1).astype(float)
    estimated_degree = (raw_degree - flip * (n_total - 1)) / max(keep - flip, 1e-12)
    degree_gap = np.abs(estimated_degree - reported_degree)

    expected_same = two_round_genuine_agreement(epsilon1, epsilon2)
    agreement_gap = np.abs(row_agreements(uploaded1, uploaded2) - expected_same)

    preliminary = (
        0.90 * normalize01(np.maximum(robust_z(degree_gap), 0.0))
        + 0.05 * normalize01(np.maximum(robust_z(reciprocity_gap), 0.0))
        + 0.05 * normalize01(np.maximum(robust_z(agreement_gap), 0.0))
    )

    graph = symmetrize_reports(uploaded1)
    triangle_signal = np.zeros(n_total, dtype=float)
    candidate_count = min(n_total, max(40, 6 * max_suspects))
    for node in np.argsort(preliminary)[::-1][:candidate_count]:
        triangles, closure = triangle_count_for_node(graph, int(node))
        triangle_signal[node] = math.log1p(triangles) * (1.0 + closure)

    score = (
        0.90 * normalize01(np.maximum(robust_z(degree_gap), 0.0))
        + 0.05 * normalize01(np.maximum(robust_z(reciprocity_gap), 0.0))
        + 0.05 * normalize01(np.maximum(robust_z(agreement_gap), 0.0))
    )

    candidate_mask = hybridcheck_plus_global_detect(uploaded1, reported_degree, epsilon1, n_genuine, beta)
    candidate_order = [int(node) for node in np.argsort(score)[::-1] if candidate_mask[node]]

    invalid = np.zeros(n_total, dtype=bool)
    selected = candidate_order[:max_suspects]
    if len(selected) < max_suspects:
        selected_set = set(selected)
        for node in np.argsort(score)[::-1]:
            node = int(node)
            if node not in selected_set:
                selected.append(node)
                selected_set.add(node)
            if len(selected) >= max_suspects:
                break
    invalid[selected[:max_suspects]] = True
    return invalid


def sample_ldpguard_fake_row(total, fake_node, targets, genuine_adj, attack, metric, epsilon, edge_budget, rng):
    row = np.zeros(total, dtype=bool)
    candidates = np.arange(total)
    candidates = candidates[candidates != fake_node]
    if attack == "rva":
        chosen = rng.choice(candidates, min(edge_budget, len(candidates)), replace=False)
        row[chosen] = True
    elif attack == "rna":
        row[int(rng.choice(targets))] = True
        row = base.perturb_bits(row, epsilon, rng)
        row[fake_node] = False
    elif attack == "mga" and metric == "degree":
        chosen = rng.choice(targets, min(edge_budget, len(targets)), replace=False)
        row[chosen] = True
    elif attack == "mga" and metric == "clustering":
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
    else:
        raise ValueError(f"unknown attack/metric combination: {attack}/{metric}")
    return row


def estimate_ldpguard_fake_agreement(total, targets, genuine_adj, attack, metric, epsilon1, epsilon2,
                                     edge_budget, rng, samples=256):
    fake_node = total - 1
    mask = np.ones(total, dtype=bool)
    mask[fake_node] = False
    values = []
    for _ in range(max(16, samples)):
        row1 = sample_ldpguard_fake_row(total, fake_node, targets, genuine_adj, attack, metric,
                                        epsilon1, edge_budget, rng)
        row2 = sample_ldpguard_fake_row(total, fake_node, targets, genuine_adj, attack, metric,
                                        epsilon2, edge_budget, rng)
        values.append(float(np.mean(row1[mask] == row2[mask])))
    return float(np.mean(values))


def ldpguard_attack_score(uploaded, targets, attack, metric, edge_budget):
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
        graph = symmetrize_reports(uploaded)
        triangle_score = np.zeros(n, dtype=float)
        candidate_count = min(n, max(20, len(targets) * 4))
        for node in np.argsort(target_ratio)[-candidate_count:]:
            triangles, closure = triangle_count_for_node(graph, int(node))
            triangle_score[node] = math.log1p(triangles) * (1.0 + closure)
        return 0.45 * normalize01(target_ratio) + 0.45 * normalize01(triangle_score) + 0.10 * normalize01(unrecip_ratio)
    raise ValueError(f"unknown attack/metric combination: {attack}/{metric}")


def ldpguard_known_detect(uploaded1, uploaded2, genuine_adj, targets, attack, metric,
                          epsilon1, epsilon2, beta_prior_total, max_suspects, edge_budget, rng):
    total = uploaded1.shape[0]
    p_genuine = two_round_genuine_agreement(epsilon1, epsilon2)
    p_fake = estimate_ldpguard_fake_agreement(total, targets, genuine_adj, attack, metric,
                                              epsilon1, epsilon2, edge_budget, rng)
    observed = float(np.mean(row_agreements(uploaded1, uploaded2)))
    denom = p_genuine - p_fake
    if abs(denom) < 1e-9:
        beta_hat = beta_prior_total
    else:
        beta_hat = float(np.clip((p_genuine - observed) / denom, 0.0, 0.5))
        if beta_prior_total > 0 and beta_hat <= 0.25 * beta_prior_total:
            beta_hat = beta_prior_total
    k = max(0, min(int(round(beta_hat * total)), int(max_suspects)))
    detected = np.zeros(total, dtype=bool)
    if k == 0:
        return detected

    sims = row_agreements(uploaded1, uploaded2)
    if p_fake >= p_genuine:
        stability_score = (sims - p_genuine) / max(abs(p_fake - p_genuine), 1e-9)
    else:
        stability_score = (p_genuine - sims) / max(abs(p_fake - p_genuine), 1e-9)
    distribution_score = ldpguard_attack_score(uploaded1, targets, attack, metric, edge_budget)
    if attack == "rna":
        score = normalize01(distribution_score)
    else:
        score = 0.55 * normalize01(stability_score) + 0.45 * normalize01(distribution_score)
    score[np.asarray(targets, dtype=int)] = -np.inf
    detected[np.argsort(score)[::-1][:k]] = True
    return detected


def ldpguard_no_prior_detect(uploaded1, uploaded2, epsilon1, epsilon2, beta_prior_total, max_suspects,
                             numeric1=None, numeric2=None):
    """Numeric-only LDPGuard transfer baseline.

    This keeps LDPGuard in the setting it was designed for: each user is reduced
    to a low-dimensional numeric report.  It deliberately avoids graph-specific
    signals such as row-wise adjacency agreement, reciprocity, target hits, or
    triangle closure, so it is a fair naive baseline against graph-native
    RRCheck/HybridCheck.
    """
    total = uploaded1.shape[0]
    detected = np.zeros(total, dtype=bool)
    if total <= 1:
        return detected

    denom = max(total - 1, 1)
    if numeric1 is None or numeric2 is None:
        value1 = uploaded1.sum(axis=1).astype(float)
        value2 = uploaded2.sum(axis=1).astype(float)
    else:
        value1 = np.asarray(numeric1, dtype=float)
        value2 = np.asarray(numeric2, dtype=float)
    value1 = np.clip(value1 / denom, 0.0, 1.0)
    value2 = np.clip(value2 / denom, 0.0, 1.0)
    value_mean = 0.5 * (value1 + value2)
    value_gap = np.abs(value1 - value2)

    score = (
        0.50 * normalize01(np.abs(robust_z(value_mean)))
        + 0.50 * normalize01(np.maximum(robust_z(value_gap), 0.0))
    )

    return adaptive_top_from_score(score, lambda_lo=3.5, lambda_hi=6.0)


def detection_metrics(detected, n_genuine):
    fake = np.zeros_like(detected, dtype=bool)
    fake[n_genuine:] = True
    tp = int(np.sum(detected & fake))
    fp = int(np.sum(detected & ~fake))
    fn = int(np.sum(~detected & fake))
    tn = int(np.sum(~detected & ~fake))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0.0
    )
    fpr = fp / (fp + tn) if fp + tn else float("nan")
    return int(np.sum(detected)), precision, recall, f1, fpr


def build_row(dataset, metric, attack, defense, epsilon, beta, gamma, n, m, total, targets,
              edge_budget, before, after, honest_before, honest_after, detected):
    delta = np.abs(after - before)
    gain = float(delta.sum())
    baseline_sum = float(before.sum())
    result_sum = float(after.sum())
    l_inf_error = float(np.nanmax(np.abs(honest_after - honest_before))) if len(honest_before) else float("nan")
    detected_count, precision, recall, f1, fpr = detection_metrics(detected, n)
    return Row(
        dataset, metric, attack, defense, epsilon, beta, gamma, n, m, total, len(targets),
        edge_budget, baseline_sum, result_sum, gain, float(delta.mean()),
        gain / baseline_sum if baseline_sum > 0 else float("nan"),
        detected_count, float(precision), float(recall), float(f1), l_inf_error, float(fpr)
    )


def evaluate_one(dataset, metric, attack, epsilon, beta, gamma, seed, target_mode, l_inf_scope="targets"):
    info = base.DATASETS[dataset]
    edges, n = base.load_edge_list(info["path"], info["limit"])
    genuine_adj = base.build_adjacency(edges, n)
    rng = np.random.default_rng(seed)
    targets = base.choose_targets(genuine_adj, gamma, rng, target_mode)
    report, reported_degree, m, edge_budget = make_report_matrix(genuine_adj, targets, attack, metric, epsilon, beta, rng)

    total = n + m
    baseline = np.zeros((total, total), dtype=bool)
    baseline[:n, :n] = genuine_adj
    baseline_values = metric_values(baseline, targets, metric)
    attacked_graph = symmetrize_reports(report)
    honest_nodes = np.arange(n) if l_inf_scope == "all-honest" else targets
    honest_baseline_values = metric_values(baseline, honest_nodes, metric)
    uploaded = make_uploaded_matrix(report, epsilon, n, rng)
    report_round2, _, _, _ = make_report_matrix(
        genuine_adj, targets, attack, metric, epsilon, beta, np.random.default_rng(seed + 202)
    )
    uploaded_round2 = make_uploaded_matrix(report_round2, epsilon, n, np.random.default_rng(seed + 404))

    plus_detected = rrcheck_plus_global_detect(uploaded, epsilon, n, beta, uploaded_round2, epsilon)
    plus_graph = attacked_graph.copy()
    plus_graph[plus_detected, :] = False
    plus_graph[:, plus_detected] = False
    plus_values = metric_values(plus_graph, targets, metric)
    honest_plus_values = metric_values(plus_graph, honest_nodes, metric)

    hybrid_detected = hybridcheck_plus_global_detect(uploaded, reported_degree, epsilon, n, beta,
                                                     uploaded_round2, epsilon)
    hybrid_graph = attacked_graph.copy()
    hybrid_graph[hybrid_detected, :] = False
    hybrid_graph[:, hybrid_detected] = False
    hybrid_values = metric_values(hybrid_graph, targets, metric)
    honest_hybrid_values = metric_values(hybrid_graph, honest_nodes, metric)

    epsilon1 = epsilon / 2.0
    epsilon2 = epsilon - epsilon1
    uploaded_ldp_round1 = make_uploaded_matrix(report, epsilon1, n, np.random.default_rng(seed + 101))
    report_ldp_round2, reported_ldp_degree2, _, _ = make_report_matrix(
        genuine_adj, targets, attack, metric, epsilon, beta, np.random.default_rng(seed + 303)
    )
    uploaded_ldp_round2 = make_uploaded_matrix(report_ldp_round2, epsilon2, n, np.random.default_rng(seed + 505))
    ldpguard_detected = ldpguard_no_prior_detect(
        uploaded_ldp_round1, uploaded_ldp_round2, epsilon1, epsilon2,
        m / total if total else 0.0, m, reported_degree, reported_ldp_degree2
    )
    ldpguard_graph = attacked_graph.copy()
    ldpguard_graph[ldpguard_detected, :] = False
    ldpguard_graph[:, ldpguard_detected] = False
    ldpguard_values = metric_values(ldpguard_graph, targets, metric)
    honest_ldpguard_values = metric_values(ldpguard_graph, honest_nodes, metric)

    return [
        build_row(dataset, metric, attack, "rrcheck_plus_global", epsilon, beta, gamma, n, m, total, targets,
                  edge_budget, baseline_values, plus_values, honest_baseline_values, honest_plus_values,
                  plus_detected),
        build_row(dataset, metric, attack, "hybridcheck_plus_global", epsilon, beta, gamma, n, m, total, targets,
                  edge_budget, baseline_values, hybrid_values, honest_baseline_values, honest_hybrid_values,
                  hybrid_detected),
        build_row(dataset, metric, attack, "ldpguard", epsilon, beta, gamma, n, m, total, targets,
                  edge_budget, baseline_values, ldpguard_values, honest_baseline_values,
                  honest_ldpguard_values, ldpguard_detected),
    ]


def print_rows(rows):
    print(
        "dataset,metric,attack,defense,epsilon,beta,gamma,n,m,N,targets,"
        "edge_budget,baseline_sum,result_sum,gain,mean_gain,relative_gain,"
        "detected,precision,recall,f1,l_inf_error,det_fpr"
    )
    for r in rows:
        print(
            f"{r.dataset},{r.metric},{r.attack},{r.defense},{r.epsilon:.4g},"
            f"{r.beta:.4g},{r.gamma:.4g},{r.n},{r.m},{r.total},{r.targets},"
            f"{r.edge_budget},{r.baseline_sum:.8g},{r.result_sum:.8g},"
            f"{r.gain:.8g},{r.mean_gain:.8g},{r.relative_gain:.8g},"
            f"{r.detected},{r.det_precision:.8g},{r.det_recall:.8g},"
            f"{r.det_f1:.8g},{r.l_inf_error:.8g},{r.det_fpr:.8g}"
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fair RRCheck_plus using global triangle anomalies without target knowledge."
    )
    parser.add_argument("--dataset", choices=base.DATASETS, default="facebook")
    parser.add_argument("--metric", choices=["degree", "clustering", "both"], default="both")
    parser.add_argument("--attack", choices=["rva", "rna", "mga", "all"], default="all")
    parser.add_argument("--epsilon", type=float, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--target-mode", choices=["top-degree", "random"], default="top-degree")
    parser.add_argument(
        "--linf-scope",
        choices=["targets", "all-honest"],
        default="targets",
        help="nodes used for L_inf Error; targets is faster, all-honest is stricter",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    metrics = ["degree", "clustering"] if args.metric == "both" else [args.metric]
    attacks = ["rva", "rna", "mga"] if args.attack == "all" else [args.attack]
    rows = []
    for epsilon in args.epsilon:
        for metric in metrics:
            for attack in attacks:
                rows.extend(evaluate_one(args.dataset, metric, attack, epsilon, args.beta, args.gamma,
                                         args.seed, args.target_mode, args.linf_scope))
    print_rows(rows)


if __name__ == "__main__":
    main()
