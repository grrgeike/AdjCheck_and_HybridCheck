import argparse

from check_eval import evaluate_one


DEFAULT_EPSILONS = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
# DEFAULT_EPSILONS = [2.5, 4.5]
DEFAULT_ATTACKS = ["rva", "rna", "mga"]
DEFAULT_METRICS = ["degree", "clustering"]


def fmt(value):
    if isinstance(value, float):
        if value != value:
            return "nan"
        return f"{value:.6g}"
    return str(value)


def print_metric_table(metric, rows):
    print(f"\n------------------------------ {metric} ------------------------------")
    print(
        "attack       defense                   budget      gain        mean_gain   rel_gain    "
        "precision   recall      f1          l_inf_error detected"
    )
    print("-" * 137)
    for row in rows:
        print(
            f"{row.attack:<12} "
            f"{row.defense:<24} "
            f"{row.edge_budget:>8} "
            f"{fmt(row.gain):>10} "
            f"{fmt(row.mean_gain):>10} "
            f"{fmt(row.relative_gain):>10} "
            f"{fmt(row.det_precision):>10} "
            f"{fmt(row.det_recall):>10} "
            f"{fmt(row.det_f1):>10} "
            f"{fmt(row.l_inf_error):>12} "
            f"{row.detected:>8}",
            flush=True,
        )


def run_grouped(dataset, epsilons, metrics, attacks, beta, gamma, seed, target_mode, l_inf_scope):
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
    parser = argparse.ArgumentParser(description="Grouped runner for ICDE2025 Check experiments.")
    parser.add_argument("--dataset", choices=["facebook", "lastfm"], default="facebook")
    parser.add_argument("--epsilon", type=float, nargs="+", default=DEFAULT_EPSILONS)
    parser.add_argument("--metric", choices=["degree", "clustering", "both"], default="both")
    parser.add_argument("--attack", choices=["rva", "rna", "mga", "all"], default="all")
    parser.add_argument("--beta", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--target-mode", choices=["top-degree", "random"], default="top-degree")
    parser.add_argument(
        "--linf-scope",
        choices=["targets", "all-honest"],
        default="targets",
        help="targets is fast; all-honest computes the stricter full honest-user L_inf Error",
    )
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
        l_inf_scope=args.linf_scope,
    )


if __name__ == "__main__":
    main()
