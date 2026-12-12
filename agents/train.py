"""
train.py - end-to-end: fetch data -> split -> train -> evaluate on unseen data
-> compare with buy & hold -> save model + dashboard CSVs.

Examples (run from the repo root):
    python agents/train.py                              # real data from Yahoo (1h bars, last 2 years)
    python agents/train.py --csv-dir data               # re-use downloaded CSVs
    python agents/train.py --seeds 1 --seed 7           # single agent, other seed
    python agents/train.py --synthetic --episodes 60     # offline smoke test, no internet
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from trading_env import (FeatureScaler, ShortTermDynamicTrader, add_indicators,  # noqa: E402
                         align_assets, fetch_intraday, load_csv_dir, split_by_time)
from metrics import summarize, sharpe_of  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Train the DRL trading agent")
    p.add_argument("--tickers", nargs="+", default=["AAPL", "GOOGL", "MSFT", "TSLA", "AMZN"])
    p.add_argument("--interval", default="1h")
    p.add_argument("--period", default="730d", help="Yahoo limits: 5m -> 60d, 1h -> 730d")
    p.add_argument("--episodes", type=int, default=120)
    p.add_argument("--episode-length", type=int, default=700, help="bars per training episode (700 = ~100 trading days of 1h bars)")
    p.add_argument("--window", type=int, default=7, help="bars of history in the state (7 = one day of 1h bars)")
    p.add_argument("--decision-interval", type=int, default=7, help="bars between decisions (7 x 1h = once a day)")
    p.add_argument("--band", type=float, default=0.05, help="skip rebalances smaller than this weight change")
    p.add_argument("--max-alloc", type=float, default=0.2)
    p.add_argument("--fee", type=float, default=0.0005)
    p.add_argument("--slippage", type=float, default=0.0005)
    p.add_argument("--gamma", type=float, default=0.95)
    p.add_argument("--turnover-penalty", type=float, default=0.01,
                   help="extra reward cost per unit of turnover (e.g. 0.002 = 0.2%% of traded value)")
    p.add_argument("--smoothing", type=float, default=0.0,
                   help="0 = jump to target weights; 0.7 = move 30%% of the way each decision")
    p.add_argument("--reward", choices=["absolute", "relative"], default="absolute",
                   help="relative = portfolio return minus equal-weight market return")
    p.add_argument("--weight-decay", type=float, default=0.0, help="AdamW weight decay (regularisation)")
    p.add_argument("--seeds", type=int, default=3, help="train N agents and average their actions")
    p.add_argument("--select-metric", choices=["sharpe", "excess"], default="sharpe",
                   help="validation metric for checkpoint selection")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic", action="store_true", help="use synthetic data (offline test)")
    p.add_argument("--csv-dir", default=None, help="load raw CSVs cached by a previous run")
    p.add_argument("--out-dir", default=ROOT)
    return p.parse_args()


def load_data(args):
    if args.synthetic:
        from synthetic_data import make_synthetic
        raw = make_synthetic(seed=args.seed)
        return align_assets({k: add_indicators(v) for k, v in raw.items()})
    if args.csv_dir:
        return load_csv_dir(args.csv_dir, args.tickers, args.interval)
    return fetch_intraday(args.tickers, interval=args.interval, period=args.period,
                          cache_dir=os.path.join(args.out_dir, "data"))


def make_env(split, scaler, args, train=False):
    return ShortTermDynamicTrader(
        split, scaler,
        window_size=args.window,
        transaction_cost_pct=args.fee,
        slippage_pct=args.slippage,
        max_alloc_per_asset=args.max_alloc,
        rebalance_band=args.band,
        decision_interval=args.decision_interval,
        turnover_penalty=args.turnover_penalty if train else 0.0,
        action_smoothing=args.smoothing,
        reward_mode=args.reward,
        episode_length=args.episode_length if train else None,
        random_start=train,
    )


class Ensemble:
    """Averages the deterministic actions of several independently trained agents."""

    def __init__(self, agents):
        self.agents = agents

    def act(self, state, add_noise=False):
        return np.mean([a.act(state, add_noise=False) for a in self.agents], axis=0).astype(np.float32)

    def run_episode(self, env, add_noise=False):
        s, _ = env.reset()
        infos, done = [], False
        while not done:
            a = self.act(s)
            s, r, term, trunc, info = env.step(a)
            infos.append(dict(info, reward=r, action=a))
            done = term or trunc
        return env.net_worths, infos


def evaluate(agent, env, interval, name):
    curve, infos = agent.run_episode(env, add_noise=False)
    ts = env.timestamps_seen                     # one per bar (curve has 1 + n_bars points)
    agent_stats = summarize(curve, interval, ts, n_trades=infos[-1]["n_trades"],
                            fees=env.total_fees, name=f"DRL agent ({name})")
    bh = env.buy_and_hold_curve()
    bh_stats = summarize(bh, interval, ts, name=f"Buy & hold ({name})")

    # Fair baseline: a passive equal-weight portfolio holding the SAME average
    # fraction in stocks as the agent. Beating buy & hold in a falling market
    # just by holding more cash is not skill; beating this row is.
    invested = float(np.mean([i["weights"].sum() for i in infos]))
    curve = list(curve)
    full = env.n_assets * env.max_alloc_per_asset
    const_action = np.full(env.n_assets, 2 * min(invested / full, 1.0) - 1, dtype=np.float32)
    env.reset()
    done = False
    while not done:
        *_, term, trunc, _ = env.step(const_action)
        done = term or trunc
    passive_stats = summarize(env.net_worths, interval, env.timestamps_seen, n_trades=env.n_trades,
                              fees=env.total_fees, name=f"Passive {invested:.0%} invested ({name})")
    return agent_stats, bh_stats, passive_stats, curve, bh, infos


def main():
    args = parse_args()
    np.random.seed(args.seed)
    from actor_critic_agent import ActorCriticAgent  # import TF only after arg parsing

    print("=" * 70)
    print("Loading data ...")
    data = load_data(args)
    if not data:
        sys.exit("No data. Check your internet connection / tickers, or use --synthetic.")
    n = len(next(iter(data.values())))
    print(f"{len(data)} assets x {n} aligned bars: {list(data)}")

    train_d, val_d, test_d = split_by_time(data)
    for nm, d in (("train", train_d), ("val", val_d), ("test", test_d)):
        idx = next(iter(d.values())).index
        print(f"  {nm:5s}: {len(idx):5d} bars  {idx[0]}  ->  {idx[-1]}")

    scaler = FeatureScaler().fit(train_d)              # fit on TRAIN only
    train_env = make_env(train_d, scaler, args, train=True)
    val_env = make_env(val_d, scaler, args)
    test_env = make_env(test_d, scaler, args)

    steps_per_episode = args.episode_length // args.decision_interval
    model_root = os.path.join(args.out_dir, "models", "latest")
    bh_val = np.asarray(val_env.buy_and_hold_curve())

    def metric(curve):
        if args.select_metric == "excess":     # log return over buy & hold, same period
            return float(np.log(curve[-1] / curve[0]) - np.log(bh_val[-1] / bh_val[0]))
        return sharpe_of(curve, args.interval)

    agents = []
    for k in range(args.seeds):
        seed = args.seed + k
        agent = ActorCriticAgent(train_env, gamma=args.gamma, seed=seed,
                                 weight_decay=args.weight_decay,
                                 warm_up=min(2000, steps_per_episode * 5))
        model_dir = model_root if args.seeds == 1 else os.path.join(model_root, f"seed_{seed}")
        print(f"[agent {k + 1}/{args.seeds}] seed {seed}, state size {agent.state_size}, "
              f"action size {agent.action_size}")
        print("=" * 70)
        net_worths, returns, history = agent.train(
            episodes=args.episodes, val_env=val_env, eval_every=5,
            checkpoint_dir=model_dir, metric_fn=metric)
        agent.save(model_dir)
        agents.append(agent)
    os.makedirs(model_root, exist_ok=True)
    scaler.save(os.path.join(model_root, "scaler.json"))
    with open(os.path.join(model_root, "run_config.json"), "w") as f:
        json.dump(vars(args) | {"assets": list(data)}, f, indent=2, default=str)
    agent = agents[0] if len(agents) == 1 else Ensemble(agents)

    # ---------------- evaluation on data the agent never trained on ----------------
    rows = []
    for nm, env in (("val", val_env), ("test", test_env)):
        a_stats, b_stats, p_stats, curve, bh, infos = evaluate(agent, env, args.interval, nm)
        rows += [a_stats, p_stats, b_stats]
        if nm == "test":
            test_curve, test_bh, test_infos = curve, bh, infos
    summary = pd.DataFrame(rows)

    pd.set_option("display.width", 160)
    print("\n" + "=" * 70)
    print("OUT-OF-SAMPLE RESULTS (deterministic policy, after costs)")
    print("=" * 70)
    print(summary.round(3).to_string(index=False))

    # ---------------- dashboard CSVs ----------------
    out = os.path.join(args.out_dir, "dashboard_data")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(history).to_csv(os.path.join(out, "training_summary.csv"), index=False)
    summary.to_csv(os.path.join(out, "test_summary.csv"), index=False)

    log = []
    for k, info in enumerate(test_infos):
        row = {"timestamp": info["timestamp"], "step": k, "net_worth": info["net_worth"],
               "benchmark_net_worth": test_bh[info["bars_elapsed"]], "cash_balance": info["balance"],
               "reward": info["reward"]}
        for i, a in enumerate(test_env.asset_names):
            row[f"action_{a}"] = float(info["action"][i])
            row[f"weight_{a}"] = float(info["weights"][i])
            row[f"value_{a}"] = info["portfolio_composition"][a]
        log.append(row)
    pd.DataFrame(log).to_csv(os.path.join(out, "trade_log.csv"), index=False)
    print(f"\nSaved model -> {model_dir}")
    print(f"Saved dashboard CSVs -> {out}")


if __name__ == "__main__":
    main()
