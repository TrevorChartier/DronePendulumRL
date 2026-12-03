"""Two-stage CEM hyperparameter tuning for all four dynamics models, followed by 200-case evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict, replace
import hashlib
import io
import json
import subprocess
import time
from pathlib import Path

from planners.CEM.planner import CrossEntropy
from planners.evaluate_point import DURATION, evaluate, from_case, resources, stats
from planners.gaussian_planner import SamplingConfig
from planners.RandomShooting.planner import MODEL_PATHS
from planners.simulation import run_episode

MODELS = ("simple", "advanced", "advanced2", "advanced3")
TUNING_SEEDS = tuple(range(50001, 50013))  # 12 independent starts disjoint from startingConfigs
OUT = Path("planners/runs/cem_four_models")

BASE_R = (0.04, 0.02, 0.02, 0.02)
BASE_T = (0.08, 0.04, 0.04, 0.04)


def stage1_candidates(model):
    """Return 12 model-specific (horizon, cost-profile) CEM candidates."""
    base_cem = dict(samples=64, iterations=3, noise=0.35, elite_fraction=0.15, execution=1,
                    gamma=0.98, r=BASE_R, t=BASE_T)
    if model == "simple":
        horizons = (15, 20, 25, 30)
        profiles = {
            "balanced": dict(q=(8., 8., 0., 2., 2., 4., .2, .2, .1, 6., 4., .08, .04), u=(45., 45., 20.), energy_weight=0.),
            "energy_mid": dict(q=(8., 8., 0., 2., 2., 4., .2, .2, .1, 4., 2., .04, .02), u=(60., 60., 25.), energy_weight=40.),
            "energy_hi": dict(q=(6., 6., 0., 1.5, 1.5, 4., .15, .15, .1, 8., 6., .05, .03), u=(80., 80., 30.), energy_weight=120.),
        }
    elif model == "advanced":
        horizons = (12, 15, 20, 25)
        profiles = {
            "standard": dict(q=(8., 8., 0., 2., 2., 4., .2, .2, .1, 0., 0., 0., 0.), u=(45., 45., 20.)),
            "tight_pos": dict(q=(12., 12., 0., 3., 3., 6., .3, .3, .1, 0., 0., 0., 0.), u=(90., 90., 35.)),
            "stiff_sm": dict(q=(16., 16., 0., 4., 4., 8., .5, .5, .2, 0., 0., 0., 0.), u=(120., 120., 45.),
                             t=(0.15, 0.08, 0.08, 0.08)),
        }
    elif model == "advanced2":
        horizons = (12, 15, 20, 25)
        profiles = {
            "light_pend": dict(q=(10., 10., 0., 2.5, 2.5, 5., .25, .25, .1, 2., 1., .02, .01), u=(75., 75., 30.), energy_weight=0.),
            "mid_pend": dict(q=(8., 8., 0., 2., 2., 4., .2, .2, .1, 6., 4., .08, .04), u=(60., 60., 25.), energy_weight=0.),
            "energy_p": dict(q=(10., 10., 0., 2.5, 2.5, 5., .25, .25, .1, 4., 2., .02, .01), u=(80., 80., 30.), energy_weight=40.),
        }
    elif model == "advanced3":
        horizons = (12, 15, 20, 25)
        profiles = {
            "e_30": dict(q=(10., 10., 0., 2.5, 2.5, 5., .25, .25, .1, 0., 0., 0., 0.), u=(75., 75., 30.), energy_weight=30.),
            "e_100": dict(q=(10., 10., 0., 2.5, 2.5, 5., .25, .25, .1, 0., 0., 0., 0.), u=(75., 75., 30.), energy_weight=100.),
            "e_250": dict(q=(8., 8., 0., 2., 2., 4., .2, .2, .1, 0., 0., 0., 0.), u=(80., 80., 30.), energy_weight=250.),
        }
    else:
        raise ValueError(f"Unknown model: {model}")

    out = {}
    for h in horizons:
        for pname, pdict in profiles.items():
            cfg = SamplingConfig(**{**base_cem, **pdict, "horizon": h})
            out[f"h{h}_{pname}"] = cfg
    return out


def stage2_candidates(base_name, base_cfg):
    """Refine CEM optimizer knobs and cost scaling around a Stage-1 winner."""
    u_hi = tuple(1.5 * x for x in base_cfg.u)
    t_hi = tuple(2.0 * x for x in base_cfg.t)
    return {
        f"{base_name}_s2_more": replace(base_cfg, samples=96, iterations=4, noise=0.35, elite_fraction=0.12),
        f"{base_name}_s2_sharp": replace(base_cfg, samples=96, iterations=4, noise=0.25, elite_fraction=0.10),
        f"{base_name}_s2_wide": replace(base_cfg, samples=96, iterations=4, noise=0.45, elite_fraction=0.12),
        f"{base_name}_s2_u15": replace(base_cfg, samples=96, iterations=4, noise=0.30, elite_fraction=0.12, u=u_hi),
        f"{base_name}_s2_smooth": replace(base_cfg, samples=96, iterations=4, noise=0.30, elite_fraction=0.12,
                                          t=t_hi, gamma=0.99),
    }


def rank_key(metrics):
    return (
        metrics["penalized_mean_s"],
        -metrics["settled"],
        metrics["capped_first_entry_s"],
        metrics["median_closest_ratio"],
    )


def run_job(job):
    model, variant, seed, row, cfg = job
    return evaluate((model, "cem", variant, seed, row), cfg)


def load_cases(commit):
    source = subprocess.check_output(["git", "show", commit + ":starting_configs.csv"], text=True)
    return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(io.StringIO(source))]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--view", choices=MODELS, help="Replay the tuned CEM winner for a model")
    parser.add_argument("--case", type=int, help="Optional startingConfigs config_id to replay")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.view:
        entry = json.loads((args.output / "selection.json").read_text())[args.view]
        cfg = SamplingConfig(**entry["config"])
        sim, predictor = resources(args.view)
        start_options = {}
        seed = args.seed
        if args.case is not None:
            commit = json.loads((args.output / "summary.json").read_text())["commit"]
            row = next(r for r in load_cases(commit) if int(r["config_id"]) == args.case)
            seed = args.case
            start_options = dict(
                reset=lambda sim, rng: from_case(sim, row),
                first_command=[row[k] for k in ("thrust_n", "p_des_rad_s", "q_des_rad_s", "r_des_rad_s")],
            )
        run_episode(sim, seed, predictor, cfg, duration=DURATION, render=True, start_height=None,
                    planner_factory=CrossEntropy, **start_options)
        return

    args.output.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    commit = subprocess.check_output(["git", "rev-parse", "origin/startingConfigs"], text=True).strip()
    cases = load_cases(commit)

    all_stage1 = {m: stage1_candidates(m) for m in MODELS}
    jobs1 = [(m, v, seed, None, cfg)
             for m in MODELS for v, cfg in all_stage1[m].items() for seed in TUNING_SEEDS]
    print(f"Stage 1: {len(jobs1)} tuning episodes ({len(MODELS)} models × 12 configs × {len(TUNING_SEEDS)} seeds)...",
          flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        res1 = list(pool.map(run_job, jobs1))
        print(f"Stage 1 finished in {time.monotonic() - t0:.1f}s", flush=True)

        stage1_winners = {}
        stage1_reports = {}
        for m in MODELS:
            scored = []
            for v, cfg in all_stage1[m].items():
                st = stats([r for r in res1 if r["model"] == m and r["variant"] == v])
                scored.append((v, cfg, st))
            scored.sort(key=lambda x: rank_key(x[2]))
            stage1_winners[m] = scored[0]
            stage1_reports[m] = [{"variant": v, "metrics": st} for v, _, st in scored]
            v, _, st = scored[0]
            print(f"  Stage 1 winner [{m:9s}]: {v:16s} | settled={st['settled']}/{st['cases']} "
                  f"pen={st['penalized_mean_s']:.2f}s entry={st['capped_first_entry_s']:.2f}s "
                  f"close={st['median_closest_ratio']:.3f}", flush=True)

        all_stage2 = {m: stage2_candidates(stage1_winners[m][0], stage1_winners[m][1]) for m in MODELS}
        jobs2 = [(m, v, seed, None, cfg)
                 for m in MODELS for v, cfg in all_stage2[m].items() for seed in TUNING_SEEDS]
        t1 = time.monotonic()
        print(f"Stage 2: {len(jobs2)} refinement episodes...", flush=True)
        res2 = list(pool.map(run_job, jobs2))
        print(f"Stage 2 finished in {time.monotonic() - t1:.1f}s", flush=True)

        selected = {}
        for m in MODELS:
            pool_cands = [(stage1_winners[m][0], stage1_winners[m][1], stage1_winners[m][2])]
            for v, cfg in all_stage2[m].items():
                st = stats([r for r in res2 if r["model"] == m and r["variant"] == v])
                pool_cands.append((v, cfg, st))
            pool_cands.sort(key=lambda x: rank_key(x[2]))
            best_v, best_cfg, best_st = pool_cands[0]
            selected[m] = {
                "variant": best_v,
                "config": asdict(best_cfg),
                "tuning_metrics": best_st,
                "stage1": stage1_reports[m],
                "stage2": [{"variant": v, "metrics": st} for v, _, st in pool_cands],
            }
            print(f"  FINAL tuned [{m:9s}]: {best_v:24s} | settled={best_st['settled']}/{best_st['cases']} "
                  f"pen={best_st['penalized_mean_s']:.2f}s entry={best_st['capped_first_entry_s']:.2f}s "
                  f"close={best_st['median_closest_ratio']:.3f}", flush=True)

        (args.output / "selection.json").write_text(json.dumps(selected, indent=2) + "\n")

        t2 = time.monotonic()
        jobs3 = [(m, selected[m]["variant"], int(row["config_id"]), row, SamplingConfig(**selected[m]["config"]))
                 for row in cases for m in MODELS]
        print(f"Stage 3: evaluating all 4 tuned winners on {len(cases)} startingConfigs cases ({len(jobs3)} episodes)...",
              flush=True)
        held_out = []
        for i, res in enumerate(pool.map(run_job, jobs3), 1):
            held_out.append(res)
            if i % 200 == 0 or i == len(jobs3):
                print(f"  held-out {i}/{len(jobs3)} ({time.monotonic() - t2:.1f}s)", flush=True)

    with (args.output / "cases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=held_out[0])
        writer.writeheader()
        writer.writerows(held_out)

    checkpoints = {
        m: {"path": str(MODEL_PATHS[m]), "sha256": hashlib.sha256(MODEL_PATHS[m].read_bytes()).hexdigest()}
        for m in MODELS
    }
    held_summary = {
        m: {
            "variant": selected[m]["variant"],
            "config": selected[m]["config"],
            "metrics": stats([r for r in held_out if r["model"] == m]),
        }
        for m in MODELS
    }
    report = {
        "commit": commit,
        "duration_s": DURATION,
        "tuning_seeds": list(TUNING_SEEDS),
        "checkpoints": checkpoints,
        "results": held_summary,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")

    print("\n=== HELD-OUT RESULTS (ALL 200 startingConfigs CASES, 8s @ 50 Hz) ===")
    header = f"{'Model':10s} {'Winner':24s} | {'Settled':>7s} {'MeanSet(s)':>10s} {'MedSet(s)':>9s} {'PenMean(s)':>10s} | {'Entered':>7s} {'MeanEnt(s)':>10s} | {'MedClose':>8s} {'Crash':>5s} {'NaN':>4s}"
    print(header)
    print("-" * len(header))
    for m in MODELS:
        st = held_summary[m]["metrics"]
        ms = f"{st['mean_settled_s']:.2f}" if st["mean_settled_s"] is not None else "—"
        mds = f"{st['median_settled_s']:.2f}" if st["median_settled_s"] is not None else "—"
        me = f"{st['mean_first_entry_s']:.2f}" if st["mean_first_entry_s"] is not None else "—"
        print(f"{m:10s} {held_summary[m]['variant']:24s} | {st['settled']:3d}/{st['cases']:3d} {ms:>10s} {mds:>9s} {st['penalized_mean_s']:10.2f} | "
              f"{st['entered']:3d}/{st['cases']:3d} {me:>10s} | {st['median_closest_ratio']:8.3f} {st['contacts']:5d} {st['invalid']:4d}")


if __name__ == "__main__":
    main()
