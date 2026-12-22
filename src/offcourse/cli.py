"""Command-line interface for offcourse."""

from __future__ import annotations

import argparse
import json
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import __version__
from .config import (
    ANOMALY_KINDS,
    DEFAULT_ANOMALY_PER_CLASS,
    DEFAULT_NORMAL_PER_KIND,
    DEFAULT_SEED,
    MISSION_KINDS,
    NORMAL,
)
from .dataset import Dataset, generate_dataset, generate_in_memory, load_dataset
from .features import FEATURE_NAMES
from .federated import format_federated_summary, run_federated_experiment
from .live import run_live
from .models import (
    ModelBundle,
    load_bundle,
    save_bundle,
    score_recording,
    train_and_evaluate,
)
from .report import build_plots, render_report, save_png, write_report
from .telemetry import read_telemetry_csv
from .validation import (
    DEFAULT_VALIDATION_SEEDS,
    format_validation_summary,
    run_validation,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="offcourse",
        description="Simulate UAV missions, inject trajectory anomalies, and benchmark ML detectors.",
    )
    parser.add_argument("--version", action="version", version=f"offcourse {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser(
        "demo",
        help="generate a dataset, train the detectors, evaluate them and write the HTML report",
    )
    demo.add_argument("--out", default="offcourse-demo", help="output directory (default: ./offcourse-demo)")
    demo.add_argument("--seed", type=int, default=DEFAULT_SEED)
    demo.add_argument("--normal-per-kind", type=int, default=DEFAULT_NORMAL_PER_KIND)
    demo.add_argument("--anomaly-per-class", type=int, default=DEFAULT_ANOMALY_PER_CLASS)
    demo.add_argument("--no-autoencoder", action="store_true", help="skip the MLP autoencoder baseline")
    demo.add_argument("--no-temporal", action="store_true", help="skip the LSTM autoencoder baseline")
    demo.add_argument("--open", action="store_true", help="open the report in the default browser")

    simulate = sub.add_parser("simulate", help="generate a labelled synthetic telemetry dataset")
    simulate.add_argument("--out", default="offcourse-dataset", help="dataset directory")
    simulate.add_argument("--seed", type=int, default=DEFAULT_SEED)
    simulate.add_argument("--normal-per-kind", type=int, default=DEFAULT_NORMAL_PER_KIND)
    simulate.add_argument("--anomaly-per-class", type=int, default=DEFAULT_ANOMALY_PER_CLASS)

    train = sub.add_parser("train", help="train and evaluate models on an existing dataset")
    train.add_argument("--data", required=True, help="dataset directory written by `offcourse simulate`")
    train.add_argument("--model", default="model.joblib", help="where to save the model bundle")
    train.add_argument("--results", default="results.json", help="where to save metrics JSON")
    train.add_argument("--report", default=None, help="write a self-contained HTML report here")
    train.add_argument("--plots", default=None, help="save chart PNGs into this directory")
    train.add_argument("--seed", type=int, default=DEFAULT_SEED)
    train.add_argument("--no-autoencoder", action="store_true")
    train.add_argument("--no-temporal", action="store_true")

    detect = sub.add_parser("detect", help="score a telemetry CSV with a saved model bundle")
    detect.add_argument("--model", required=True, help="model bundle (.joblib) from `offcourse train`/`demo`")
    detect.add_argument("--telemetry", required=True, help="telemetry CSV in the offcourse schema")
    detect.add_argument("--threshold", type=float, default=0.5, help="minimum anomaly probability (default 0.5)")
    detect.add_argument("--json", action="store_true", help="print machine-readable JSON")

    live = sub.add_parser(
        "live",
        help="stream a mission tick-by-tick with real-time detection and a live 3D dashboard",
    )
    live.add_argument("--model", required=True, help="model bundle (.joblib) from `offcourse train`/`demo`")
    live.add_argument("--host", default="127.0.0.1", help="dashboard bind address (default: 127.0.0.1)")
    live.add_argument("--port", type=int, default=8765, help="dashboard port; 0 picks a free port")
    live.add_argument("--mission-kind", choices=MISSION_KINDS, default="orbit")
    live.add_argument(
        "--anomaly",
        default="random",
        help="random, none, or one of: " + ", ".join(sorted(ANOMALY_KINDS)),
    )
    live.add_argument("--seed", type=int, default=DEFAULT_SEED)
    live.add_argument("--speed", type=float, default=1.0, help="replay speed multiplier (1 = real time)")
    live.add_argument("--threshold", type=float, default=0.5, help="minimum anomaly probability")
    live.add_argument("--linger", type=float, default=0.0, help="seconds to keep serving after the mission ends")
    live.add_argument("--open", action="store_true", help="open the dashboard in the default browser")

    validate = sub.add_parser(
        "validate",
        help="multi-seed and unseen mission-family validation of all detectors",
    )
    validate.add_argument(
        "--out", default="validation.json", help="where to save the validation JSON"
    )
    validate.add_argument(
        "--seeds",
        type=int,
        default=len(DEFAULT_VALIDATION_SEEDS),
        help="how many default validation seeds to use",
    )
    validate.add_argument(
        "--seed-list",
        default=None,
        help="comma-separated explicit seeds (overrides --seeds)",
    )
    validate.add_argument("--normal-per-kind", type=int, default=DEFAULT_NORMAL_PER_KIND)
    validate.add_argument("--anomaly-per-class", type=int, default=DEFAULT_ANOMALY_PER_CLASS)
    validate.add_argument("--no-autoencoder", action="store_true")
    validate.add_argument("--no-temporal", action="store_true")
    validate.add_argument("--skip-multiseed", action="store_true")
    validate.add_argument("--skip-family", action="store_true")
    validate.add_argument("--skip-cross-source", action="store_true")

    federated = sub.add_parser(
        "federated",
        help="simulate federated anomaly-detection training across non-IID drone clients (FedAvg)",
    )
    federated.add_argument(
        "--data", default=None, help="dataset directory; if omitted a dataset is generated in memory"
    )
    federated.add_argument("--out", default="federated.json", help="where to save the federated results JSON")
    federated.add_argument("--clients", type=int, default=5, help="number of drone clients (2–5)")
    federated.add_argument("--rounds", type=int, default=6)
    federated.add_argument("--local-epochs", type=int, default=2)
    federated.add_argument("--hidden", type=int, default=16)
    federated.add_argument("--seed", type=int, default=DEFAULT_SEED)
    federated.add_argument("--normal-per-kind", type=int, default=DEFAULT_NORMAL_PER_KIND)
    federated.add_argument("--anomaly-per-class", type=int, default=DEFAULT_ANOMALY_PER_CLASS)

    serve = sub.add_parser(
        "serve",
        help="serve the interactive 3D web platform (FastAPI + WebSockets + built React SPA)",
    )
    serve.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--model-dir", default=None, help="directory scanned for .joblib model bundles")
    serve.add_argument("--data-dir", default=None, help="directory for dataset manifests and uploaded CSVs")
    serve.add_argument("--static-dir", default=None, help="built frontend directory (frontend/dist)")
    serve.add_argument("--validation-file", default=None, help="validation.json artifact to display")

    sub.add_parser("version", help="print the version")
    return parser


def _print_dataset_summary(dataset: Dataset) -> None:
    summary = dataset.summary()
    labels = summary["labels"]
    print(
        f"dataset  {summary['missions']} missions | {summary['train_missions']} train / "
        f"{summary['test_missions']} test | {summary['ticks']} ticks | {summary['duration_s']:.0f}s"
    )
    print(
        "labels   "
        + " | ".join(f"{label}={count}" for label, count in labels.items() if count)
    )
    print(
        "kinds    "
        + " | ".join(f"{kind}={count}" for kind, count in summary["mission_kinds"].items())
    )


def _print_training_summary(results: dict[str, Any]) -> None:
    data = results["data"]
    supervised = results["models"]["supervised"]
    binary = supervised["binary"]
    multi = supervised["multiclass"]
    print(
        f"windows  {data['train_windows']} train / {data['test_windows']} test | "
        f"{results['feature_count']} features"
    )
    print(
        "supervised  "
        f"acc={multi['accuracy']:.3f} macro-F1={multi['macro_f1']:.3f} | "
        f"anomaly precision={binary['precision']:.3f} recall={binary['recall']:.3f} "
        f"F1={binary['f1']:.3f} AUC={binary['roc_auc']:.3f} FPR={binary['false_positive_rate']:.3f}"
    )
    for label in multi["confusion_matrix"]["labels"]:
        metrics = multi["per_class"][label]
        print(
            f"  {label:<14s} P={metrics['precision']:.2f} R={metrics['recall']:.2f} "
            f"F1={metrics['f1']:.2f} n={metrics['support']}"
        )
    for info in results["models"].get("unsupervised", {}).values():
        metrics = info["metrics"]
        print(
            f"{info['name'].split(' (')[0]:<23s} "
            f"recall={metrics['recall']:.3f} F1={metrics['f1']:.3f} "
            f"AUC={metrics['roc_auc']:.3f} FPR={metrics['false_positive_rate']:.3f} "
            f"(threshold={metrics['threshold']:.3f})"
        )


def _write_results(path: Path, results: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def _run_simulate(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    dataset = generate_dataset(
        Path(args.out),
        seed=args.seed,
        normal_per_kind=args.normal_per_kind,
        anomaly_per_class=args.anomaly_per_class,
    )
    elapsed = time.perf_counter() - started
    print(f"simulated {dataset.summary()['missions']} missions into {Path(args.out).resolve()} in {elapsed:.2f}s")
    _print_dataset_summary(dataset)
    return 0


def _run_train(args: argparse.Namespace, dataset_summary: dict[str, Any] | None = None) -> int:
    dataset = load_dataset(args.data)
    window_dataset = dataset.window_dataset()
    result = train_and_evaluate(
        window_dataset,
        seed=args.seed,
        include_autoencoder=not args.no_autoencoder,
        include_temporal=not args.no_temporal,
    )
    results = result.results
    results["dataset"] = dataset_summary or dataset.summary()
    save_bundle(args.model, result.bundle)
    _write_results(Path(args.results), results)
    print(f"model     {Path(args.model).resolve()}")
    print(f"results   {Path(args.results).resolve()}")
    _print_training_summary(results)

    if args.report or args.plots:
        plots = build_plots(dataset, result.bundle, results)
        if args.report:
            html_text = render_report(results, plots, dataset_summary=results["dataset"])
            write_report(args.report, html_text)
            print(f"report    {Path(args.report).resolve()}")
        if args.plots:
            plots_dir = Path(args.plots)
            for name, data in plots.items():
                save_png(data, plots_dir / f"{name}.png")
            print(f"plots     {plots_dir.resolve()}")
    return 0


def _run_demo(args: argparse.Namespace) -> int:
    out = Path(args.out)
    dataset_dir = out / "dataset"
    print(f"offcourse demo | seed={args.seed} | out={out.resolve()}")
    started = time.perf_counter()
    dataset = generate_dataset(
        dataset_dir,
        seed=args.seed,
        normal_per_kind=args.normal_per_kind,
        anomaly_per_class=args.anomaly_per_class,
    )
    print(f"simulated {dataset.summary()['missions']} missions in {time.perf_counter() - started:.2f}s")
    _print_dataset_summary(dataset)

    started_train = time.perf_counter()
    window_dataset = dataset.window_dataset()
    result = train_and_evaluate(
        window_dataset,
        seed=args.seed,
        include_autoencoder=not args.no_autoencoder,
        include_temporal=not args.no_temporal,
    )
    results = result.results
    results["dataset"] = dataset.summary()
    model_path = out / "model.joblib"
    results_path = out / "results.json"
    report_path = out / "report.html"
    save_bundle(model_path, result.bundle)
    _write_results(results_path, results)
    print(f"trained in {time.perf_counter() - started_train:.2f}s")
    _print_training_summary(results)

    plots = build_plots(dataset, result.bundle, results)
    save_png(plots["hero"], out / "hero.png")
    html_text = render_report(results, plots, dataset_summary=results["dataset"])
    write_report(report_path, html_text)
    print("artifacts")
    print(f"  report   {report_path.resolve()}")
    print(f"  results  {results_path.resolve()}")
    print(f"  model    {model_path.resolve()}")
    print(f"  hero     {(out / 'hero.png').resolve()}")
    print(f"  dataset  {dataset_dir.resolve()}")
    if args.open:
        webbrowser.open(report_path.resolve().as_uri())
    return 0


def _spans_from_predictions(
    windows: Any, predicted: np.ndarray, anomaly_prob: np.ndarray, threshold: float
) -> list[dict[str, Any]]:
    labels = []
    for i in range(len(windows)):
        label = str(predicted[i])
        if label != NORMAL and float(anomaly_prob[i]) < threshold:
            label = NORMAL
        labels.append(label)

    spans: list[dict[str, Any]] = []
    active: dict[str, Any] | None = None
    for window, label, score in zip(windows, labels, anomaly_prob):
        if label == NORMAL:
            if active is not None:
                spans.append(active)
                active = None
            continue
        if active is not None and active["label"] == label and window.start_s <= active["end_s"] + 1e-6:
            active["end_s"] = max(active["end_s"], window.end_s)
            active["windows"] += 1
            active["scores"].append(float(score))
        else:
            if active is not None:
                spans.append(active)
            active = {
                "label": label,
                "start_s": window.start_s,
                "end_s": window.end_s,
                "windows": 1,
                "scores": [float(score)],
            }
    if active is not None:
        spans.append(active)
    for span in spans:
        scores = span.pop("scores")
        span["mean_anomaly_prob"] = round(float(np.mean(scores)), 4)
        span["max_anomaly_prob"] = round(float(np.max(scores)), 4)
        span["start_s"] = round(float(span["start_s"]), 2)
        span["end_s"] = round(float(span["end_s"]), 2)
    return spans


def _run_detect(args: argparse.Namespace) -> int:
    bundle: ModelBundle = load_bundle(args.model)
    telemetry = read_telemetry_csv(args.telemetry)
    columns = telemetry.to_arrays()
    windows, predictions = score_recording(bundle, columns)
    spans = _spans_from_predictions(
        windows, predictions["predicted"], predictions["anomaly_prob"], args.threshold
    )
    if args.json:
        payload = {
            "telemetry": str(Path(args.telemetry)),
            "model": str(Path(args.model)),
            "ticks": len(telemetry),
            "duration_s": round(telemetry.duration_s, 2),
            "windows": len(windows),
            "threshold": args.threshold,
            "spans": spans,
            "window_predictions": [
                {
                    "start_s": round(window.start_s, 2),
                    "end_s": round(window.end_s, 2),
                    "label": str(label),
                    "anomaly_prob": round(float(prob), 4),
                    "confidence": round(float(conf), 4),
                    "isolation_forest_anomaly": bool(if_anom),
                    **(
                        {
                            "temporal_anomaly": bool(
                                predictions["temporal_anomaly"][position]
                            ),
                            "temporal_score": round(
                                float(predictions["temporal_score"][position]), 5
                            ),
                        }
                        if "temporal_anomaly" in predictions
                        else {}
                    ),
                }
                for position, (window, label, prob, conf, if_anom) in enumerate(
                    zip(
                        windows,
                        predictions["predicted"],
                        predictions["anomaly_prob"],
                        predictions["confidence"],
                        predictions["iforest_anomaly"],
                    )
                )
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(
        f"{Path(args.telemetry).name} | {len(telemetry)} ticks | "
        f"{telemetry.duration_s:.1f}s | {len(windows)} windows | threshold {args.threshold:.2f}"
    )
    if not spans:
        print("no anomaly detected")
        return 0
    print("detected anomaly spans")
    for span in spans:
        print(
            f"  {span['start_s']:6.1f}s -> {span['end_s']:6.1f}s  "
            f"{span['label']:<14s}  mean p={span['mean_anomaly_prob']:.2f}  "
            f"max p={span['max_anomaly_prob']:.2f}  ({span['windows']} windows)"
        )
    return 0


def _run_live(args: argparse.Namespace) -> int:
    run_live(
        model_path=args.model,
        host=args.host,
        port=args.port,
        mission_kind=args.mission_kind,
        anomaly_kind=args.anomaly,
        seed=args.seed,
        speed=args.speed,
        threshold=args.threshold,
        open_browser=args.open,
        linger=args.linger,
        print_fn=print,
    )
    return 0


def _run_validate(args: argparse.Namespace) -> int:
    if args.seed_list:
        seeds = [int(token.strip()) for token in args.seed_list.split(",") if token.strip()]
    elif args.seeds > 0:
        seeds = list(DEFAULT_VALIDATION_SEEDS[: args.seeds])
        index = len(DEFAULT_VALIDATION_SEEDS)
        while len(seeds) < args.seeds:
            seeds.append(DEFAULT_SEED + 10_000 * index)
            index += 1
    else:
        raise ValueError("--seeds must be at least 1")
    if not seeds:
        raise ValueError("no validation seeds provided")

    def progress(position: int, total: int, seed: int, metrics: dict[str, Any]) -> None:
        supervised = metrics["supervised"]
        print(
            f"  seed {position}/{total} ({seed}): macro-F1={supervised['macro_f1']:.3f} "
            f"anomaly-F1={supervised['anomaly_f1']:.3f}"
        )

    payload = run_validation(
        seeds=seeds,
        normal_per_kind=args.normal_per_kind,
        anomaly_per_class=args.anomaly_per_class,
        include_autoencoder=not args.no_autoencoder,
        include_temporal=not args.no_temporal,
        multiseed=not args.skip_multiseed,
        family_holdout=not args.skip_family,
        cross_source=not args.skip_cross_source,
        progress=progress,
    )
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(format_validation_summary(payload))
    print(f"validation {output_path.resolve()}")
    return 0


def _run_federated(args: argparse.Namespace) -> int:
    if args.data:
        dataset = load_dataset(args.data)
    else:
        dataset = generate_in_memory(
            seed=args.seed,
            normal_per_kind=args.normal_per_kind,
            anomaly_per_class=args.anomaly_per_class,
        )
    window_dataset = dataset.window_dataset()
    payload = run_federated_experiment(
        window_dataset,
        clients=args.clients,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        hidden=args.hidden,
        seed=args.seed,
    )
    payload["dataset"] = dataset.summary()
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(format_federated_summary(payload))
    print(f"federated results {output_path.resolve()}")
    return 0


def _run_serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
        from .web.app import create_app
    except ImportError as error:
        raise ValueError(
            "web platform dependencies are missing; run `pip install -e \".[web]\"`"
        ) from error
    app = create_app(
        model_dir=args.model_dir,
        data_dir=args.data_dir,
        static_dir=args.static_dir,
        validation_file=args.validation_file,
    )
    print(f"offcourse web platform | http://{args.host}:{args.port}/")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "version":
            print(f"offcourse {__version__}")
            return 0
        if args.command == "simulate":
            return _run_simulate(args)
        if args.command == "train":
            return _run_train(args)
        if args.command == "demo":
            return _run_demo(args)
        if args.command == "detect":
            return _run_detect(args)
        if args.command == "live":
            return _run_live(args)
        if args.command == "validate":
            return _run_validate(args)
        if args.command == "federated":
            return _run_federated(args)
        if args.command == "serve":
            return _run_serve(args)
    except (ValueError, FileNotFoundError, OSError) as error:
        print(f"offcourse: error: {error}", file=sys.stderr)
        return 2
    parser.print_help()
    return 2
