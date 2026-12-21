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
    DEFAULT_ANOMALY_PER_CLASS,
    DEFAULT_NORMAL_PER_KIND,
    DEFAULT_SEED,
    NORMAL,
)
from .dataset import Dataset, generate_dataset, load_dataset
from .features import FEATURE_NAMES
from .models import (
    ModelBundle,
    load_bundle,
    save_bundle,
    score_recording,
    train_and_evaluate,
)
from .report import build_plots, render_report, save_png, write_report
from .telemetry import read_telemetry_csv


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

    detect = sub.add_parser("detect", help="score a telemetry CSV with a saved model bundle")
    detect.add_argument("--model", required=True, help="model bundle (.joblib) from `offcourse train`/`demo`")
    detect.add_argument("--telemetry", required=True, help="telemetry CSV in the offcourse schema")
    detect.add_argument("--threshold", type=float, default=0.5, help="minimum anomaly probability (default 0.5)")
    detect.add_argument("--json", action="store_true", help="print machine-readable JSON")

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
                }
                for window, label, prob, conf in zip(
                    windows,
                    predictions["predicted"],
                    predictions["anomaly_prob"],
                    predictions["confidence"],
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
    except (ValueError, FileNotFoundError) as error:
        print(f"offcourse: error: {error}", file=sys.stderr)
        return 2
    parser.print_help()
    return 2
