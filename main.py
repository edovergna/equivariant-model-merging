"""Entry point for independent experiment packages; MNIST is implemented first."""
import argparse
import json
from pathlib import Path

from common.runtime import select_device

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("mnist",), default="mnist")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train both families and validate; no test evaluation")
    training.add_argument("--config", type=Path, default=ROOT / "configs/mnist/validation.json")
    training.add_argument("--output-dir", type=Path, default=ROOT / "results/mnist/validation")
    training.add_argument("--models", choices=("eq", "cnn"), nargs="+")
    training.add_argument("--seeds", type=int, nargs="+")
    training.add_argument("--epochs", type=int)
    training.add_argument("--width-scale", type=float)
    training.add_argument("--group", choices=("C4", "D4"))
    training.add_argument("--skip-plot", action="store_true",
                          help="skip shared summary plots (useful for parallel shards)")
    for command in (training,):
        command.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
        command.add_argument("--data-root", type=Path, default=ROOT / "data")
        command.add_argument("--download", action="store_true")
    branches = commands.add_parser("branch", help="train resumable same-base branches")
    branches.add_argument("--source-dir", type=Path,
                          default=ROOT / "results/mnist/validation_5epoch")
    branches.add_argument("--output-dir", type=Path,
                          default=ROOT / "results/mnist/branches_2epoch")
    branches.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    branches.add_argument("--models", choices=("eq", "cnn"), nargs="+", default=["eq", "cnn"])
    branches.add_argument("--branches", type=int, default=4)
    branches.add_argument("--epochs", type=int, default=2)
    branches.add_argument("--checkpoint", choices=("last.pt", "best.pt"), default="last.pt")
    branches.add_argument("--protocol-seeds", type=int, nargs="+",
                          help="full seed set declared by parallel shards")
    branches.add_argument("--protocol-models", choices=("eq", "cnn"), nargs="+",
                          help="full family set declared by parallel shards")
    branches.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    branches.add_argument("--data-root", type=Path, default=ROOT / "data")
    branches.add_argument("--download", action="store_true")
    interpolation = commands.add_parser(
        "interpolate", help="evaluate same-base branch pairs in both directions"
    )
    interpolation.add_argument("--source-dir", type=Path,
                               default=ROOT / "results/mnist/branches_2epoch")
    interpolation.add_argument("--output-dir", type=Path,
                               default=ROOT / "results/mnist/interpolations_2epoch")
    interpolation.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    interpolation.add_argument("--models", choices=("eq", "cnn"), nargs="+",
                               default=["eq", "cnn"])
    interpolation.add_argument("--branches", type=int, default=4)
    interpolation.add_argument("--steps", type=int, default=11)
    interpolation.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"),
                               default="auto")
    interpolation.add_argument("--data-root", type=Path, default=ROOT / "data")
    interpolation.add_argument("--download", action="store_true")
    independent = commands.add_parser(
        "interpolate-independent",
        help="evaluate branch endpoints descended from different initializations",
    )
    independent.add_argument("--source-dir", type=Path,
                             default=ROOT / "results/mnist/branches_2epoch")
    independent.add_argument("--output-dir", type=Path,
                             default=ROOT / "results/mnist/interpolations_independent_branch0")
    independent.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    independent.add_argument("--models", choices=("eq", "cnn"), nargs="+",
                             default=["eq", "cnn"])
    independent.add_argument("--branch", type=int, default=0)
    independent.add_argument("--steps", type=int, default=11)
    independent.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"),
                             default="auto")
    independent.add_argument("--data-root", type=Path, default=ROOT / "data")
    independent.add_argument("--download", action="store_true")
    aligned = commands.add_parser(
        "align-independent",
        help="weight-match independent endpoints and evaluate bidirectional interpolation",
    )
    aligned.add_argument("--source-dir", type=Path,
                         default=ROOT / "results/mnist/branches_2epoch")
    aligned.add_argument("--output-dir", type=Path,
                         default=ROOT / "results/mnist/interpolations_aligned_branch0")
    aligned.add_argument("--raw-output-dir", type=Path,
                         default=ROOT / "results/mnist/interpolations_independent_branch0")
    aligned.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    aligned.add_argument("--models", choices=("eq", "cnn"), nargs="+",
                         default=["eq", "cnn"])
    aligned.add_argument("--branch", type=int, default=0)
    aligned.add_argument("--steps", type=int, default=11)
    aligned.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"),
                         default="auto")
    aligned.add_argument("--data-root", type=Path, default=ROOT / "data")
    aligned.add_argument("--download", action="store_true")
    zipped = commands.add_parser(
        "zip-independent",
        help="activation-match and ZipIt-merge endpoints from different initializations",
    )
    zipped.add_argument("--source-dir", type=Path,
                        default=ROOT / "results/mnist/branches_2epoch")
    zipped.add_argument("--output-dir", type=Path,
                        default=ROOT / "results/mnist/zipit_branch0")
    zipped.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    zipped.add_argument("--models", choices=("eq", "cnn"), nargs="+",
                        default=["eq", "cnn"])
    zipped.add_argument("--branch", type=int, default=0)
    zipped.add_argument("--calibration-examples", type=int, default=1024)
    zipped.add_argument("--recalibration-examples", type=int, default=4096)
    zipped.add_argument("--samples-per-batch", type=int, default=4096)
    zipped.add_argument("--alpha", type=float, default=0.3)
    zipped.add_argument("--beta", type=float, default=0.125)
    zipped.add_argument("--pairing", choices=("all", "disjoint"), default="all")
    zipped.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"),
                        default="auto")
    zipped.add_argument("--data-root", type=Path, default=ROOT / "data")
    zipped.add_argument("--download", action="store_true")
    eq_zipped = commands.add_parser(
        "zip-eq-variants",
        help="compare group-aware and unconstrained-channel ZipIt on EQ endpoints",
    )
    eq_zipped.add_argument("--source-dir", type=Path,
                           default=ROOT / "results/mnist/branches_2epoch")
    eq_zipped.add_argument("--output-dir", type=Path,
                           default=ROOT / "results/mnist/zipit_eq_variants_branch0")
    eq_zipped.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    eq_zipped.add_argument("--branch", type=int, default=0)
    eq_zipped.add_argument("--calibration-examples", type=int, default=1024)
    eq_zipped.add_argument("--recalibration-examples", type=int, default=4096)
    eq_zipped.add_argument("--samples-per-batch", type=int, default=512)
    eq_zipped.add_argument("--alpha", type=float, default=0.3)
    eq_zipped.add_argument("--beta", type=float, default=0.125)
    eq_zipped.add_argument("--pairing", choices=("all", "disjoint"), default="all")
    eq_zipped.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"),
                           default="auto")
    eq_zipped.add_argument("--data-root", type=Path, default=ROOT / "data")
    eq_zipped.add_argument("--download", action="store_true")
    projected = commands.add_parser(
        "project-eq-zipit",
        help="project saved unconstrained-channel ZipIt merges onto the equivariant subspace",
    )
    projected.add_argument("--source-dir", type=Path, required=True)
    projected.add_argument("--output-dir", type=Path, required=True)
    projected.add_argument("--recalibration-examples", type=int, default=4096)
    projected.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"),
                           default="auto")
    projected.add_argument("--data-root", type=Path, default=ROOT / "data")
    projected.add_argument("--download", action="store_true")
    disjoint_training = commands.add_parser(
        "train-disjoint-tasks",
        help="train one class-disjoint MNIST endpoint family/task shard",
    )
    disjoint_training.add_argument(
        "--config", type=Path, default=ROOT / "configs/mnist/disjoint_tasks_c4.json")
    disjoint_training.add_argument("--output-dir", type=Path, required=True)
    disjoint_training.add_argument("--family", choices=("eq", "cnn"), required=True)
    disjoint_training.add_argument("--task", choices=("a", "b"), required=True)
    disjoint_training.add_argument("--seeds", type=int, nargs="+", required=True)
    disjoint_training.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"),
                                   default="auto")
    disjoint_training.add_argument("--data-root", type=Path, default=ROOT / "data")
    disjoint_training.add_argument("--download", action="store_true")
    disjoint_merge = commands.add_parser(
        "merge-disjoint-tasks",
        help="merge class-disjoint endpoints while retaining both task heads",
    )
    disjoint_merge.add_argument(
        "--config", type=Path, default=ROOT / "configs/mnist/disjoint_tasks_c4.json")
    disjoint_merge.add_argument("--source-dir", type=Path, required=True)
    disjoint_merge.add_argument("--output-dir", type=Path, required=True)
    disjoint_merge.add_argument("--family", choices=("eq", "cnn"), required=True)
    disjoint_merge.add_argument("--seeds", type=int, nargs="+", required=True)
    disjoint_merge.add_argument("--calibration-examples", type=int, default=1024)
    disjoint_merge.add_argument("--recalibration-examples", type=int, default=4096)
    disjoint_merge.add_argument("--samples-per-batch", type=int, default=512)
    disjoint_merge.add_argument("--alpha", type=float, default=0.3)
    disjoint_merge.add_argument("--beta", type=float, default=0.125)
    disjoint_merge.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"),
                                default="auto")
    disjoint_merge.add_argument("--data-root", type=Path, default=ROOT / "data")
    disjoint_merge.add_argument("--download", action="store_true")
    evaluation = commands.add_parser("evaluate", help="evaluate one saved checkpoint")
    evaluation.add_argument("--checkpoint", type=Path, required=True)
    evaluation.add_argument("--split", choices=("validation", "test"), default="validation")
    evaluation.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    evaluation.add_argument("--data-root", type=Path, default=ROOT / "data")
    evaluation.add_argument("--download", action="store_true")
    prediction = commands.add_parser("predict", help="print checkpoint predictions for sampled images")
    prediction.add_argument("--checkpoint", type=Path, required=True)
    prediction.add_argument("--split", choices=("validation", "test"), default="validation")
    prediction.add_argument("--count", type=int, default=20)
    prediction.add_argument("--sample-seed", type=int, default=0)
    prediction.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    prediction.add_argument("--data-root", type=Path, default=ROOT / "data")
    prediction.add_argument("--download", action="store_true")
    grid = commands.add_parser("predict-grid", help="save a 10x10 grid of images and predictions")
    grid.add_argument("--checkpoint", type=Path, required=True)
    grid.add_argument("--split", choices=("validation", "test"), default="validation")
    grid.add_argument("--rotation", type=int, choices=(0, 90, 180, 270), default=0)
    grid.add_argument("--sample-seed", type=int, default=0)
    grid.add_argument("--output", type=Path)
    grid.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    grid.add_argument("--data-root", type=Path, default=ROOT / "data")
    grid.add_argument("--download", action="store_true")
    plotting = commands.add_parser("plot", help="rebuild validation plots from saved histories")
    plotting.add_argument("--output-dir", type=Path, default=ROOT / "results/mnist/validation")
    inspect = commands.add_parser("inspect", help="check matched model sizes and forward passes")
    inspect.add_argument("--width-scale", type=float, default=1.0)
    inspect.add_argument("--group", choices=("C4", "D4"), default="C4")
    inspect.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    download = commands.add_parser("download", help="download torchvision's original MNIST files")
    download.add_argument("--data-root", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    if args.command == "download":
        from torchvision.datasets import MNIST
        MNIST(args.data_root, train=True, download=True)
        MNIST(args.data_root, train=False, download=True)
        return
    if args.command == "inspect":
        import torch
        from experiments.mnist.models import build_model
        torch.set_num_threads(2)
        device = select_device(args.device)
        for family in ("eq", "cnn"):
            model, metadata = build_model(family, args.width_scale, args.group)
            model.to(device).eval()
            with torch.inference_mode():
                logits = model(torch.zeros(2, 1, 29, 29, device=device))
            print(json.dumps(dict(**metadata, output_shape=list(logits.shape), device=str(device)), indent=2))
        return
    from experiments.mnist import run
    if args.command == "train":
        config = json.loads(args.config.read_text())
        for key in ("models", "seeds", "epochs", "width_scale", "group"):
            if getattr(args, key) is not None:
                config[key] = getattr(args, key)
        run.train(config, args.data_root, args.output_dir, select_device(args.device),
                  args.download, make_plots=not args.skip_plot)
    elif args.command == "evaluate":
        run.evaluate_checkpoint(args.checkpoint, args.data_root, select_device(args.device), args.split, args.download)
    elif args.command == "predict":
        run.print_predictions(args.checkpoint, args.data_root, select_device(args.device),
                              args.split, args.count, args.sample_seed, args.download)
    elif args.command == "predict-grid":
        run.save_prediction_grid(args.checkpoint, args.data_root, select_device(args.device),
                                 args.split, args.rotation, args.sample_seed,
                                 args.output, args.download)
    elif args.command == "branch":
        run.train_branches(args.source_dir, args.output_dir, args.data_root,
                           select_device(args.device), args.seeds, args.models,
                           args.branches, args.epochs, args.checkpoint, args.download,
                           args.protocol_seeds, args.protocol_models)
    elif args.command == "interpolate":
        run.interpolate_branches(args.source_dir, args.output_dir, args.data_root,
                                 select_device(args.device), args.seeds, args.models,
                                 args.branches, args.steps, args.download)
    elif args.command == "interpolate-independent":
        run.interpolate_independent(args.source_dir, args.output_dir, args.data_root,
                                    select_device(args.device), args.seeds, args.models,
                                    args.branch, args.steps, args.download)
    elif args.command == "align-independent":
        run.interpolate_aligned_independent(
            args.source_dir, args.output_dir, args.raw_output_dir, args.data_root,
            select_device(args.device), args.seeds, args.models,
            args.branch, args.steps, args.download,
        )
    elif args.command == "zip-independent":
        run.zip_independent(
            args.source_dir, args.output_dir, args.data_root,
            select_device(args.device), args.seeds, args.models, args.branch,
            args.calibration_examples, args.recalibration_examples,
            args.samples_per_batch, args.alpha, args.beta, args.download,
            args.pairing,
        )
    elif args.command == "zip-eq-variants":
        run.compare_eq_zipit_variants(
            args.source_dir, args.output_dir, args.data_root,
            select_device(args.device), args.seeds, args.branch,
            args.calibration_examples, args.recalibration_examples,
            args.samples_per_batch, args.alpha, args.beta, args.download,
            args.pairing,
        )
    elif args.command == "project-eq-zipit":
        run.project_unconstrained_zipit(
            args.source_dir, args.output_dir, args.data_root,
            select_device(args.device), args.recalibration_examples, args.download,
        )
    elif args.command == "train-disjoint-tasks":
        from experiments.mnist import disjoint_tasks
        config = json.loads(args.config.read_text())
        disjoint_tasks.train_endpoints(
            config, args.data_root, args.output_dir, select_device(args.device),
            args.family, args.task, args.seeds, args.download,
        )
    elif args.command == "merge-disjoint-tasks":
        from experiments.mnist import disjoint_tasks
        config = json.loads(args.config.read_text())
        disjoint_tasks.merge_tasks(
            config, args.data_root, args.source_dir, args.output_dir,
            select_device(args.device), args.family, args.seeds,
            args.calibration_examples, args.recalibration_examples,
            args.samples_per_batch, args.alpha, args.beta, args.download,
        )
    elif args.command == "plot":
        run.plot(args.output_dir)


if __name__ == "__main__":
    main()
