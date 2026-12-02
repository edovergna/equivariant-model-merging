"""C4/D4 residual-CNN sources for grayscale datasets and CIFAR-10; never submits jobs."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F
from escnn import gspaces, nn as enn

from common.engine import classification_optimizer, train_epoch
from common.runtime import environment_info, save_checkpoint, seed_everything, write_json
from experiments.planar.data import augmentation_for_group, training_data
from experiments.planar.disjoint_tasks import TASKS, evaluate_task, task_datasets, train_endpoints
from experiments.planar.models import count_parameters, planar_space
from training.planar.runtime import checkpoint_sha256, make_loader, symmetry_actions, validate_config
from third_party.escnn.residual_block import WideBasic, convolution

ROOT = Path(__file__).resolve().parents[2]
CLIP_COMMIT = "d50d76daa670286dd6cacf3bcd80b5e4823fc8e1"
CIFAR_CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")


def prepare_text_prototypes(output, device):
    """Cache fixed CLIP class targets once; CLIP image inference is never used."""
    if output.exists():
        raise FileExistsError(output)
    clip_root=ROOT/".deps/CLIP"
    revision=subprocess.check_output(["git","-C",str(clip_root),"rev-parse","HEAD"],text=True).strip()
    if revision!=CLIP_COMMIT:
        raise ValueError("CLIP source is not at the pinned ZipIt dependency revision")
    sys.path[:0]=[str(ROOT/".deps/clip-runtime"),str(clip_root)]
    import clip
    from clip.clip import _MODELS
    torch.set_num_threads(4)
    prompts=[f"a photo of a {name}" for name in CIFAR_CLASSES]
    model,_=clip.load("ViT-B/32",device=device,jit=False,download_root=str(ROOT/".deps/clip-weights"))
    model.eval()
    with torch.inference_mode():
        tokens=clip.tokenize(prompts).to(device)
        vectors=F.normalize(model.encode_text(tokens).float(),dim=-1).cpu()
    if vectors.shape!=(10,512) or not torch.isfinite(vectors).all():
        raise AssertionError("Invalid CLIP text vectors")
    url=_MODELS["ViT-B/32"]
    weights=ROOT/".deps/clip-weights"/url.split("/")[-1]
    weight_sha=checkpoint_sha256(weights)
    if weight_sha!=url.split("/")[-2]:
        raise AssertionError("CLIP model weight checksum failed")
    output.mkdir(parents=True)
    metadata=dict(class_names=list(CIFAR_CLASSES),prompts=prompts,model_name="ViT-B/32",
                  clip_commit=CLIP_COMMIT,weight_url=url,weight_sha256=weight_sha,
                  dimension=512,normalized=True,text_only=True,test_evaluated=False)
    path=output/"class_prototypes.pt"
    torch.save(dict(vectors=vectors,**metadata),path)
    write_json(output/"metadata.json",dict(**metadata,prototype_file_sha256=checkpoint_sha256(path),
               clip_source_sha256=checkpoint_sha256(clip_root/"clip/clip.py")))
    print(json.dumps(dict(path=str(path),sha256=checkpoint_sha256(path))),flush=True)


def load_text_prototypes(readout):
    path=Path(readout["prototype_bank"])
    if not path.is_absolute():path=ROOT/path
    if checkpoint_sha256(path)!=readout["prototype_sha256"]:
        raise ValueError("Text prototype checksum differs from frozen config")
    payload=torch.load(path,map_location="cpu",weights_only=True)
    vectors=payload["vectors"].float()
    if (payload["class_names"]!=list(CIFAR_CLASSES) or payload["clip_commit"]!=CLIP_COMMIT
            or payload["model_name"]!="ViT-B/32" or vectors.shape!=(10,512)
            or not torch.isfinite(vectors).all()):
        raise ValueError("Text prototype identity/order/dimensions differ")
    torch.testing.assert_close(vectors.norm(dim=-1),torch.ones(10),atol=1e-6,rtol=1e-6)
    return vectors


class ResidualCNN(nn.Module):
    """Six author-style preactivation blocks; regular fields throughout."""

    def __init__(self, fields=(6, 12, 24), blocks_per_stage=(2, 2, 2), num_classes=5,
                 input_channels=1, input_size=29, group="C4"):
        super().__init__()
        self.group = group
        self.gspace = planar_space(group)
        self.group_order = self.gspace.fibergroup.order()
        self.in_type = enn.FieldType(self.gspace, [self.gspace.trivial_repr] * input_channels)
        types = [enn.FieldType(self.gspace, [self.gspace.regular_repr] * f) for f in fields]
        self.fields, self.blocks_per_stage = tuple(fields), tuple(blocks_per_stage)
        self.input_size = input_size
        self.mask = enn.MaskModule(self.in_type, input_size, margin=1)
        self.stem = convolution(self.in_type, types[0], 5)
        blocks, previous, self.stage_ends = [], types[0], []
        self.block_stages = []
        for stage, (out_type, count) in enumerate(zip(types, blocks_per_stage)):
            for index in range(count):
                stride = 2 if stage > 0 and index == 0 else 1
                blocks.append(WideBasic(previous, out_type, out_type, stride))
                self.block_stages.append(stage)
                previous = out_type
            self.stage_ends.append(len(blocks) - 1)
        self.blocks = nn.ModuleList(blocks)
        self.final_bn = enn.InnerBatchNorm(previous, momentum=0.1)
        self.final_relu = enn.ReLU(previous, inplace=False)
        self.head = nn.Linear(fields[-1], num_classes)
        nn.init.zeros_(self.head.bias)

    def forward_features(self, images):
        value = self.stem(self.mask(enn.GeometricTensor(images, self.in_type)))
        for block in self.blocks:
            value = block(value)
        return self.final_relu(self.final_bn(value))

    def forward(self, images):
        value = self.forward_features(images).tensor
        # Average over group coordinates and spatial sites; retain field identity.
        pooled = value.reshape(len(value), self.fields[-1], self.group_order, *value.shape[2:]).mean((2, 3, 4))
        return self.head(pooled)

    def interface_plan(self):
        """Stage-tied stream maps plus independent main-branch hidden maps."""
        interfaces = [dict(name="stem", path="stem", fields=self.fields[0], stream_map="stage1")]
        for i, (block, stage) in enumerate(zip(self.blocks, self.block_stages)):
            interfaces.extend(
                [
                    dict(
                        name=f"block{i+1}/hidden",
                        path=f"blocks.{i}.relu2",
                        fields=len(block.conv1.out_type.representations),
                        stream_map=None,
                    ),
                    dict(
                        name=f"block{i+1}/output",
                        path=f"blocks.{i}",
                        fields=self.fields[stage],
                        stream_map=f"stage{stage+1}",
                    ),
                ]
            )
        return interfaces


class PrototypeResidualCNN(ResidualCNN):
    """Invariant image embedding classified against one fixed global text bank."""

    def __init__(self, fields, blocks_per_stage, vectors, task, logit_scale=100., **kwargs):
        super().__init__(fields,blocks_per_stage,num_classes=512,**kwargs)
        self.register_buffer("class_vectors",vectors.detach().float().clone())
        self.register_buffer("task_indices",torch.tensor(TASKS[task],dtype=torch.long))
        self.logit_scale=float(logit_scale)

    def encode_images(self,images):
        return super().forward(images)

    def all_class_logits(self,images):
        embedding=F.normalize(self.encode_images(images),dim=-1,eps=1e-12)
        return self.logit_scale*(embedding@self.class_vectors.T)

    def forward(self,images):
        # Local labels 0..4 correspond exactly to this task's ordered subset.
        return self.all_class_logits(images).index_select(-1,self.task_indices)


def build_residual_model(architecture, width_scale=1.0, group="C4", family="eq", task="a"):
    if family != "eq" or group not in ("C4", "D4"):
        raise ValueError("Residual sources require the C4 or D4 equivariant family")
    fields = tuple(max(1, round(f * width_scale)) for f in architecture["fields"])
    channels, size = architecture.get("input_channels", 1), architecture.get("input_size", 29)
    readout=architecture.get("readout")
    if readout is None:
        model = ResidualCNN(fields, architecture["blocks_per_stage"], num_classes=5,
                            input_channels=channels, input_size=size, group=group)
    else:
        model=PrototypeResidualCNN(fields,architecture["blocks_per_stage"],load_text_prototypes(readout),task,
            logit_scale=readout["logit_scale"],input_channels=channels,input_size=size,group=group)
    model.train()
    provenance = json.loads((ROOT / "third_party/escnn/residual_provenance.json").read_text())
    metadata = dict(
        name=f"{group} regular-field preactivation residual CNN",
        fields=list(fields),
        scalar_widths=[model.group_order * f for f in fields],
        blocks_per_stage=architecture["blocks_per_stage"],
        identity_shortcuts=sum(b.shortcut is None for b in model.blocks),
        projection_shortcuts=sum(b.shortcut is not None for b in model.blocks),
        input_channels=channels,
        input_size=size,
        group=group,
        output_classes=5,
        readout="mean over group and space, linear task head",
        trainable_parameters=count_parameters(model),
        upstream=provenance,
        interface_plan=model.interface_plan(),
    )
    if readout is not None:
        metadata.update(readout="group/spatial mean, invariant 512D image embedding, normalized fixed CLIP text targets",
                        embedding_dimension=512,global_output_classes=10,task_classes=list(TASKS[task]),
                        text_prototype_config=readout)
    return model,metadata


def load_config(path):
    config = json.loads(path.read_text())
    if set(config) != {"training", "architecture", "merging"}:
        raise ValueError("Expected training, architecture and merging sections")
    training = config["training"]
    validate_config(training)
    architecture = config["architecture"]
    if training.get("group") not in ("C4", "D4") or training["models"] != ["eq"]:
        raise ValueError("Residual source setup requires the C4 or D4 equivariant family")
    if (
        not {"fields", "blocks_per_stage"} <= set(architecture)
        or set(architecture) - {"fields", "blocks_per_stage", "input_channels", "input_size", "readout"}
        or len(architecture["fields"]) != 3
        or architecture["blocks_per_stage"] != [2, 2, 2]
    ):
        raise ValueError("This controlled architecture has three two-block stages")
    if any(not isinstance(f, int) or f < 1 for f in architecture["fields"]):
        raise ValueError("Fields must be positive integers")
    expected_input = (3, 33) if training.get("dataset") == "cifar10" else (1, 29)
    if (architecture.get("input_channels", 1), architecture.get("input_size", 29)) != expected_input:
        raise ValueError(f"Dataset requires input channels/size {expected_input}")
    if "readout" in architecture:
        readout=architecture["readout"]
        if (training.get("dataset")!="cifar10" or set(readout)!={"kind","dimension","prototype_bank","prototype_sha256","logit_scale"}
                or readout["kind"]!="clip_text" or readout["dimension"]!=512
                or readout["logit_scale"]!=100. or not isinstance(readout["prototype_sha256"],str)
                or len(readout["prototype_sha256"])!=64):
            raise ValueError("Expected the frozen 512D CIFAR CLIP-text readout")
    return config


def factory_for(config,task="a"):
    return lambda family, width_scale, group: build_residual_model(
        config["architecture"], width_scale, group, family, task
    )


@torch.no_grad()
def check_model(config, output, root, device):
    """Native architecture/shortcut, symmetry, gradient and reload preflight."""
    torch.set_num_threads(2)
    seed_everything(610)
    model, metadata = factory_for(config)("eq", config["training"]["width_scale"], config["training"]["group"])
    model = model.to(device).eval()
    images = torch.randn(3, metadata["input_channels"], metadata["input_size"],
                         metadata["input_size"], device=device)
    modules = dict(model.named_modules())
    values = {}
    handles = []
    for spec in model.interface_plan():
        handles.append(
            modules[spec["path"]].register_forward_hook(
                lambda _m, _i, value, name=spec["name"]: values.__setitem__(name, value)
            )
        )
    reference = model(images)
    features = dict(values)
    blocks = []
    for i, block in enumerate(model.blocks):
        shape = features[f"block{i+1}/output"].shape
        blocks.append(
            dict(
                index=i + 1,
                stage=model.block_stages[i] + 1,
                shape=list(shape),
                shortcut="identity" if block.shortcut is None else "projection",
            )
        )
    hidden_error, logit_error = 0.0, 0.0
    for element, (name, action) in enumerate(symmetry_actions(config["training"]["group"])):
        actual = model(action(images))
        g = list(model.gspace.fibergroup.elements)[element]
        torch.testing.assert_close(actual, reference, atol=3e-5, rtol=3e-4)
        logit_error = max(logit_error, float((actual - reference).abs().max()))
        for key, feature in features.items():
            expected = feature.transform(g).tensor
            observed = values[key].tensor
            torch.testing.assert_close(observed, expected, atol=3e-5, rtol=3e-4)
            hidden_error = max(
                hidden_error,
                float(
                    (observed - expected).square().mean().sqrt()
                    / expected.square().mean().sqrt().clamp_min(1e-12)
                ),
            )
    for handle in handles:
        handle.remove()
    # Explicitly verify the author's identity/projection branch computation.
    stream = model.stem(model.mask(enn.GeometricTensor(images, model.in_type)))
    for block in model.blocks:
        normalized = block.relu1(block.bn1(stream))
        main = block.conv2(block.relu2(block.bn2(block.conv1(normalized))))
        skip = stream if block.shortcut is None else block.shortcut(normalized)
        torch.testing.assert_close(block(stream).tensor, main.tensor + skip.tensor)
        stream = block(stream)
    model.train()
    with torch.enable_grad():
        optimizer = classification_optimizer(model, config["training"])
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(images), torch.tensor([0, 1, 2], device=device))
        loss.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
            raise AssertionError("Nonfinite residual gradients")
        optimizer.step()
    model.eval()
    expected = model(images)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "synthetic_smoke.pt"
    save_checkpoint(checkpoint, model, dict(architecture=metadata))
    reloaded, _ = factory_for(config)("eq", config["training"]["width_scale"], config["training"]["group"])
    reloaded = reloaded.to(device)
    reloaded.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"], strict=True
    )
    reloaded.eval()
    torch.testing.assert_close(reloaded(images), expected)
    for _, action in symmetry_actions(config["training"]["group"]):
        torch.testing.assert_close(reloaded(action(images)), expected, atol=3e-5, rtol=3e-4)
    train, val, split = task_datasets(root, config["training"])
    for task in TASKS:
        sample, label = train[task][0]
        if sample.shape != (metadata["input_channels"], metadata["input_size"], metadata["input_size"]) or not 0 <= label < 5:
            raise AssertionError("Invalid residual task data")
    result = dict(
        passed=True,
        architecture=metadata,
        blocks=blocks,
        max_logit_equivariance_error=logit_error,
        max_hidden_relative_rms=hidden_error,
        strict_reload_passed=True,
        synthetic_optimizer_step=True,
        source_training_performed=False,
        test_evaluated=False,
        train_counts={k: len(v) for k, v in train.items()},
        validation_counts={k: len(v) for k, v in val.items()},
        split_seed=config["training"]["split_seed"],
        config=config,
        implementation_sha256={
            str(p.relative_to(ROOT)): checkpoint_sha256(p)
            for p in (Path(__file__).resolve(), ROOT / "third_party/escnn/residual_block.py")
        },
        environment=environment_info(device),
    )
    write_json(output / "checks.json", result)
    print(json.dumps(result, indent=2), flush=True)


def time_epoch(config, root, output, device):
    """Prepared timing job: one real epoch per source task; never auto-submits."""
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    training = config["training"]
    torch.set_num_threads(training["threads"])
    train, val, _ = task_datasets(root, training, augment=True)
    rows = []
    for i, task in enumerate(TASKS):
        seed_everything(i * 10000)
        model, architecture = factory_for(config,task)("eq", training["width_scale"], training["group"])
        model = model.to(device)
        loader = make_loader(train[task], training, device, i * 10000 + 1, train=True)
        validation = make_loader(val[task], training, device, training["split_seed"])
        optimizer = classification_optimizer(model, training)
        started = time.monotonic()
        metrics = train_epoch(
            model,
            loader,
            optimizer,
            device,
            augmentation_for_group(training["group"]),
            torch.Generator().manual_seed(i * 10000 + 2),
        )
        validation_metrics = evaluate_task(model, validation, device, symmetry_actions(training["group"]))
        elapsed = time.monotonic() - started
        rows.append(
            dict(
                task=task,
                epoch_seconds=elapsed,
                train=metrics,
                validation=validation_metrics,
                planned_epochs=training["epochs"],
                estimated_run_hours=training["epochs"] * elapsed / 3600,
                architecture=architecture,
            )
        )
    write_json(
        output / "timing.json",
        dict(
            rows=rows,
            includes_source_initialization=False,
            estimate="one-epoch timing, not a measured full-run cost",
        ),
    )


@torch.inference_mode()
def evaluate_prototype_source(model,loader,device):
    """All ten prototypes are supported; joint prediction uses shared cosine scores."""
    model.eval()
    scores,targets=[],[]
    for images,labels in loader:
        scores.append(torch.stack([model.all_class_logits(action(images.to(device))).cpu()
                      for _,action in symmetry_actions(model.group)],1))
        targets.append(labels)
    logits,labels=torch.cat(scores),torch.cat(targets)
    rows={}
    for i,task in enumerate(TASKS):
        selected=labels//5==i
        local=logits[selected,:,5*i:5*(i+1)]
        probability=local.softmax(-1)
        rows[task]=dict(accuracy=(local.argmax(-1)==(labels[selected]%5)[:,None]).double().mean().item(),
            invariance_error=(probability-probability[:,:1]).square().sum(-1).mean().item(),examples=int(selected.sum()))
    probability=logits.softmax(-1)
    metrics=dict(task_a_accuracy=rows['a']['accuracy'],task_b_accuracy=rows['b']['accuracy'],
        mean_task_accuracy=(rows['a']['accuracy']+rows['b']['accuracy'])/2,
        joint_accuracy=(logits.argmax(-1)==labels[:,None]).double().mean().item(),
        mean_invariance_error=(rows['a']['invariance_error']+rows['b']['invariance_error'])/2,
        global_invariance_error=(probability-probability[:,:1]).square().sum(-1).mean().item(),
        tasks=rows,examples=len(labels),actions=model.group_order,supported_classes=list(range(10)),
        training_classes=model.task_indices.cpu().tolist(),
        joint_score_rule="one shared normalized CLIP-prototype bank; raw cosine scores across all ten classes",
        evaluation_split="validation",test_evaluated=False)
    return metrics,dict(logits=logits,labels=labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "text-prototypes", "check", "time", "train-pilot", "train"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--replicates", type=int, nargs="+")
    args = parser.parse_args()
    config = load_config(args.config)
    device = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.command == "text-prototypes":
        prepare_text_prototypes(args.output_dir,device)
    elif args.command == "prepare":
        train, val, split = task_datasets(args.data_root, config["training"], download=True)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(args.output_dir / "data.json", dict(
            dataset=config["training"].get("dataset", "cifar10"),
            train_counts={k: len(v) for k, v in train.items()},
            validation_counts={k: len(v) for k, v in val.items()},
            split=split, test_evaluated=False))
    elif args.command == "check":
        check_model(config, args.output_dir, args.data_root, device)
    elif args.command == "time":
        time_epoch(config, args.data_root, args.output_dir, device)
    else:
        seeds = (
            [0] if args.command == "train-pilot" else args.replicates or config["training"]["seeds"]
        )
        if not set(seeds) <= set(config["training"]["seeds"]):
            parser.error("Replicates must be in the frozen config")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = dict(
            training=config["training"],
            architecture=config["architecture"],
            implementation_sha256={
                str(p.relative_to(ROOT)): checkpoint_sha256(p)
                for p in (
                    Path(__file__).resolve(),
                    ROOT / "third_party/escnn/residual_block.py",
                    ROOT / "experiments/planar/disjoint_tasks.py",
                )
            },
        )
        if config["training"].get("dataset") == "cifar10":
            manifest["implementation_sha256"].update({
                str(p.relative_to(ROOT)): checkpoint_sha256(p)
                for p in (ROOT / "common/engine.py", ROOT / "experiments/planar/data.py")
            })
        path = args.output_dir / "residual_protocol.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Output contains a different residual architecture or source recipe")
        write_json(path, manifest)
        for task in [args.task] if args.task else TASKS:
            train_endpoints(
                config["training"],
                args.data_root,
                args.output_dir,
                device,
                "eq",
                task,
                seeds,
                model_factory=factory_for(config,task),
            )
            if "readout" in config["architecture"]:
                _,validation,_=training_data(args.data_root,config["training"])
                loader=make_loader(validation,config["training"],device,config["training"]["split_seed"])
                for replicate in seeds:
                    directory=args.output_dir/f"endpoints/eq/task_{task}/seed_{replicate}"
                    payload=torch.load(directory/"best.pt",map_location=device,weights_only=True)
                    restored,_=factory_for(config,task)("eq",config["training"]["width_scale"],config["training"]["group"])
                    restored=restored.to(device)
                    restored.load_state_dict(payload["state_dict"],strict=True)
                    metrics,predictions=evaluate_prototype_source(restored,loader,device)
                    write_json(directory/"all_tasks_validation.json",dict(**metrics,selected_epoch=payload['epoch']))
                    torch.save(predictions,directory/"all_tasks_validation_predictions.pt")


if __name__ == "__main__":
    main()
