from __future__ import annotations

import copy
import csv
import json
import math
from pathlib import Path
import time
import shutil

import numpy as np
from PIL import Image
import torch

from ..artifacts import atomic_json, file_hash, json_hash
from ..config import resolve_path
from ..data import make_dataset, make_loader, dataset_fingerprint
from ..attacks.pgd import mean_logits, pgd_eot
from ..models.classifier import base_classifier_path, load_classifier
from ..training.state import rng_state, restore_rng
from ...methods.factory import make_system


def save_image(x, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor = x.detach().cpu().clamp(0, 1)
    if tensor.ndim != 3 or tensor.shape[0] not in {1, 3}:
        raise ValueError('Saved sample must be CHW grayscale or RGB')
    image = (tensor[0].numpy() if tensor.shape[0] == 1 else tensor.permute(1, 2, 0).numpy())
    image = (image * 255).round().astype(np.uint8)
    Image.fromarray(image).save(path)


@torch.no_grad()
def restoration_predictions(system, observed, clean, repeats):
    logits, loss = 0, 0
    first = None
    for _ in range(repeats):
        restored = system.purify(observed)
        if first is None:
            first = restored
        logits = logits + system.classify(restored)
        loss = loss + (restored - clean).square().flatten(1).mean(dim=1)
    return logits / repeats, (loss / repeats).cpu().tolist(), first


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def restore_completed_artifacts(previous, destination, settings, cases, completed_batches):
    """Retain evidence for skipped batches; never import an unfinished attack shard."""
    copied = 0
    if settings.get('save_adversarial_tensors', False):
        for case in cases:
            for batch in range(completed_batches):
                relative = Path('adversarial') / case['name'] / f'{batch:07d}.pt'
                source = previous / relative
                if not source.is_file():
                    raise ValueError('Completed evaluation batch is missing its adversarial tensor: '+str(source))
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
                copied += 1
    # A retried, incomplete batch overwrites its own sample exports. Completed
    # batches are skipped, so their PNG/raw-xi exports must follow the journals.
    if (previous / 'samples').is_dir():
        shutil.copytree(previous / 'samples', destination / 'samples', dirs_exist_ok=True)
    return copied


def evaluate(config, run, device):
    from .arithmetic import evaluation_arithmetic
    with evaluation_arithmetic(config.get('evaluation',{}).get('arithmetic','default')) as arithmetic:
        run.record('arithmetic',arithmetic)
        return _evaluate(config,run,device)


def _evaluate(config, run, device):
    split = config["evaluation"].get("split", "test")
    data = make_dataset(config, split)
    settings = config["evaluation"]
    linear_source = settings.get("linear_mstar_attack_run")
    if sum(bool(settings.get(k)) for k in ("attack_source_run", "standard_mstar_attack_run", "linear_mstar_attack_run")) > 1:
        raise ValueError("Select a single saved attack source")
    if settings.get("linear_evaluation_ids") and not linear_source:
        raise ValueError("The 1925-sample cohort requires a linear attack archive")
    if linear_source:
        from .mstar_linear_cache import LinearArchive, LinearTransferInputs

        if config["dataset"].get("type") != "mstar" or settings.get("save_adversarial_tensors"):
            raise ValueError("Read linear MSTAR test inputs in place without resaving tensors")
        archive = LinearArchive(linear_source, data)
        if settings.get("linear_evaluation_ids"):
            data = archive.subset(data)
    fingerprint = dataset_fingerprint(data)
    run.record("data", fingerprint)
    system, info = make_system(config, device, data.classes, fingerprint)
    run.record("models", info)
    repeats = int(settings.get("prediction_repeats", 1))
    measure_response = settings.get("measure_response", False)
    measure_reconstruction = settings.get("measure_reconstruction", False)
    if measure_reconstruction and (measure_response or getattr(system, "batch_coupled", False) or repeats < 1):
        raise ValueError("Reconstruction metrics require independent draws and cannot share response mode")
    if measure_response:
        if config["method"] != "diffpure" or data.channels != 1 or repeats < 1:
            raise ValueError("Local response measurement requires grayscale DiffPure and at least one draw")
        from ...research.sar_structure.response import measure_predictions

    cases = config.get("attacks", [])
    names = [case["name"] for case in cases]
    if len(names) != len(set(names)):
        raise ValueError("Attack names must be unique")
    for name in names:
        if not name.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"Unsafe attack name {name}")
    blind = None
    if any(c.get("target", "defence") == "classifier" for c in cases):
        blind, blind_info = load_classifier(base_classifier_path(config), device, data.classes, expected_data=fingerprint,
                                           settings=config.get('base_classifier', config['classifier']))
        run.record("blind_attack_classifier", blind_info)
    saved_inputs = None
    standard_source = settings.get("standard_mstar_attack_run")
    if linear_source:
        if blind is None or getattr(system, "batch_coupled", False):
            raise ValueError("Linear transfer requires an independent classifier and fixed inputs")
        saved_inputs = LinearTransferInputs(archive, data, cases, blind_info)
        run.record("saved_transfer_source", saved_inputs.provenance)
    elif standard_source:
        from .mstar_standard_cache import MstarStandardAttackInputs

        if config["dataset"].get("type") != "mstar" or getattr(system, "batch_coupled", False):
            raise ValueError("Standard MSTAR cache requires independent MSTAR predictions")
        saved_inputs = MstarStandardAttackInputs(standard_source, data, cases, blind_info if blind is not None else {})
        run.record("saved_transfer_source", saved_inputs.provenance)
    elif settings.get('attack_source_run'):
        from .saved_transfer import SavedTransferInputs
        saved_inputs = SavedTransferInputs(settings['attack_source_run'], data, fingerprint, cases,
                                          blind_info if blind is not None else {})
        run.record('saved_transfer_source', saved_inputs.provenance)
    elif any(case.get("cache_group") for case in cases):
        raise ValueError("Cached attack cases need a standard or linear MSTAR attack archive")
    signature_config = copy.deepcopy(config)
    signature_config["evaluation"].pop("resume_from", None)
    signature_config.pop("config_source", None)
    optimization=config.get('sgcif_vae',{}).get('attack_optimization',{})
    cache_validation=None
    if any(optimization.get(k,False) for k in ('encoded_companions','deterministic_vjp')) and optimization.get('validation_report'):
        report_path=resolve_path(optimization['validation_report'])
        cache_validation={'path':str(report_path),'sha256':file_hash(report_path)}
        run.record('attack_cache_validation',cache_validation)
    signature = json_hash({"config": signature_config, "data": fingerprint, "models": info, "code": run.meta["source_sha256"],
                           "saved_transfer": saved_inputs.provenance if saved_inputs else None,
                           'attack_cache_validation':cache_validation})
    run.record("evaluation_signature", signature)
    records: list[dict] = []
    completed_batches = 0
    clean_seconds = 0.0
    attack_seconds = {name: 0.0 for name in names}
    resume_rng = None
    if settings.get("resume_from"):
        previous = resolve_path(settings["resume_from"])
        metadata = json.loads((previous / "metadata.json").read_text(encoding="utf-8"))
        if metadata["artifacts"].get("evaluation_signature") != signature:
            raise ValueError("Evaluation resume requires identical data, weights, code and protocol")
        for key, value in metadata['artifacts'].items():
            if key.startswith('attack_implementation_'):
                run.record(key, value)
        if getattr(system, 'batch_coupled', False) and (previous/'metrics/aa_rows').is_dir():
            shutil.copytree(previous/'metrics/aa_rows', run.path/'metrics/aa_rows', dirs_exist_ok=True)
        if info.get("diffusion", {}).get("untrained"):
            raise ValueError("Cannot resume evaluation with an untrained random model")
        for path in sorted((previous / "metrics/batches").glob("*.pt")):
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if saved["batch"] != completed_batches:
                raise ValueError("Evaluation journal has a gap")
            records.extend(saved["rows"])
            clean_seconds += saved["clean_seconds"]
            for name in names:
                attack_seconds[name] += saved["attack_seconds"][name]
            resume_rng = saved["rng"]
            target = run.path / "metrics/batches" / path.name
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(path.read_bytes())
            completed_batches += 1
        copied = restore_completed_artifacts(previous, run.path, settings, cases, completed_batches)
        run.record("resume", {"path": str(previous), "batches": completed_batches,
                              'adversarial_shards_restored': copied})
    loader_cfg = {"batch_size": settings["batch_size"], "workers": config.get("workers", 0)}
    generator = torch.Generator().manual_seed(int(config["seed"]) + 991)
    loader = make_loader(data, loader_cfg, generator=generator)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for batch_index, (images, labels, ids) in enumerate(loader):
        if batch_index < completed_batches:
            continue
        if resume_rng is not None:
            restore_rng(resume_rng)
            resume_rng = None
        images, labels = images.to(device), labels.to(device)
        synchronize(device)
        started = time.perf_counter()
        if measure_reconstruction:
            clean_logits, clean_mse, _ = restoration_predictions(system, images, images, repeats)
        elif measure_response:
            clean_logits, _, clean_error = measure_predictions(system, images, images, repeats)
        else:
            clean_logits = mean_logits(system, images, repeats)
        synchronize(device)
        batch_clean_time = time.perf_counter() - started
        clean_seconds += batch_clean_time
        clean_predictions = clean_logits.argmax(1)
        rows = [{"sample_id": sid, "label": int(y), "clean_prediction": int(p), "clean_correct": int(p == y), "all_attacks_correct": int(p == y)}
                for sid, y, p in zip(ids, labels.cpu(), clean_predictions.cpu())]
        if measure_reconstruction:
            for row, error in zip(rows, clean_mse):
                row["clean_reconstruction_mse"] = error
        if measure_response:
            for row, error in zip(rows, clean_error.cpu().tolist()):
                row["clean_response_mae"] = error
        if getattr(system, 'batch_coupled', False):
            for i, row in enumerate(rows):
                row.update(cohort_batch=batch_index, cohort_index=i, cohort_size=len(images))
        batch_attack_seconds = {}
        for case in cases:
            target = case.get("target", "defence")
            if target not in {"defence", "classifier"}:
                raise ValueError("attack target must be defence or classifier")
            attack_model = None if saved_inputs else blind if target == "classifier" else system.attack_view(case.get("gradient", "exact"))
            coupled = getattr(system, 'batch_coupled', False)
            fixed_companions = coupled and case.get('algorithm', 'pgd') == 'autoattack'
            resumed_attack_seconds = 0.
            synchronize(device)
            started = time.perf_counter()
            if saved_inputs is not None:
                adversarial = saved_inputs.batch(case['name'], images, labels, ids)
            elif case.get("algorithm", "pgd") == "autoattack":
                if config["method"] not in {'shared','sgcif_vae'} and case.get("version", "rand") != "rand":
                    raise ValueError("Randomized purification requires the randomized AA preset")
                from ..attacks.autoattack import autoattack
                if fixed_companions:
                    from ...methods.sgcif_vae.attacks import fixed_cohort_autoattack
                    attack_fn = fixed_cohort_autoattack
                else:
                    attack_fn = autoattack
                extra = {}
                if fixed_companions:
                    extra = {'optimization': config.get('sgcif_vae', {}).get('attack_optimization', {}),
                             'checkpoint_sha256': info['classifier']['sha256'],
                             'manifest_sha256': fingerprint['manifest_sha256'],
                             'journal_dir': run.path/'metrics/aa_rows'/case['name']/f'{batch_index:07d}',
                             'journal_signature': json_hash({'evaluation': signature, 'batch': batch_index, 'sample_ids': list(ids)}),
                             'progress': lambda done, total, reused: run.log(attack=case['name'], batch=batch_index,
                                                                            completed_targets=done, cohort_size=total, reused_row=reused)}
                adversarial, description = attack_fn(attack_model, images, labels, case, profile=config["profile"],
                    seed=int(config["seed"]) + batch_index*1009, log_path=run.path / "logs" / (case["name"]+".log"), **extra)
                resumed_attack_seconds = float(description.get('resumed_attack_seconds', 0.))
                run.record("attack_implementation_"+case["name"], description)
            elif case.get('algorithm') == 'sgcif_released_pgd':
                if config['method'] != 'sgcif_vae':
                    raise ValueError('Released SGCIF PGD is a method-specific source alignment protocol')
                from ...methods.sgcif_vae.source import modules
                adversarial = modules().pgd.pgd(images, labels, attack_model, eps=float(case['epsilon']),
                                                epochs=int(case['steps']), device=device).detach()
                run.record('attack_implementation_'+case['name'], {
                    'algorithm': 'original_sgcif_vae_pgd', 'batch_semantics': 'joint_batch',
                    'selection': 'original final iterate; random start; CE; step=epsilon/steps'})
            elif case.get("algorithm", "pgd") == "pgd":
                if coupled:
                    from ...methods.sgcif_vae.attacks import joint_pgd
                    adversarial = joint_pgd(attack_model, images, labels, case)
                    run.record('attack_implementation_'+case['name'], {
                        'algorithm': 'joint_batch_pgd', 'batch_semantics': 'joint_batch',
                        'selection': 'coherent full batch; prioritize total errors, then mean loss'})
                else:
                    adversarial = pgd_eot(attack_model, images, labels, case)
            else:
                raise ValueError(f"Unknown attack algorithm {case.get('algorithm')}")
            synchronize(device)
            duration = 0.0 if saved_inputs is not None else time.perf_counter() - started + resumed_attack_seconds
            batch_attack_seconds[case["name"]] = duration
            attack_seconds[case["name"]] += duration
            reconstruction = None
            if measure_reconstruction:
                scores, reconstruction_mse, reconstruction = restoration_predictions(system, adversarial, images, repeats)
                predictions = scores.argmax(1)
                before = (adversarial - images).square().flatten(1).mean(dim=1).cpu().tolist()
                for row, input_mse, error in zip(rows, before, reconstruction_mse):
                    row[case["name"] + "_input_mse"] = input_mse
                    row[case["name"] + "_reconstruction_mse"] = error
            elif fixed_companions:
                from ...methods.sgcif_vae.attacks import fixed_cohort_logits
                predictions = fixed_cohort_logits(system, images, adversarial, repeats).argmax(1)
            elif measure_response:
                scores, before, after = measure_predictions(system, adversarial, images, repeats)
                predictions = scores.argmax(1)
                for row, pre_error, post_error in zip(rows, before.cpu().tolist(), after.cpu().tolist()):
                    row[case["name"] + "_response_mae_before"] = pre_error
                    row[case["name"] + "_response_mae_after"] = post_error
            else:
                predictions = mean_logits(system, adversarial, repeats).argmax(1)
            delta = adversarial - images
            if settings.get("save_adversarial_tensors", False):
                destination = run.path / "adversarial" / case["name"]
                destination.mkdir(parents=True, exist_ok=True)
                torch.save({"sample_ids": list(ids), "images": adversarial.cpu(), "labels": labels.cpu(),
                            "threat": case, "data_fingerprint": fingerprint,
                            "clean_cohort": images.cpu() if coupled else None,
                            "batch_semantics": case.get('batch_semantics', 'independent_examples')}, destination / f"{batch_index:07d}.pt")
            linf = delta.flatten(1).abs().amax(1)
            l2 = delta.flatten(1).norm(dim=1)
            for i, row in enumerate(rows):
                prefix = case["name"]
                correct = int(predictions[i] == labels[i])
                row.update({prefix + "_prediction": int(predictions[i]), prefix + "_correct": correct,
                            prefix + "_linf": float(linf[i]), prefix + "_l2": float(l2[i])})
                row["all_attacks_correct"] &= correct
            remaining = int(settings.get("save_samples", 0)) - len(records)
            if remaining > 0:
                count = min(len(images), remaining)
                with torch.no_grad():
                    if reconstruction is not None:
                        purified = reconstruction[:count]
                    elif fixed_companions:
                        from ...methods.sgcif_vae.attacks import fixed_cohort_purify
                        purified = fixed_cohort_purify(system, images, adversarial, count)
                    else:
                        # Preserve original companions even when exporting fewer images.
                        purified = system.purify(adversarial)[:count] if coupled else system.purify(adversarial[:count])
                if coupled:
                    raw_path = run.path/'samples'/case['name']/f'{batch_index:07d}__raw_xi.pt'
                    raw_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({'sample_ids': list(ids[:count]), 'xi': purified.cpu(),
                                'note': 'Raw original xi. PNG is display-clipped only; logits use raw xi.'}, raw_path)
                for i in range(count):
                    sid = ids[i].replace("/", "__").replace("\\", "__")
                    directory = run.path / "samples" / case["name"]
                    save_image(images[i], directory / f"{sid}__clean.png")
                    save_image(adversarial[i], directory / f"{sid}__adversarial.png")
                    save_image(purified[i], directory / f"{sid}__purified.png")
        records.extend(rows)
        directory = run.path / "metrics/batches"
        directory.mkdir(exist_ok=True)
        path = directory / f"{batch_index:07d}.pt"
        temp = path.with_suffix(".tmp")
        torch.save({"batch": batch_index, "rows": rows, "rng": rng_state(), "clean_seconds": batch_clean_time,
                    "attack_seconds": batch_attack_seconds}, temp)
        temp.replace(path)
        run.log(batch=batch_index, evaluated=len(records), total=len(data), clean_accuracy=sum(r["clean_correct"] for r in records)/len(records))
    if len(records) != len(data):
        raise AssertionError("Incomplete evaluation cannot be finalized")
    if [r["sample_id"] for r in records] != [r["output"] for r in data.records]:
        raise AssertionError("Evaluation sample order differs from manifest")
    with (run.path / "metrics/per_sample.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {"count": len(records), "clean_correct": sum(r["clean_correct"] for r in records),
               "clean_accuracy": sum(r["clean_correct"] for r in records)/len(records),
               "empirical_union_accuracy": sum(r["all_attacks_correct"] for r in records)/len(records),
               "attacks": {name: {"correct": sum(r[name+"_correct"] for r in records),
                                    "accuracy": sum(r[name+"_correct"] for r in records)/len(records),
                                    "attack_seconds": attack_seconds[name]} for name in names},
               "clean_inference_seconds": clean_seconds, "clean_seconds_per_image": clean_seconds/len(records),
               "prediction_repeats": repeats, "purification_nfe_per_draw": info.get("purification_nfe", 0),
               "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
               "profile": config["profile"], "metric_definition": "argmax of mean logits over fresh prediction_repeats; union includes clean and listed attacks",
               "classes": data.classes,
               "batch_semantics": ({'clean': 'ordered manifest cohorts, no shuffle/padding/drop; final cohort may be smaller',
                                    'nominal_batch_size': settings['batch_size'],
                                    'attacks': {c['name']: c['batch_semantics'] for c in cases},
                                    'union_note': 'Empirical union across recorded contexts: joint PGD cohorts and individual AA with fixed clean companions'}
                                   if getattr(system, 'batch_coupled', False) else 'independent_examples'),
               "per_class": {c: {"count": sum(r["label"] == i for r in records),
                                   "clean_correct": sum(r["label"] == i and r["clean_correct"] for r in records)} for i, c in enumerate(data.classes)}}
    if measure_reconstruction:
        keys = ["clean_reconstruction_mse"] + [f"{name}_{stat}" for name in names
                                               for stat in ("input_mse", "reconstruction_mse")]
        summary["reconstruction_mse"] = {key: sum(row[key] for row in records) / len(records) for key in keys}
    if measure_response:
        keys = ["clean_response_mae"] + [f"{name}_response_mae_{stage}" for name in names for stage in ("before", "after")]
        summary["response_mae"] = {key: sum(row[key] for row in records) / len(records) for key in keys}
    atomic_json(run.path / "metrics/summary.json", summary)
    atomic_json(run.path / "metrics/attacks.json", cases)
    run.record("summary", summary)
    return summary
