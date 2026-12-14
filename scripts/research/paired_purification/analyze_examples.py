"""Export paired SGID/DiLCA examples and reproducible sampler traces."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from advpur.common.artifacts import atomic_json
from advpur.common.config import resolve_path
from advpur.common.data import make_dataset, dataset_fingerprint
from advpur.common.evaluation.mstar_standard_cache import MstarStandardAttackInputs
from advpur.common.models.haar import haar_merge, haar_split
from advpur.methods.factory import make_system


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metric_rows(root):
    return {row["sample_id"]: row for row in read_csv(root / "metrics/per_sample.csv")}


def choose_cases(sgid_rows, dilca_rows):
    ids = sorted(set(sgid_rows) & set(dilca_rows))
    choices = []
    for attack in ("pgd_linf8_classifier_transfer", "aa_linf8_classifier_transfer"):
        candidates = []
        for sid in ids:
            row_s, row_d = sgid_rows[sid], dilca_rows[sid]
            if int(row_s["clean_correct"]) != 1:
                continue
            base = float(row_s[attack + "_input_mse"])
            # Misclassified clean scenes can be left almost untouched by AA;
            # exclude such degenerate rows from qualitative rank selection.
            if base < 1e-5:
                continue
            output = (float(row_s[attack + "_reconstruction_mse"]) +
                      float(row_d[attack + "_reconstruction_mse"])) / 2
            candidates.append((output / max(base, 1e-12), sid))
        if not candidates:
            raise RuntimeError(f"No initially correct nontrivial examples for {attack}")
        candidates.sort()
        for index, reason in ((0, "两算法平均恢复误差比例最低"),
                              (len(candidates) // 2, "误差比例中位数"),
                              (len(candidates) - 1, "两算法平均恢复误差比例最高")):
            sid = candidates[index][1]
            if all(item["sample_id"] != sid for item in choices):
                choices.append({"sample_id": sid, "attack": attack, "selection": reason,
                                "mean_output_input_mse_ratio": candidates[index][0]})
    return choices


def trace_sgid(model, observed, keep):
    condition, details, structure = model._condition(observed)
    state = torch.randn_like(condition[:, :1])
    times = torch.linspace(1., model.min_time, model.nfe, device=observed.device)
    snapshots = {"structure": structure.detach(), "input_details": model._bands(observed)[1:]}
    for index, (time, following) in enumerate(zip(times[:-1], times[1:])):
        alpha, sigma = model._coefficients(time)
        beta = model.beta_min + (model.beta_max - model.beta_min) * time
        step = time - following
        noise, _ = model.network(state, time.expand(len(observed)), condition)
        if index in keep:
            low = ((state - sigma * noise) / alpha).clamp(-1, 1)
            snapshots[f"call_{index + 1:02d}"] = (haar_merge(low, *details.split(1, dim=1)) + .5).clamp(0, 1).detach()
        state = state + step * beta * (.5 * state - noise / sigma)
        state = state + (step * beta).sqrt() * torch.randn_like(state)
    time = times[-1]
    alpha, sigma = model._coefficients(time)
    noise, _ = model.network(state, time.expand(len(observed)), condition)
    low = ((state - sigma * noise) / alpha).clamp(-1, 1)
    snapshots[f"call_{model.nfe:02d}"] = (haar_merge(low, *details.split(1, dim=1)) + .5).clamp(0, 1).detach()
    snapshots["restored_details"] = [part.detach() for part in details.split(1, dim=1)]
    return snapshots


def trace_dilca(model, observed, keep):
    state = torch.randn_like(observed)
    times = ([model.num_steps - 1] if model.nfe == 1 else
             torch.linspace(model.num_steps - 1, 0, model.nfe, dtype=torch.float64).round().long().tolist())
    snapshots = {}
    for index, step in enumerate(times):
        steps = torch.full((len(observed),), step, device=observed.device, dtype=torch.long)
        alpha = model.alphas[step]
        noise, _ = model._noise_prediction(state, steps, observed)
        clean = ((state - (1 - alpha).sqrt() * noise) / alpha.sqrt()).clamp(0, 1)
        if index in keep or index == len(times) - 1:
            snapshots[f"step_{step:04d}"] = clean.detach()
        if index == len(times) - 1:
            break
        previous = model.alphas[times[index + 1]]
        if model.sampler == "ddim":
            residual = (state - alpha.sqrt() * clean) / (1 - alpha).sqrt()
            state = previous.sqrt() * clean + (1 - previous).sqrt() * residual
        else:
            beta = 1 - alpha / previous
            mean = previous.sqrt() * beta * clean + (alpha / previous).sqrt() * (1 - previous) * state
            variance = beta * (1 - previous) / (1 - alpha)
            state = mean / (1 - alpha) + variance.sqrt() * torch.randn_like(state)
    return snapshots


def image_tensor(tensor, scale=1.0):
    value = tensor.detach().cpu().float().squeeze().numpy()
    if scale != 1:
        value = np.clip(value * scale, 0, 1)
    return Image.fromarray(np.uint8(np.clip(value, 0, 1) * 255), mode="L").resize((192, 192), Image.Resampling.NEAREST)


def save_grid(path, panels, title, columns):
    tile, label_h, margin = 192, 28, 8
    rows = (len(panels) + columns - 1) // columns
    canvas = Image.new("RGB", (margin + columns * (tile + margin), 34 + rows * (tile + label_h + margin)), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 13)
    draw.text((margin, 8), title[:105], fill="black", font=font)
    for index, (label, image) in enumerate(panels):
        x = margin + (index % columns) * (tile + margin)
        y = 34 + (index // columns) * (tile + label_h + margin)
        draw.text((x, y), label[-24:], fill="black", font=font)
        canvas.paste(image.convert("RGB"), (x, y + label_h))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


@torch.no_grad()
def main(args):
    torch.set_num_threads(4)
    sgid_root, dilca_root = resolve_path(args.sgid_run), resolve_path(args.dilca_run)
    sgid_config = yaml.safe_load((sgid_root / "config.resolved.yaml").read_text(encoding="utf-8"))
    dilca_config = yaml.safe_load((dilca_root / "config.resolved.yaml").read_text(encoding="utf-8"))
    data = make_dataset(sgid_config, "test")
    fingerprint = dataset_fingerprint(data)
    sgid_system, _ = make_system(sgid_config, torch.device(args.device), data.classes, fingerprint)
    dilca_system, _ = make_system(dilca_config, torch.device(args.device), data.classes, fingerprint)
    sgid_rows, dilca_rows = metric_rows(sgid_root), metric_rows(dilca_root)
    cases = choose_cases(sgid_rows, dilca_rows)
    if not cases:
        raise RuntimeError("No common cases found in the completed full-test evaluations")
    out = resolve_path(args.output)
    (out / "tensors").mkdir(parents=True, exist_ok=True)
    attack_inputs = MstarStandardAttackInputs(args.attack_cache, data, sgid_config["attacks"],
                        json.loads((sgid_root / "metadata.json").read_text(encoding="utf-8"))["artifacts"]["blind_attack_classifier"])
    data_index = {record["output"]: index for index, record in enumerate(data.records)}
    images, components, trajectories, metric_records, component_records, selection = [], [], [], [], [], []
    class_names = data.classes
    keep_sgid = {0, 9, 19, 29, 39, 48}
    keep_dilca = {0, 9, 19, 29, 39, 48, 49}
    for case_index, case in enumerate(cases):
        sid, attack = case["sample_id"], case["attack"]
        if sid not in data_index:
            continue
        clean, label, _ = data[data_index[sid]]
        clean_batch = clean.unsqueeze(0).to(args.device)
        adv = attack_inputs.batch(attack, clean_batch.cpu(), torch.tensor([label]), [sid]).to(args.device)
        row_s, row_d = sgid_rows[sid], dilca_rows[sid]
        selection.append({**case, "class": class_names[label], "label": label,
                          "clean_correct": int(row_s["clean_correct"]),
                          "sgid_accuracy_after_purification": int(row_s[attack + "_correct"]),
                          "dilca_accuracy_after_purification": int(row_d[attack + "_correct"])})
        seeds = (20261214 + case_index * 101, 20261214 + case_index * 101)
        torch.manual_seed(seeds[0])
        sgid_trace = trace_sgid(sgid_system.purifier, adv, keep_sgid)
        torch.manual_seed(seeds[1])
        dilca_trace = trace_dilca(dilca_system.purifier, adv, keep_dilca)
        sgid_final = next(value for key, value in reversed(list(sgid_trace.items())) if key.startswith("call_"))
        dilca_final = list(dilca_trace.values())[-1]
        # Verify that tracing preserves the production sampler exactly under the same RNG.
        for method, system, seed, final in (("sgid", sgid_system, seeds[0], sgid_final),
                                           ("dilca", dilca_system, seeds[1], dilca_final)):
            torch.manual_seed(seed)
            actual = system.purify(adv)
            trace_max_error = float((actual - final).abs().max().item())
            torch.testing.assert_close(actual, final, rtol=1e-5, atol=1e-6)
            logits = system.classify(final)
            selection[-1][method + "_diagnostic_prediction"] = int(logits.argmax(1).item())
            selection[-1][method + "_trace_matches_sampler"] = True
            selection[-1][method + "_trace_max_abs_error"] = trace_max_error
        base = f"{sid.replace('/', '__')}__{attack}"
        panels = [("干净参照", image_tensor(clean_batch[0])),
                  ("固定对抗输入", image_tensor(adv[0])),
                  ("SGID 输出", image_tensor(sgid_final[0])),
                  ("DiLCA 输出", image_tensor(dilca_final[0])),
                  ("SGID 绝对误差×4", image_tensor((sgid_final[0] - clean_batch[0]).abs(), 4)),
                  ("DiLCA 绝对误差×4", image_tensor((dilca_final[0] - clean_batch[0]).abs(), 4))]
        case_number = case_index + 1
        images.extend((f"{label} #{case_number}", panel) for label, panel in panels)
        obs_bands, clean_bands, sgid_bands = (sgid_system.purifier._bands(value)
                                              for value in (adv, clean_batch, sgid_final))
        structure = sgid_trace["structure"]
        input_high_error = torch.cat([obs_bands[i] - clean_bands[i] for i in range(1, 4)], dim=1)
        output_high_error = torch.cat([sgid_bands[i] - clean_bands[i] for i in range(1, 4)], dim=1)
        component_panels = [("干净图", image_tensor(clean_batch[0])),
                            ("对抗输入", image_tensor(adv[0])),
                            ("结构引导图", image_tensor(structure[0])),
                            ("输入低频", image_tensor(obs_bands[0][0])),
                            ("输出低频", image_tensor(sgid_bands[0][0])),
                            ("输入高频偏差×4", image_tensor(input_high_error[0].abs().mean(0, keepdim=True), 4)),
                            ("输出高频偏差×4", image_tensor(output_high_error[0].abs().mean(0, keepdim=True), 4))]
        components.extend((f"{name} #{case_number}", image) for name, image in component_panels)
        component_records.append({"sample_id": sid, "attack": attack,
            "sgid_structure_mse_to_clean": float((structure - clean_batch).square().mean()),
            "input_lowband_mse_to_clean": float((obs_bands[0] - clean_bands[0]).square().mean()),
            "output_lowband_mse_to_clean": float((sgid_bands[0] - clean_bands[0]).square().mean()),
            "input_highband_mse_to_clean": float(input_high_error.square().mean()),
            "output_highband_mse_to_clean": float(output_high_error.square().mean())})
        trajectory_panels = [("固定对抗输入", image_tensor(adv[0]))]
        states = [("SGID", sgid_trace, clean_batch, sgid_system), ("DiLCA", dilca_trace, clean_batch, dilca_system)]
        for method, trace, reference, system in states:
            for name, tensor in trace.items():
                if not name.startswith(("call_", "step_")):
                    continue
                output = tensor[0:1]
                logits = system.classify(output)
                pred = int(logits.argmax(1).item())
                confidence = float(logits.softmax(1).max().item())
                mse = float((output - reference).square().mean().item())
                metric_records.append({"sample_id": sid, "class": class_names[label], "attack": attack,
                                       "method": method, "stage": name, "prediction": pred,
                                       "predicted_class": class_names[pred], "confidence": confidence,
                                       "correct": int(pred == label), "mse_to_clean": mse})
                trajectory_panels.append((f"{method} {name}", image_tensor(output[0])))
        trajectories.append((base, trajectory_panels))
        torch.save({"sample_id": sid, "label": label, "attack": attack, "clean": clean_batch.cpu(),
                    "adversarial": adv.cpu(), "sgid_trace": {k: v.cpu() if isinstance(v, torch.Tensor) else [x.cpu() for x in v] if isinstance(v, list) else v for k, v in sgid_trace.items()},
                    "dilca_trace": {k: v.cpu() for k, v in dilca_trace.items()}}, out / "tensors" / f"{base}.pt")
    save_grid(out / "examples_side_by_side.png", images, "行内编号对应 selection.json；固定攻击输入与两种完整版输出；差异图×4", 6)
    save_grid(out / "sgid_frequency_and_structure.png", components,
              "SGID 结构引导与 Haar 低/高频误差（偏差图×4 仅为显示）", 7)
    for index, (base, panels) in enumerate(trajectories, 1):
        save_grid(out / f"sampling_trajectory_{index}.png", panels,
                  f"{base}：SGID 反向调用与 DiLCA DDIM 的 x0 估计", 7)
    with (out / "trajectory_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(metric_records[0]))
        writer.writeheader()
        writer.writerows(metric_records)
    with (out / "sgid_component_metrics.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(component_records[0]))
        writer.writeheader()
        writer.writerows(component_records)
    atomic_json(out / "selection.json", {"selection_rule": "在完整测试逐图结果中，分别按每种固定攻击选取两算法平均重建 MSE/输入 MSE 比例最低、中位数和最高的图；重复 ID 去重。此为定性例图，定量结论仍采用完整测试集。",
                                         "cases": selection, "source_runs": {"sgid": str(sgid_root), "dilca": str(dilca_root)},
                                         "seed_rule": "每个例图按顺序设定固定种子 20261214 + 101 × case_index；两方法各从相同标量 seed 初始化。",
                                         "note": "采样轨迹为可复现诊断重跑；它们独立于 benchmark evaluation 当次的随机采样。"})
    print(f"ANALYSIS_DIR={out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sgid-run", required=True)
    parser.add_argument("--dilca-run", required=True)
    parser.add_argument("--attack-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:1")
    main(parser.parse_args())
