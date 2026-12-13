"""Render first-batch clean/PGD10 output comparisons from the validation run."""
import csv
from pathlib import Path
import sys

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'outputs/diffpure/research_observation_constraints/2026-12-13/validation_413'
DEST = ROOT / 'docs/research/sar_structure/figures/observation_constraints_20261213'
GROUPS = ('ordinary', 'final_minimum', 'each_step_minimum', 'each_step_copy')
TITLES = ('Input', 'Ordinary', 'Final minimum', 'Each step minimum', 'Each step copy')


def as_rgb(tensor):
    array = tensor.squeeze().clamp(0, 1).mul(255).byte().numpy()
    return Image.fromarray(array, 'L').convert('RGB').resize((256, 256), Image.Resampling.NEAREST)


def error_map(prediction, clean):
    delta = (prediction-clean).abs().squeeze().clamp(0, .20).div(.20).numpy()
    import numpy as np
    # Fixed 0 to 0.20 image-difference scale; blue is low, yellow/red is high.
    colors = np.stack((np.clip(2*delta, 0, 1), np.clip(2-2*delta, 0, 1),
                       np.clip(1-2*delta, 0, 1)), axis=-1)
    return Image.fromarray((colors*255).astype('uint8')).resize((256, 256), Image.Resampling.NEAREST)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    examples = {}
    for case in ('clean', 'pgd10'):
        for group in GROUPS:
            path = RUN / f'examples_120_{case}_{group}.pt'
            examples[(case, group)] = torch.load(path, map_location='cpu', weights_only=True)
    ids = examples[('clean', 'ordinary')]['ids']
    sid = ids[0]
    clean = examples[('clean', 'ordinary')]['clean'][0]
    adversarial = examples[('pgd10', 'ordinary')]['observed'][0]
    inputs = {'clean': clean, 'pgd10': adversarial}
    by_group = {'ordinary': examples[('clean', 'ordinary')]['output'][0]}
    for group in GROUPS[1:]:
        by_group[group] = examples[('clean', group)]['output'][0]
    adv_by_group = {'ordinary': examples[('pgd10', 'ordinary')]['output'][0]}
    for group in GROUPS[1:]:
        adv_by_group[group] = examples[('pgd10', group)]['output'][0]

    width, label_w, title_h, image_h = 5*256, 190, 42, 256
    height = title_h + 4*(image_h+36) + 50
    canvas = Image.new('RGB', (label_w+width, height), 'white')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    for i, title in enumerate(TITLES):
        draw.text((label_w+i*256+8, 12), title, fill='black', font=font)
    columns = [None, 'ordinary', *GROUPS[1:]]
    row_y = title_h
    for case, label, outputs in (('clean', 'Clean input', by_group), ('pgd10', 'PGD10 input', adv_by_group)):
        draw.text((10, row_y+5), label, fill='black', font=font)
        target = clean
        for col, group in enumerate(columns):
            image = inputs[case] if group is None else outputs[group]
            canvas.paste(as_rgb(image), (label_w+col*256, row_y))
            err = error_map(image, target)
            canvas.paste(err, (label_w+col*256, row_y+image_h+24))
        draw.text((10, row_y+image_h+30), 'Absolute error\nvs clean', fill='black', font=font)
        row_y += 2*(image_h+24)
    draw.text((10, height-17), f'{sid}   Noise level 120   DDIM 30 calls   Absolute-error scale 0–0.20',
              fill='black', font=font)
    path = DEST / 'example_2S1_noise120.png'
    canvas.save(path)

    with (RUN/'validation_screening.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    subset = [r for r in rows if r['sample_id'] == sid and r['noise_level'] == '120'
              and r['seed'] == '20261114' and r['input'] == 'pgd10']
    print('figure', path, 'sample', sid)
    for row in subset:
        print(row['group'], 'prediction', row['prediction'], 'correct', row['correct'],
              'MSE(clean)', row['mse_to_clean'], 'flip_count', row['flip_count'])


if __name__ == '__main__':
    main()
