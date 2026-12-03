"""Compare saved OpenSplat views. One run shows RGB error; two runs show GT/A/B."""
import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


# A single scale for every pixel in every error panel. Larger errors share the top color.
ERROR_MAX = 0.25


def heatmap(unit_error):
    values = np.rint(255 * np.clip(unit_error / ERROR_MAX, 0, 1)).astype(np.uint8)
    bgr = cv2.applyColorMap(values, cv2.COLORMAP_INFERNO)
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB'))


def view_names(directory):
    return sorted(p.name.removesuffix('_gt.png') for p in directory.glob('*_gt.png'))


def plot(a, b, output):
    names = view_names(a)
    if not names or (b is not None and names != view_names(b)):
        raise ValueError('Expected matching, nonempty sets of evaluation views')
    rows = []
    for name in names:
        gt = read_rgb(a / f'{name}_gt.png')
        render_a = read_rgb(a / f'{name}_render.png')
        if gt.shape != render_a.shape:
            raise ValueError(f'Ground truth and render differ in size for {name}')
        if b is None:
            error = np.abs(render_a.astype(np.float32) - gt).mean(axis=2) / 255
            third = heatmap(error)
        else:
            if not np.array_equal(gt, read_rgb(b / f'{name}_gt.png')):
                raise ValueError(f'Ground truth differs between runs for {name}')
            render_b = read_rgb(b / f'{name}_render.png')
            if render_b.shape != gt.shape:
                raise ValueError(f'B render differs in size for {name}')
            third = Image.fromarray(render_b)
        rows.append((name, [Image.fromarray(gt), Image.fromarray(render_a), third]))

    pad, gap, label_h = 22, 12, 24
    column_w = max(panels[0].width for _, panels in rows)
    row_heights = [panels[0].height + label_h + gap for _, panels in rows]
    width = 2 * pad + 3 * column_w + 2 * gap
    y = pad + 29
    height = y + sum(row_heights) + (68 if b is None else 0) + pad - gap
    canvas = Image.new('RGB', (width, height), '#ffffff')
    draw = ImageDraw.Draw(canvas)
    heading = ImageFont.load_default(size=19)
    caption = ImageFont.load_default(size=14)
    columns = ('Ground truth', 'Render', 'Absolute RGB error') if b is None else (
        'Ground truth', 'A render', 'B render')
    for j, label in enumerate(columns):
        draw.text((pad + j * (column_w + gap), pad), label, font=heading, fill='#15212a')
    for (name, panels), row_h in zip(rows, row_heights):
        draw.text((pad, y), name, font=caption, fill='#455663')
        for j, panel in enumerate(panels):
            canvas.paste(panel, (pad + j * (column_w + gap), y + label_h))
        y += row_h
    if b is None:
        draw.text((pad, y + 2), 'Mean absolute RGB error (input range 0 to 1)',
                  font=caption, fill='#15212a')
        legend_w = min(column_w * 2, width - 2 * pad - 40)
        ramp = np.linspace(0, ERROR_MAX, legend_w)[None, :].repeat(9, axis=0)
        canvas.paste(heatmap(ramp), (pad, y + 26))
        for k in range(6):
            x = pad + round(k * (legend_w - 1) / 5)
            label = f'{k * ERROR_MAX / 5:.2f}' + ('+' if k == 5 else '')
            draw.line((x, y + 35, x, y + 39), fill='#455663')
            draw.text((x, y + 40), label, font=caption, fill='#455663', anchor='ma')
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a', type=Path, required=True, help='Directory with saved GT and renders')
    parser.add_argument('--b', type=Path, help='Optional second run on the same views')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plot(args.a, args.b, args.output)
