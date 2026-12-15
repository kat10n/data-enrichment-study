"""Build the balanced, 3,000 + 3,000 coursework datasets from local sources."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import cos, radians, sin
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
SEED = 42
SPLITS = ('train', 'val', 'test')
AUGMENTATIONS = ('mirror_crop', 'rotate', 'exposure', 'noise_blur')
PHOTO_BATCHES = (
    'batch_400', 'batch_200_fresh', 'batch_400_fresh', 'batch_400_text_to_image',
    'batch_600_text_to_image', 'batch_1000_text_to_image',
)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_jsonl(path):
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def write_jsonl(path, rows):
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def boxes_by_image(coco):
    by_image = defaultdict(list)
    for annotation in coco['annotations']:
        by_image[annotation['image_id']].append(annotation['bbox'])
    return by_image


def balanced_sample(rows, count, label, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[label(row)].append(row)
    if set(groups) != {0, 1} or min(map(len, groups.values())) < count // 2 or count % 2:
        sizes = {key: len(group) for key, group in groups.items()}
        raise ValueError(f'Cannot sample {count} balanced records: {sizes}')
    sample = [row for key in (0, 1) for row in rng.sample(groups[key], count // 2)]
    rng.shuffle(sample)
    return sample


def build_text(output, seed):
    import pyarrow.parquet as pq

    from train_telegram import check_inputs

    all_base = pq.read_table(
        DATA / 'processed/telegram.parquet',
        columns=['sample_id', 'text', 'label', 'template_group', 'split'],
    ).to_pylist()
    all_manual = read_jsonl(DATA / 'real/final/texts.jsonl')
    manual = [dict(row, label=row['label_id']) for row in all_manual
              if row['source_type'] != 'translated_external_sms']
    generated = [
        row for row in read_jsonl(DATA / 'synthetic/telegram/batch_200_general/messages.jsonl')
        if row.get('is_synthetic') and row['method'] == 'text_generation'
        and not row.get('parent_id') and row['split'] == 'train'
    ]
    rng = Random(seed)
    splits = {
        name: balanced_sample((row for row in all_base if row['split'] == name),
                              count, lambda row: row['label'], rng)
        for name, count in zip(SPLITS, (2100, 450, 450), strict=True)
    }
    synthetic = balanced_sample(generated, 3000, lambda row: row['label'], rng)
    check_inputs(splits, manual, synthetic)
    output.mkdir()
    write_jsonl(output / 'base.jsonl', (row for name in SPLITS for row in splits[name]))
    write_jsonl(output / 'manual.jsonl', manual)
    write_jsonl(output / 'synthetic.jsonl', synthetic)
    return {
        'original_pool': len(all_base),
        'base': {name: len(rows) for name, rows in splits.items()},
        'synthetic': dict(Counter(row['label_name'] for row in synthetic)),
        'manual': dict(Counter(row['label_id'] for row in manual)),
        'excluded_translated': len(all_manual) - len(manual),
    }


def crop_boxes(boxes, crop):
    left, top, right, bottom = crop
    clipped = []
    for x, y, w, h in boxes:
        a, b = max(x, left), max(y, top)
        c, d = min(x + w, right), min(y + h, bottom)
        if (c - a) < 2 or (d - b) < 2 or (c - a) * (d - b) < 0.72 * w * h:
            return None
        clipped.append((a - left, b - top, c - a, d - b))
    return clipped


def rotate_boxes(boxes, size, angle):
    cx, cy = (length / 2 for length in size)
    c, s = cos(radians(angle)), sin(radians(angle))
    transformed = []
    for x, y, w, h in boxes:
        corners = [(cx + c * (a - cx) + s * (b - cy),
                    cy - s * (a - cx) + c * (b - cy))
                   for a in (x, x + w) for b in (y, y + h)]
        xs, ys = zip(*corners)
        transformed.append((min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)))
    return transformed


def augment(image, boxes, method, seed):
    """Apply one pixel-space transform and keep boxes in the output frame."""
    rng = Random(seed)
    width, height = image.size
    params = {'requested_method': method, 'seed': seed}
    if method == 'mirror_crop':
        image = ImageOps.mirror(image)
        boxes = [(width - x - w, y, w, h) for x, y, w, h in boxes]
        crop = (round(width * rng.uniform(0.02, 0.08)),
                round(height * rng.uniform(0.02, 0.08)),
                width - round(width * rng.uniform(0.02, 0.08)),
                height - round(height * rng.uniform(0.02, 0.08)))
        updated = crop_boxes(boxes, crop)
        if updated is not None:
            image, boxes = image.crop(crop), updated
            params['crop_xyxy'] = crop
        params['horizontal_flip'] = True
    elif method == 'rotate':
        angle = rng.choice((-1, 1)) * rng.uniform(2.5, 5)
        # The inset removes the corners exposed by rotating the frame.
        inset = round(max(width, height) * abs(sin(radians(angle))) / 2) + 2
        crop = (inset, inset, width - inset, height - inset)
        updated = crop_boxes(rotate_boxes(boxes, image.size, angle), crop)
        if updated is not None:
            image = image.rotate(angle, resample=Image.Resampling.BILINEAR).crop(crop)
            boxes = updated
            params.update(angle_degrees=angle, crop_xyxy=crop)
        else:
            # Preserve all annotated animals when rotation would clip a box.
            method = 'exposure'
    if method == 'exposure':
        brightness = rng.uniform(0.67, 0.9)
        contrast = rng.uniform(0.83, 1.12)
        saturation = rng.uniform(0.76, 1.0)
        image = ImageEnhance.Brightness(image).enhance(brightness)
        image = ImageEnhance.Contrast(image).enhance(contrast)
        image = ImageEnhance.Color(image).enhance(saturation)
        params.update(brightness=brightness, contrast=contrast, saturation=saturation)
    elif method == 'noise_blur':
        sigma, blur = rng.uniform(2.5, 5.5), rng.uniform(0.35, 0.85)
        image = image.filter(ImageFilter.GaussianBlur(blur))
        pixels = np.asarray(image, dtype=np.float32)
        noise = np.random.default_rng(seed).normal(0, sigma, (*pixels.shape[:2], 1)).astype(np.float32)
        image = Image.fromarray(np.clip(pixels + noise, 0, 255).astype(np.uint8))
        params.update(blur_radius=blur, noise_sigma=sigma)
    return image, boxes, dict(params, applied_method=method)


def generated_photos():
    hashes = set()
    for name in PHOTO_BATCHES:
        batch = DATA / 'synthetic/caltech' / name
        coco = read_json(batch / 'annotations.coco.json')
        sources = {row['file_name']: row for row in read_jsonl(batch / 'sources.jsonl')}
        box_lookup = boxes_by_image(coco)
        for image in coco['images']:
            relative = image['file_name']
            row = sources[relative]
            if row['method'] != 'text_to_image' or row.get('parent_id'):
                continue
            path = batch / relative
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if row.get('sha256') and digest != row['sha256']:
                raise ValueError(f'Checksum changed for {path}')
            if digest not in hashes:
                hashes.add(digest)
                yield image, path, box_lookup[image['id']], row, digest


def replace_duplicate(train, source_root):
    """Keep the order, camera, class and box count used to sample augmentations."""
    change = read_json(ROOT / 'results/caltech_replacement.json')
    old, kept, image = change['previous_id'], change['retained_id'], change['image']
    records = {im['id']: im for im in train['images']}
    original = records[old]
    if original['location'] != image['location'] or image['id'] in records:
        raise ValueError('Invalid replacement for Caltech v2')
    if (source_root / original['file_name']).read_bytes() != (source_root / records[kept]['file_name']).read_bytes():
        raise ValueError('The original pair is not a duplicate')
    path = source_root / image['file_name']
    if not path.exists():
        raise FileNotFoundError(f"Download {change['source_url']} to {path}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != change['sha256']:
        raise ValueError('Replacement checksum mismatch')
    annotation, = [a for a in train['annotations'] if a['image_id'] == old]
    bbox = change['bbox']
    annotation.update(image_id=image['id'], bbox=bbox, area=bbox[2] * bbox[3])
    train['images'][train['images'].index(original)] = image


def build_photos(output, seed, unique=False):
    output.mkdir()
    source_root = DATA / 'images/caltech'
    base = {split: read_json(DATA / f'processed/caltech_{split}.json') for split in SPLITS}
    if unique:
        replace_duplicate(base['train'], source_root)
    rng = Random(seed)
    for split in SPLITS:
        data = base[split]
        lookup = boxes_by_image(data)
        if split != 'train':
            original_cameras = {im['location'] for im in data['images']}
            data['images'] = balanced_sample(data['images'], 500,
                                             lambda im: bool(lookup[im['id']]), rng)
            assert {im['location'] for im in data['images']} == original_cameras
            kept = {im['id'] for im in data['images']}
            data['annotations'] = [a for a in data['annotations'] if a['image_id'] in kept]
        write_json(output / f'{split}.coco.json', data)

    if unique:
        hashes = {hashlib.sha256((source_root / im['file_name']).read_bytes()).digest()
                  for part in base.values() for im in part['images']}
        if len(hashes) != 3000:
            raise ValueError('Expected 3,000 unique source images')
    train = base['train']
    lookup = boxes_by_image(train)
    synthetic_dir = output / 'synthetic'
    images_dir = synthetic_dir / 'images'
    images_dir.mkdir(parents=True)
    coco = {'images': [], 'annotations': [], 'categories': [{'id': 1, 'name': 'animal'}]}
    provenance = []
    seen = set()

    def add(name, size, boxes, row, digest):
        ident = len(coco['images']) + 1
        width, height = size
        if digest in seen:
            raise ValueError(f'Duplicate synthetic frame {name}')
        seen.add(digest)
        relative = f'images/{name}'
        coco['images'].append({'id': ident, 'file_name': relative, 'width': width, 'height': height,
                               'status': 'animal' if boxes else 'empty'})
        for x, y, w, h in boxes:
            if not (0 <= x < width and 0 <= y < height and 0 < w <= width - x + 1e-3
                    and 0 < h <= height - y + 1e-3):
                raise ValueError(f'Invalid box in synthetic frame {name}: {(x, y, w, h)}')
            coco['annotations'].append({
                'id': len(coco['annotations']) + 1, 'image_id': ident, 'category_id': 1,
                'bbox': [x, y, w, h], 'area': w * h, 'iscrowd': 0,
            })
        provenance.append(dict(row, file_name=relative, sha256=digest,
                               label='animal' if boxes else 'empty', box_count=len(boxes), split='train'))

    generated = balanced_sample(list(generated_photos()), 2700, lambda record: bool(record[2]), rng)
    for i, (im, path, boxes, source, digest) in enumerate(generated, 1):
        name = f'GEN_{i:04d}.jpg'
        (images_dir / name).symlink_to(path)
        add(name, (im['width'], im['height']), boxes,
            dict(source, source_file=str(path.relative_to(ROOT))), digest)

    parents = balanced_sample(train['images'], 300, lambda im: bool(lookup[im['id']]), rng)
    for i, im in enumerate(parents, 1):
        parent = im['id']
        boxes = lookup[parent]
        method = AUGMENTATIONS[(i - 1) % len(AUGMENTATIONS)]
        image_seed = rng.randrange(2**32)
        with Image.open(source_root / im['file_name']) as source:
            if source.size != (im['width'], im['height']):
                raise ValueError(f'COCO disagrees with dimensions of source {parent}')
            image = source.convert('RGB')
            image.thumbnail((960, 720), Image.Resampling.LANCZOS)
            sx, sy = image.width / source.width, image.height / source.height
        scaled = [(x * sx, y * sy, w * sx, h * sy) for x, y, w, h in boxes]
        image, updated, params = augment(image, scaled, method, image_seed)
        name = f'AUG_{i:04d}.jpg'
        path = images_dir / name
        image.save(path, quality=91, optimize=True)
        add(name, image.size, updated, {
            'method': 'code_augmentation', 'parent_id': parent, 'parameters': params,
        }, hashlib.sha256(path.read_bytes()).hexdigest())

    write_json(synthetic_dir / 'annotations.coco.json', coco)
    write_jsonl(synthetic_dir / 'sources.jsonl', provenance)
    return {
        'base': {split: len(data['images']) for split, data in base.items()},
        'synthetic': {method: dict(Counter(row['label'] for row in provenance if row['method'] == method))
                      for method in ('text_to_image', 'code_augmentation')},
        'augmentation_methods': dict(Counter(row['parameters']['applied_method']
                                             for row in provenance if row['method'] == 'code_augmentation')),
        'synthetic_boxes': len(coco['annotations']),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/study_data_3000')
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--unique-photos', action='store_true', help='Use the corrected Caltech v2 train split')
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f'Output already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / 'study'
        stage.mkdir()
        stats = {'seed': args.seed, 'photos': build_photos(stage / 'photos', args.seed, args.unique_photos),
                 'texts': build_text(stage / 'texts', args.seed)}
        if args.unique_photos:
            stats['version'] = 2
            stats['photos']['replacement'] = read_json(ROOT / 'results/caltech_replacement.json')
        write_json(stage / 'summary.json', stats)
        stage.rename(output)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
