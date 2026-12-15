"""Assemble four Caltech comparisons and train a YOLO26n detector from scratch."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from math import ceil
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
VARIANTS = ('base', 'base_manual', 'base_synthetic', 'base_both', 'base_synthetic_matched_volume')


@dataclass(frozen=True)
class Frame:
    id: str
    path: Path
    labels: tuple[str, ...]
    camera: str | None = None
    parent: str | None = None


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def read_frames(coco, image_root, prefix='', parents=None):
    data = json.loads(coco.read_text(encoding='utf-8'))
    images = {row['id']: row for row in data['images']}
    if len(images) != len(data['images']):
        raise ValueError(f'Duplicate COCO image ID: {coco}')
    categories = {row['id'] for row in data['categories'] if row['name'] == 'animal'}
    labels = defaultdict(list)
    for box in data['annotations']:
        image = images[box['image_id']]
        width, height = image['width'], image['height']
        x, y, w, h = box['bbox']
        if box['category_id'] not in categories or not (
            0 <= x < width and 0 <= y < height and w > 0 and h > 0
            and x + w <= width + 1e-3 and y + h <= height + 1e-3
        ):
            raise ValueError(f'Invalid box in {coco}: {box}')
        labels[image['id']].append(
            f'0 {(x+w/2)/width:.9f} {(y+h/2)/height:.9f} {w/width:.9f} {h/height:.9f}',
        )
    frames = []
    for image in images.values():
        relative = image['file_name']
        path = image_root / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        id = prefix + Path(relative).stem
        frames.append(Frame(
            id, path, tuple(labels[image['id']]), image.get('location'),
            (parents or {}).get(relative),
        ))
    return frames


def load_datasets(study_data=None):
    splits = {name: DATA / f'processed/caltech_{name}.json' for name in ('train', 'val', 'test')}
    synthetic_batches = sorted((DATA / 'synthetic/caltech').glob('batch_*'))
    if study_data is not None:
        splits = {name: study_data / 'photos' / f'{name}.coco.json' for name in splits}
        synthetic_batches = [study_data / 'photos/synthetic']
    base = {
        name: read_frames(path, DATA / 'images/caltech') for name, path in splits.items()
    }
    cameras = [{frame.camera for frame in frames} for frames in base.values()]
    if None in set.union(*cameras) or sum(map(len, cameras)) != len(set.union(*cameras)):
        raise ValueError('Base splits must have distinct camera groups')
    manual_dir = DATA / 'real/final/photos'
    manual = read_frames(manual_dir / 'annotations.coco.json', manual_dir, 'manual_')
    synthetic = []
    for batch in synthetic_batches:
        if not batch.is_dir():
            continue
        reviewed = batch / 'reviewed_train.coco.json'
        coco = reviewed if reviewed.is_file() else batch / 'annotations.coco.json'
        if not coco.is_file():
            continue
        parents = {}
        with (batch / 'sources.jsonl').open(encoding='utf-8') as sources:
            for line in sources:
                row = json.loads(line)
                if row.get('parent_id'):
                    parents[row['file_name']] = row['parent_id']
        synthetic.extend(read_frames(coco, batch, f'{batch.name}_', parents))
    train_ids = {f.id for f in base['train']}
    if any(frame.parent and frame.parent not in train_ids for frame in synthetic):
        raise ValueError('An augmented frame has a parent outside base train')
    return base, manual, synthetic


def label_counts(frames):
    return dict(Counter('animal' if frame.labels else 'empty' for frame in frames))


def sample_classes(frames, counts, rng):
    return [
        frame
        for name, size in sorted(counts.items())
        for frame in rng.sample([f for f in frames if bool(f.labels) == (name == 'animal')], size)
    ]


def make_cases(profile, folds, seed, base, manual, synthetic):
    rng = random.Random(seed)
    train, validation, test = (base[name] for name in ('train', 'val', 'test'))
    if profile == 'pilot':
        train = sample_classes(train, {'animal': 80, 'empty': 80}, rng)
        validation = sample_classes(validation, {'animal': 40, 'empty': 40}, rng)
        test = sample_classes(test, {'animal': 40, 'empty': 40}, rng)
        manual = sample_classes(manual, {'animal': 30, 'empty': 30}, rng)
    if folds:
        groups = defaultdict(list)
        for frame in train:
            groups[frame.camera].append(frame)
        if len(groups) < folds:
            raise ValueError('Too few independent cameras for grouped cross-validation')
        partitions = [[] for _ in range(folds)]
        for camera in sorted(groups, key=lambda key: (-len(groups[key]), key)):
            min(partitions, key=len).extend(groups[camera])
        splits = [
            (f'fold_{i:02d}', [f for part in partitions if part is not val for f in part], val)
            for i, val in enumerate(partitions, 1)
        ]
    else:
        splits = [('holdout', train, validation)]
    for name, train, validation in splits:
        ids = {f.id for f in train}
        eligible = [f for f in synthetic if f.parent is None or f.parent in ids]
        if profile == 'pilot':
            eligible = sample_classes(eligible, {'animal': 80, 'empty': 80}, rng)
        control = sample_classes(eligible, label_counts(manual), rng)
        cases = {
            'base': train,
            'base_manual': train + manual,
            'base_synthetic': train + eligible,
            'base_both': train + manual + eligible,
            'base_synthetic_matched_volume': train + control,
        }
        yield name, cases, validation, test


def prepare(output, profile, folds, seed, raster_size, study_data=None):
    base, manual, synthetic = load_datasets(study_data)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary) / 'datasets'
        stage.mkdir()
        (stage / 'images').mkdir()
        (stage / 'labels').mkdir()
        linked = {}
        rasters = []

        def write_list(file, frames):
            paths = []
            for frame in frames:
                name = frame.id + ('.png' if raster_size else frame.path.suffix.lower())
                if frame.id not in linked:
                    destination = stage / 'images' / name
                    if raster_size:
                        rasters.append((frame.path, destination))
                    else:
                        destination.symlink_to(frame.path)
                    label = '\n'.join(frame.labels)
                    (stage / 'labels' / f'{frame.id}.txt').write_text(label + '\n' if label else '')
                    linked[frame.id] = frame.path
                elif linked[frame.id] != frame.path:
                    raise ValueError(f'Conflicting images share ID {frame.id}')
                paths.append(str(output / 'images' / name))
            file.write_text('\n'.join(paths) + '\n', encoding='utf-8')
            return [frame.id for frame in frames]

        manifest = {}
        for fold, variants, validation, test in make_cases(profile, folds, seed, base, manual, synthetic):
            (stage / fold).mkdir()
            validation_ids = write_list(stage / fold / 'val.txt', validation)
            test_ids = write_list(stage / fold / 'test.txt', test)
            manifest[fold] = {'val': validation_ids, 'test': test_ids, 'variants': {}}
            for name, frames in variants.items():
                train_ids = write_list(stage / fold / f'{name}.txt', frames)
                if len(set(train_ids)) != len(train_ids) or set(train_ids) & set(validation_ids + test_ids):
                    raise ValueError(f'Duplicate or evaluation frame found in train: {fold}/{name}')
                config = {
                    'path': str(output), 'train': f'{fold}/{name}.txt',
                    'val': f'{fold}/val.txt', 'test': f'{fold}/test.txt', 'names': {0: 'animal'},
                }
                # JSON is a YAML subset. Ultralytics reads the generated file as YAML.
                save_json(stage / fold / f'{name}.yaml', config)
                manifest[fold]['variants'][name] = {'ids': train_ids, 'by_class': label_counts(frames)}
        save_json(stage / 'manifest.json', manifest)
        if raster_size:
            from PIL import Image

            def rasterize(pair):
                source, destination = pair
                with Image.open(source) as image:
                    image.draft('RGB', (raster_size, raster_size))
                    image = image.convert('RGB')
                    image.thumbnail((raster_size, raster_size), Image.Resampling.BILINEAR)
                    image.save(destination, compress_level=1)

            print(f'Готовлю {len(rasters)} кадров, длинная сторона до {raster_size} px', flush=True)
            with ThreadPoolExecutor(max_workers=4) as pool:
                for _ in pool.map(rasterize, rasters):
                    pass
        stage.rename(output)


def train(output, folds, variants, epochs, size, batch, device, seed, threads, only_fold=None):
    settings = ROOT / '.cache/course_yolo/settings'
    os.environ.setdefault('YOLO_CONFIG_DIR', str(settings))
    os.environ.setdefault('MPLCONFIGDIR', str(settings / 'matplotlib'))
    os.environ.setdefault('YOLO_OFFLINE', 'true')
    os.environ.setdefault('OMP_NUM_THREADS', str(threads))
    os.environ.setdefault('MKL_NUM_THREADS', str(threads))
    import psutil
    import torch
    from PIL import Image, ImageFilter
    from ultralytics import YOLO, __version__, settings as yolo_settings

    yolo_settings.update({'sync': False})
    torch.set_num_threads(threads)
    manifest = json.loads((output / 'datasets/manifest.json').read_text())
    for fold, split in manifest.items():
        if only_fold and fold != f'fold_{only_fold:02d}':
            continue
        datasets = output / 'datasets'
        source_split = 'val' if folds else 'test'
        blurred = output / 'blur_test' / fold
        if not blurred.is_dir():
            with TemporaryDirectory(dir=output) as temporary:
                stage = Path(temporary) / 'blur_test'
                (stage / 'images').mkdir(parents=True)
                (stage / 'labels').mkdir()
                for line in (datasets / fold / f'{source_split}.txt').read_text().splitlines():
                    origin = Path(line)
                    with Image.open(origin) as image:
                        image = image.convert('RGB')
                        image.thumbnail((size, size), Image.Resampling.BILINEAR)
                        image.filter(ImageFilter.GaussianBlur(radius=1.5)).save(
                            stage / 'images' / f'{origin.stem}.png',
                        )
                    label = datasets / 'labels' / f'{origin.stem}.txt'
                    (stage / 'labels' / label.name).symlink_to(label)
                blurred.parent.mkdir(parents=True, exist_ok=True)
                stage.rename(blurred)
        for variant in variants:
            run = output / 'runs' / fold / variant
            common = {
                'model': 'yolo26n.yaml', 'pretrained': False, 'seed': seed, 'device': device,
                'epochs': epochs, 'image_size': size, 'batch': batch, 'threads': threads,
            }
            meta_path = run / 'run.json'
            if meta_path.is_file():
                done = json.loads(meta_path.read_text())
                if any(done.get(key) != value for key, value in common.items()):
                    raise ValueError(f'Training settings changed for {run}; use a new output directory')
                # A re-evaluated final checkpoint has no new per-epoch validation history.
                reused = folds and done.get('reused_train') and (run / 'weights/last.pt').is_file()
                if (run / 'results.csv').is_file() or reused:
                    print(f'Готовый прогон: {fold}/{variant}', flush=True)
                    continue
            if run.exists():
                raise FileExistsError(f'Incomplete run found at {run}; use a new output directory')
            config = output / 'datasets' / fold / f'{variant}.yaml'
            torch.manual_seed(seed)
            model = YOLO('yolo26n.yaml')
            process = psutil.Process()
            observed_rss = [process.memory_info().rss]
            finished = Event()

            def track_memory():
                while not finished.wait(0.25):
                    observed_rss.append(process.memory_info().rss)

            sampler = Thread(target=track_memory, daemon=True)
            start = perf_counter()
            sampler.start()
            try:
                model.train(
                    data=str(config), pretrained=False, amp=False, seed=seed, deterministic=True,
                    epochs=epochs, imgsz=size, batch=batch, nbs=batch, device=device,
                    workers=0, optimizer='AdamW', lr0=0.001, warmup_epochs=0.0, patience=0,
                    mosaic=0.0, close_mosaic=0, fliplr=0.0, degrees=0.0, translate=0.0, scale=0.0,
                    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0, plots=False,
                    project=str(run.parent), name=variant, exist_ok=False,
                )
            finally:
                finished.set()
                sampler.join()
            fit_seconds = perf_counter() - start
            n_train = len(split['variants'][variant]['ids'])
            result = {
                **common, 'fit_seconds': fit_seconds, 'peak_sampled_rss_mib': max(observed_rss) / 2**20,
                'n_train': n_train, 'batches_per_epoch': ceil(n_train / batch),
                'torch': torch.__version__, 'ultralytics': __version__,
            }
            checkpoint = YOLO(run / 'weights' / ('last.pt' if folds else 'best.pt'))
            distorted_config = json.loads(config.read_text())
            distorted_config[source_split] = str(blurred / 'images')
            distorted_yaml = run / 'blurred.yaml'
            save_json(distorted_yaml, distorted_config)
            for kind, evaluation_yaml in [('clean', config), ('blurred', distorted_yaml)]:
                scores = checkpoint.val(data=str(evaluation_yaml), split=source_split, imgsz=size,
                                        batch=batch, workers=0, device=device, plots=False,
                                        project=str(run), name=kind)
                result[kind] = {'map50': float(scores.box.map50), 'map50_95': float(scores.box.map)}
            result['evaluated_split'] = source_split
            save_json(meta_path, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/caltech_training/pilot')
    parser.add_argument('--profile', choices=('pilot', 'full'), default='pilot')
    parser.add_argument('--folds', type=int, choices=(5, 10))
    parser.add_argument('--only-fold', type=int, help='Run one numbered fold in a separate process')
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=VARIANTS)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--size', type=int, default=160)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--study-data', type=Path,
                        help='Use the splits and synthetic COCO produced by build_study_data.py')
    parser.add_argument('--raster-cache', action='store_true',
                        help='Stage lossless resized copies at --size to avoid repeated decoding')
    args = parser.parse_args()
    if args.only_fold is not None and not 1 <= args.only_fold <= (args.folds or 0):
        parser.error('--only-fold must be between 1 and --folds')
    if (args.folds or args.study_data) and args.profile != 'full':
        parser.error('--folds and --study-data require --profile full')
    if min(args.epochs, args.batch, args.threads) < 1 or args.size < 64 or args.size % 32:
        parser.error('Use positive settings and an image size divisible by 32, at least 64')
    output = args.output.resolve()
    datasets = output / 'datasets'
    spec = {'profile': args.profile, 'folds': args.folds, 'seed': args.seed}
    study_data = args.study_data.resolve() if args.study_data else None
    if study_data:
        if not (study_data / 'photos/synthetic/annotations.coco.json').is_file():
            parser.error('Build the study datasets before training')
        spec['study_data'] = str(study_data)
    raster_size = args.size if args.raster_cache else None
    if raster_size:
        spec['raster_size'] = raster_size
    if not datasets.exists():
        prepare(datasets, args.profile, args.folds, args.seed, raster_size, study_data)
        save_json(output / 'dataset_spec.json', spec)
    elif json.loads((output / 'dataset_spec.json').read_text()) != spec:
        parser.error('Dataset settings changed; choose a new --output directory')
    if not args.prepare_only:
        train(output, args.folds, args.variants, args.epochs, args.size, args.batch,
              args.device, args.seed, args.threads, args.only_fold)


if __name__ == '__main__':
    main()
