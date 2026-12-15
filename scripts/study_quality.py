"""Reproduce the two joint projections and the Inception FID of the study data."""
import argparse
from pathlib import Path
import json

import numpy as np
from train_caltech import ROOT, load_datasets

DATA = ROOT / 'artifacts/study_data_3000_v2'
OUT = ROOT / 'artifacts/study_quality_v2'
SEED = 42


def project(name, features, groups, labels, ids):
    from sklearn.manifold import TSNE
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import normalize

    # Measure local mixing in the reduced space BEFORE the nonlinear projection.
    groups, labels = np.asarray(groups), np.asarray(labels)
    features = normalize(features)
    mixed = {}
    for label in [0, 1]:
        mask = (labels == label) & (groups != 'manual')
        real = groups[mask] == 'base'
        nn = NearestNeighbors(n_neighbors=10, metric='euclidean', algorithm='brute')
        idx = nn.fit(features[mask]).kneighbors(return_distance=False)
        mixed[str(label)] = {'real_near_synth': float(real[idx[~real]].mean()),
                             'real_share': float(real.mean())}
    coords = TSNE(perplexity=35, max_iter=1000, random_state=SEED,
                  init='pca', learning_rate='auto', n_jobs=2).fit_transform(features)
    assert len(set(ids)) == len(ids) == len(coords) and np.isfinite(coords).all()
    np.savez_compressed(OUT / f'{name}.npz', xy=coords, source=groups, label=labels, ids=ids)
    (OUT / f'{name}.json').write_text(json.dumps(mixed, indent=2))
    print(name, len(ids), mixed, flush=True)


def texts():
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from train_telegram import VECTOR_CONFIG

    rows, groups = [], []
    for group in ['base', 'manual', 'synthetic']:
        for line in (DATA / f'texts/{group}.jsonl').read_text().splitlines():
            row = json.loads(line)
            if group == 'base' and row['split'] != 'train':
                continue
            rows.append(row)
            groups.append(group)
    assert len(rows) == 5223
    # A joint basis for descriptive analysis only. It is never used by a classifier.
    x = TfidfVectorizer(dtype=np.float32, **VECTOR_CONFIG).fit_transform(r['text'] for r in rows)
    z = TruncatedSVD(n_components=50, random_state=SEED).fit_transform(x)
    project('texts', z, groups, [r['label'] for r in rows], [r['sample_id'] for r in rows])


def embeddings(frames):
    from PIL import Image
    import torch
    import torch.nn.functional as F
    from torchvision.transforms.functional import to_tensor
    from pytorch_fid.inception import InceptionV3

    torch.set_num_threads(4)
    model = InceptionV3([3], resize_input=False).eval()
    cache = OUT / 'inception'
    cache.mkdir(exist_ok=True)
    parts = []
    with torch.inference_mode():
        for start in range(0, len(frames), 128):
            chunk = frames[start:start+128]
            file = cache / f'{start:04d}.npz'
            ids = [f.id for f in chunk]
            if not file.exists():
                blocks = []
                for offset in range(0, len(chunk), 8):
                    batch = []
                    for f in chunk[offset:offset+8]:
                        with Image.open(f.path) as im:
                            rgb = to_tensor(im.convert('RGB')).unsqueeze(0)
                        # Same interpolation as pytorch-fid, individually for mixed resolutions.
                        batch.append(F.interpolate(rgb, size=(299, 299), mode='bilinear',
                                                   align_corners=False))
                    blocks.append(model(torch.cat(batch))[0].flatten(1).numpy())
                temp = file.with_suffix('.part.npz')
                np.savez(temp, ids=ids, x=np.concatenate(blocks))
                temp.replace(file)
            with np.load(file) as part:
                assert part['ids'].tolist() == ids, 'Dataset changed. Use a fresh feature cache.'
                parts.append(part['x'])
            print(f'Inception {start+len(chunk)}/{len(frames)}', flush=True)
    return np.concatenate(parts)


def fid(x, y):
    # Symmetric PSD formulation of the FID trace, including singular covariances.
    x, y = x.astype('float64'), y.astype('float64')
    a, b = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    eig, vectors = np.linalg.eigh(a)
    root = (vectors * np.sqrt(eig.clip(min=0))) @ vectors.T
    trace = np.sqrt(np.linalg.eigvalsh(root @ b @ root).clip(min=0)).sum()
    return float(np.sum((x.mean(0)-y.mean(0))**2) + np.trace(a) + np.trace(b) - 2*trace)


def photos():
    base, manual, synthetic = load_datasets(DATA)
    real = base['train'] + base['val'] + base['test']
    frames = real + synthetic + manual
    assert (len(real), len(synthetic), len(manual)) == (3000, 3000, 137)
    x = embeddings(frames)
    assert x.shape == (6137, 2048) and np.isfinite(x).all()
    labels = np.array([int(bool(f.labels)) for f in frames])
    rng = np.random.default_rng(SEED)

    def half(indices):
        return np.concatenate([rng.choice(indices[labels[indices] == k], 750, replace=False)
                               for k in (0, 1)])
    ref = half(np.arange(3000))
    other = np.setdiff1d(np.arange(3000), ref)
    gen = half(np.arange(3000, 6000))
    direct = half(np.array([i for i in range(3000, 6000) if not frames[i].parent]))
    scores = {'fid_3000': fid(x[:3000], x[3000:6000]), 'real_real_1500': fid(x[ref], x[other]),
              'real_synthetic_1500': fid(x[ref], x[gen]), 'real_direct_1500': fid(x[ref], x[direct])}
    print(scores, flush=True)
    (OUT / 'fid.json').write_text(json.dumps(scores, indent=2))
    np.savez(OUT / 'fid_ids.npz', ids=[f.id for f in frames], ref=ref, other=other, gen=gen, direct=direct)


def photo_map():
    from sklearn.decomposition import PCA
    base, manual, synthetic = load_datasets(DATA)
    frames = base['train'] + base['val'] + base['test'] + synthetic + manual
    parts = []
    for start in range(0, len(frames), 128):
        with np.load(OUT / f'inception/{start:04d}.npz') as part:
            assert part['ids'].tolist() == [f.id for f in frames[start:start+128]]
            parts.append(part['x'])
    # Omit the 1,000 holdout images from train-only t-SNE.
    keep = np.r_[0:2000, 3000:6137]
    z = PCA(50, svd_solver='randomized', random_state=SEED).fit_transform(np.concatenate(parts)[keep])
    groups = ['base']*2000 + ['synthetic']*3000 + ['manual']*137
    project('photos', z, groups, [int(bool(frames[i].labels)) for i in keep],
            [frames[i].id for i in keep])


def plot_sources(name):
    """Keep coordinates fixed: only the set of visible points changes."""
    import matplotlib.pyplot as plt
    with np.load(OUT / f'{name}.npz') as saved:
        xy, group = saved['xy'], saved['source']
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 4.2), sharex=True, sharey=True)
    style = [('base', 'Исходные', '#295f8d', 5, .6),
             ('synthetic', 'Синтетика', '#d17832', 5, .48),
             ('manual', 'Ручные', '#087459', 17, .95)]
    for i, axis in enumerate(axes):
        for key, title, color, size, alpha in style[:3 if i else 1]:
            mask = group == key
            axis.scatter(*xy[mask].T, c=color, s=size, linewidths=0, alpha=alpha,
                         label=f'{title} · {mask.sum()}')
        axis.set_title(('До обогащения', 'После обогащения')[i], fontsize=12)
        axis.set_axis_off()
        axis.set_aspect('equal', adjustable='box')
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, markerscale=2)
    fig.subplots_adjust(bottom=.13, top=.9, wspace=.04, left=.01, right=.99)
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['texts', 'photos', 'photo_map'])
    OUT.mkdir(parents=True, exist_ok=True)
    globals()[parser.parse_args().step]()
