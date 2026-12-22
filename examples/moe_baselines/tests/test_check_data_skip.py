"""CPU 테스트: tools/check_data_skip.py — 사전학습 뒤 구간(--train-data-skip-samples)이 겹치지 않는지 캐시로 확인.

합성 캐시: helpers.cpp build_blending_indices 와 같은 greedy 로 blend 를 만든다(작은 크기). 성분 GPTDataset 인덱스는
요청 크기와 무관한 한 epoch 배열(같은 seed)을 그대로 둔다.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import check_data_skip as cds  # noqa: E402

PREFIX = '/opt/dlami/nvme/x/sim/'


def _greedy(weights, size):
    """helpers.cpp build_blending_indices (same loop)."""
    cur = np.zeros(len(weights), np.int64)
    di = np.zeros(size, np.int16)
    ds = np.zeros(size, np.int64)
    for s in range(size):
        sd = max(float(s), 1.0)
        err = np.asarray(weights) * sd - cur
        k = int(np.argmax(err))  # first max, like the strict '>' loop
        di[s], ds[s] = k, cur[k]
        cur[k] += 1
    return di, ds


def _write(cache, h, cls, desc, arrays):
    with open(os.path.join(cache, f'{h}-{cls}-train-description.txt'), 'w') as f:
        json.dump(desc, f)
    for name, a in arrays.items():
        np.save(os.path.join(cache, f'{h}-{cls}-train-{name}.npy'), a)


def _blend(cache, h, weights, size, comp_samples, shuffle_seed=1, perturb=False):
    comps = []
    for i, n in enumerate(comp_samples):
        desc = dict(dataset_path=f'{PREFIX}c{i:04d}/data', num_samples=n, random_seed=1,
                    sequence_length=8192)
        rs = np.random.RandomState(shuffle_seed + i)
        arrays = dict(document_index=rs.permutation(7).astype(np.int32),
                      sample_index=np.arange(101 * 2, dtype=np.int32).reshape(101, 2),
                      shuffle_index=rs.permutation(100).astype(np.uint32))
        if perturb and i == 0:
            arrays['shuffle_index'] = arrays['shuffle_index'][::-1].copy()
        _write(cache, f'g{h}{i}', 'GPTDataset', desc, arrays)
        comps.append(desc)
    di, ds = _greedy(weights, size)
    _write(cache, h, 'BlendedDataset', dict(datasets=comps, weights=weights, size=size),
           dict(dataset_index=di, dataset_sample_index=ds))


W = [0.2, 0.5, 0.3]


def test_pass(tmp_path):
    c = str(tmp_path)
    _blend(c, 'pre', W, 120, [30, 70, 40])
    assert cds.check(c, 100, 100, 30, PREFIX) == 2  # fine-tune blend not built yet
    _blend(c, 'ft', W, 135, [33, 75, 45])
    assert cds.check(c, 100, 100, 30, PREFIX) == 0


def test_overlap_when_skip_too_small(tmp_path):
    c = str(tmp_path)
    _blend(c, 'pre', W, 120, [30, 70, 40])
    _blend(c, 'ft', W, 135, [33, 75, 45])
    assert cds.check(c, 100, 50, 30, PREFIX) == 1


def test_component_order_changed(tmp_path):
    c = str(tmp_path)
    _blend(c, 'pre', W, 120, [30, 70, 40])
    _blend(c, 'ft', W, 135, [33, 75, 45], perturb=True)
    assert cds.check(c, 100, 100, 30, PREFIX) == 1


def test_blend_prefix_changed(tmp_path):
    c = str(tmp_path)
    _blend(c, 'pre', W, 120, [30, 70, 40])
    _blend(c, 'ft', W, 135, [33, 75, 45])
    p = os.path.join(c, 'ft-BlendedDataset-train-dataset_index.npy')
    a = np.load(p)
    j = next(j for j in range(4, 100) if a[j] != a[3])
    a[[3, j]] = a[[j, 3]]
    np.save(p, a)
    assert cds.check(c, 100, 100, 30, PREFIX) == 1
