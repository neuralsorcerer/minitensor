# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""``cosine_embedding_loss``'s terms, their sum and mean, and the cosine's
gradients -- through ``cosine_similarity`` and through the loss, whose mean
divides the incoming gradient by the count of pairs -- are each the float
nearest the exact value. Formed in float64 and rounded, half the float64
terms and slopes were an ulp off, and a total of rounded terms a third of the
time.

The references are 80-digit decimals: the norms' roots and the quotients,
far past where either dtype rounds.
"""

from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest

import minitensor as mt
from minitensor import functional as F

PREC = 80
DTYPES = ["float32", "float64"]
EPS = 1e-8


def _nearest(value, dtype):
    exact = Fraction(value)
    if dtype == "float64":
        return float(exact)
    a = np.float32(float(exact))
    toward = np.float32(np.inf) if exact > Fraction(float(a)) else np.float32(-np.inf)
    b = np.nextafter(a, toward)
    ea, eb = abs(exact - Fraction(float(a))), abs(exact - Fraction(float(b)))
    if ea != eb:
        return float(a if ea < eb else b)
    return float(a if int(a.view(np.uint32)) % 2 == 0 else b)


def _floor(dtype, eps=EPS):
    return Decimal(float(np.dtype(dtype).type(eps)))


def _pair(x, y, dtype, eps=EPS):
    """The cosine of two rows, its floored lengths, and its slopes in each."""
    x = [Decimal(float(v)) for v in x]
    y = [Decimal(float(v)) for v in y]
    dot = sum(p * q for p, q in zip(x, y))
    sa, sb = sum(p * p for p in x), sum(q * q for q in y)
    floor = _floor(dtype, eps)
    la, lb = max(sa.sqrt(), floor), max(sb.sqrt(), floor)
    cos = dot / (la * lb)
    da = [
        (q - (dot / sa) * p if sa.sqrt() > floor else q) / (la * lb)
        for p, q in zip(x, y)
    ]
    db = [
        (p - (dot / sb) * q if sb.sqrt() > floor else p) / (la * lb)
        for p, q in zip(x, y)
    ]
    return cos, da, db


def _batch(rng, dtype, rows=12, width=7):
    a = rng.standard_normal((rows, width))
    spread = rng.choice([1e-9, 1e-5, 1e-2, 0.5, 2.0], (rows, 1))
    b = a * rng.uniform(0.5, 2.0, (rows, 1)) + spread * rng.standard_normal(
        (rows, width)
    )
    t = rng.choice([1.0, -1.0], rows)
    return a.astype(dtype), b.astype(dtype), t.astype(dtype)


def _check(name, got, want):
    bad = [(i, g, w) for i, (g, w) in enumerate(zip(got, want)) if g != w]
    assert not bad, f"{name}: {len(bad)} of {len(got)} off, first {bad[:3]}"


def _terms(a, b, t, margin, dtype):
    terms, weights, slopes = [], [], []
    for x, y, target in zip(a, b, t):
        cos, da, db = _pair(x, y, dtype)
        if target == 1:
            terms.append(1 - cos)
            weights.append(Decimal(-1))
        else:
            over = cos - Decimal(margin)
            terms.append(max(Decimal(0), over))
            weights.append(Decimal(1) if over > 0 else Decimal(0))
        slopes.append((da, db))
    return terms, weights, slopes


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("margin", [0.0, 0.3, -0.4])
def test_terms_and_totals_are_the_nearest_floats(dtype, margin):
    rng = np.random.default_rng(31)
    for trial in range(6):
        a, b, t = _batch(rng, dtype)
        x1, x2 = mt.tensor(a.tolist(), dtype=dtype), mt.tensor(b.tolist(), dtype=dtype)
        target = mt.tensor(t.tolist(), dtype=dtype)
        with localcontext() as context:
            context.prec = PREC
            terms, _, _ = _terms(a, b, t, margin, dtype)
            got = F.cosine_embedding_loss(x1, x2, target, margin, "none").tolist()
            _check("terms", got, [_nearest(v, dtype) for v in terms])
            total = sum(terms)
            got = F.cosine_embedding_loss(x1, x2, target, margin, "sum").tolist()
            assert got == _nearest(total, dtype)
            got = F.cosine_embedding_loss(x1, x2, target, margin, "mean").tolist()
            assert got == _nearest(total / len(terms), dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("reduction", ["none", "sum", "mean"])
def test_loss_gradients_are_the_nearest_floats(dtype, reduction):
    rng = np.random.default_rng(37)
    margin = 0.2
    for trial in range(4):
        a, b, t = _batch(rng, dtype)
        x1 = mt.tensor(a.tolist(), dtype=dtype, requires_grad=True)
        x2 = mt.tensor(b.tolist(), dtype=dtype, requires_grad=True)
        target = mt.tensor(t.tolist(), dtype=dtype)
        loss = F.cosine_embedding_loss(x1, x2, target, margin, reduction)
        if reduction == "none":
            g = rng.uniform(-2.0, 2.0, len(a)).astype(dtype)
            loss.backward(mt.tensor(g.tolist(), dtype=dtype))
        else:
            g = np.array([1.7], dtype=dtype)
            loss.backward(mt.tensor(float(g[0]), dtype=dtype))
        g1, g2 = np.array(x1.grad.tolist()), np.array(x2.grad.tolist())
        mt.clear_autograd_graph()
        with localcontext() as context:
            context.prec = PREC
            _, weights, slopes = _terms(a, b, t, margin, dtype)
            count = len(a) if reduction == "mean" else 1
            for r, (w, (da, db)) in enumerate(zip(weights, slopes)):
                incoming = Decimal(float(g[r if reduction == "none" else 0]))
                factor = incoming * w / count
                _check(
                    f"row {r} in input1",
                    g1[r],
                    [_nearest(factor * s, dtype) for s in da],
                )
                _check(
                    f"row {r} in input2",
                    g2[r],
                    [_nearest(factor * s, dtype) for s in db],
                )


@pytest.mark.parametrize("dtype", DTYPES)
def test_cosine_similarity_gradients_are_the_nearest_floats(dtype):
    rng = np.random.default_rng(41)
    for trial in range(4):
        a, b, _ = _batch(rng, dtype)
        x1 = mt.tensor(a.tolist(), dtype=dtype, requires_grad=True)
        x2 = mt.tensor(b.tolist(), dtype=dtype, requires_grad=True)
        g = rng.uniform(-3.0, 3.0, len(a)).astype(dtype)
        F.cosine_similarity(x1, x2, 1, EPS).backward(mt.tensor(g.tolist(), dtype=dtype))
        g1, g2 = np.array(x1.grad.tolist()), np.array(x2.grad.tolist())
        mt.clear_autograd_graph()
        with localcontext() as context:
            context.prec = PREC
            for r in range(len(a)):
                _, da, db = _pair(a[r], b[r], dtype)
                incoming = Decimal(float(g[r]))
                _check(
                    f"row {r} in input1",
                    g1[r],
                    [_nearest(incoming * s, dtype) for s in da],
                )
                _check(
                    f"row {r} in input2",
                    g2[r],
                    [_nearest(incoming * s, dtype) for s in db],
                )


@pytest.mark.parametrize("dtype", DTYPES)
def test_parallel_opposite_and_zero_rows(dtype):
    # A row with itself, with twice itself, against its opposite, and a
    # zero row, which the floor holds up: terms that are exactly zero, one
    # or two, and a dissimilar pair at the margin's edge.
    x = np.array([[0.3, -1.25, 2.0]] * 5, dtype=dtype)
    y = np.array(
        [
            [0.3, -1.25, 2.0],
            [0.6, -2.5, 4.0],
            [-0.3, 1.25, -2.0],
            [0.0, 0.0, 0.0],
            [0.6, -2.5, 4.0],
        ],
        dtype=dtype,
    )
    t = np.array([1, 1, 1, 1, -1], dtype=dtype)
    x1, x2 = mt.tensor(x.tolist(), dtype=dtype), mt.tensor(y.tolist(), dtype=dtype)
    target = mt.tensor(t.tolist(), dtype=dtype)
    got = F.cosine_embedding_loss(x1, x2, target, 1.0, "none").tolist()
    assert got == [0.0, 0.0, 2.0, 1.0, 0.0]
    got = F.cosine_embedding_loss(x1, x2, target, -1.0, "none").tolist()
    assert got[4] == 2.0
    assert F.cosine_embedding_loss(x1, x2, target, 1.0, "sum").tolist() == 3.0


@pytest.mark.parametrize("dtype", DTYPES)
def test_rows_below_the_floor(dtype):
    # Norms under `eps`, held up by it: the cosine is the dot over the
    # floored lengths, and the gradient in a floored row is the other row
    # over them, the floor not moving with it.
    rng = np.random.default_rng(43)
    a = (rng.standard_normal((6, 4)) * 1e-9).astype(dtype)
    b = rng.standard_normal((6, 4)).astype(dtype)
    t = np.array([1, -1, 1, -1, 1, -1], dtype=dtype)
    x1 = mt.tensor(a.tolist(), dtype=dtype, requires_grad=True)
    x2 = mt.tensor(b.tolist(), dtype=dtype, requires_grad=True)
    target = mt.tensor(t.tolist(), dtype=dtype)
    loss = F.cosine_embedding_loss(x1, x2, target, -0.5, "mean")
    loss.backward()
    g1, g2 = np.array(x1.grad.tolist()), np.array(x2.grad.tolist())
    with localcontext() as context:
        context.prec = PREC
        terms, weights, slopes = _terms(a, b, t, -0.5, dtype)
        assert loss.tolist() == _nearest(sum(terms) / len(terms), dtype)
        for r, (w, (da, db)) in enumerate(zip(weights, slopes)):
            factor = w / len(terms)
            _check(
                f"row {r} in input1", g1[r], [_nearest(factor * s, dtype) for s in da]
            )
            _check(
                f"row {r} in input2", g2[r], [_nearest(factor * s, dtype) for s in db]
            )


def _open_rows(rng, width):
    """Rows the carried sums leave open: nearly at right angles, so that
    the dot cancels, and nearly along one line, so that each slope's
    difference and one less the cosine do -- the last two by less than
    float64 holds of a row, a multiple of the first row rounded."""
    a = rng.standard_normal((8, width))
    c = rng.standard_normal((8, width))
    b = np.empty_like(a)
    for r in range(3):
        b[r] = c[r] - (c[r] @ a[r]) / (a[r] @ a[r]) * a[r]
    for r, noise in zip(range(3, 6), (1e-9, 1e-13, 1e-16)):
        b[r] = a[r] * 1.5 + noise * c[r]
    b[6] = a[6] * 1.5
    b[7] = a[7] * 3.0
    return a, b


@pytest.mark.parametrize("width", [5, 48, 300])
@pytest.mark.parametrize("first", [1.0, -1.0])
def test_rows_the_carried_sums_leave_open(width, first):
    rng = np.random.default_rng(47 + width)
    a, b = _open_rows(rng, width)
    t = np.array([first, -first] * 4)
    target = mt.tensor(t.tolist(), dtype="float64")

    def leaves():
        return (
            mt.tensor(a.tolist(), dtype="float64", requires_grad=True),
            mt.tensor(b.tolist(), dtype="float64", requires_grad=True),
        )

    with localcontext() as context:
        context.prec = PREC
        for margin in (0.0, -0.5):
            terms, weights, slopes = _terms(a, b, t, margin, "float64")
            x1, x2 = leaves()
            got = F.cosine_embedding_loss(x1, x2, target, margin, "none").tolist()
            _check("terms", got, [_nearest(v, "float64") for v in terms])
            loss = F.cosine_embedding_loss(x1, x2, target, margin, "sum")
            assert loss.tolist() == _nearest(sum(terms), "float64")
            loss.backward()
            g1, g2 = np.array(x1.grad.tolist()), np.array(x2.grad.tolist())
            mt.clear_autograd_graph()
            for r, (w, (da, db)) in enumerate(zip(weights, slopes)):
                _check(
                    f"row {r} in input1",
                    g1[r],
                    [_nearest(w * s, "float64") for s in da],
                )
                _check(
                    f"row {r} in input2",
                    g2[r],
                    [_nearest(w * s, "float64") for s in db],
                )
        x1, x2 = leaves()
        F.cosine_similarity(x1, x2, 1, EPS).sum().backward()
        g1, g2 = np.array(x1.grad.tolist()), np.array(x2.grad.tolist())
        mt.clear_autograd_graph()
        for r in range(len(a)):
            _, da, db = _pair(a[r], b[r], "float64")
            _check(f"row {r} in input1", g1[r], [_nearest(s, "float64") for s in da])
            _check(f"row {r} in input2", g2[r], [_nearest(s, "float64") for s in db])


@pytest.mark.parametrize("scales", [(1e-200, 1e-150), (1e-160, 1e-170), (1e200, 1e150)])
def test_rows_whose_products_leave_the_range(scales):
    # Products of an entry of each row past float64's range: none of them
    # says that the rows lie along one line, and the slopes are the exact
    # ones rounded, not zeros.
    rng = np.random.default_rng(53)
    a = rng.standard_normal((4, 6)) * scales[0]
    b = (rng.standard_normal((4, 6)) * 1e-6 + a / scales[0]) * scales[1]
    eps = 1e-300
    x1 = mt.tensor(a.tolist(), dtype="float64", requires_grad=True)
    x2 = mt.tensor(b.tolist(), dtype="float64", requires_grad=True)
    out = F.cosine_similarity(x1, x2, 1, eps)
    out.sum().backward()
    g1, g2 = np.array(x1.grad.tolist()), np.array(x2.grad.tolist())
    with localcontext() as context:
        context.prec = PREC
        context.Emin = -(10**6)
        context.Emax = 10**6
        for r in range(len(a)):
            cos, da, db = _pair(a[r], b[r], "float64", eps)
            assert out.tolist()[r] == _nearest(cos, "float64")
            _check(f"row {r} in input1", g1[r], [_nearest(s, "float64") for s in da])
            _check(f"row {r} in input2", g2[r], [_nearest(s, "float64") for s in db])


@pytest.mark.parametrize(
    "size, incoming",
    [
        (1e-300, 1e-320),
        (1e-290, 5e-324),
        (1e-250, 1e-300),
        (1e-200, 3e-310),
        (1e100, 1e300),
    ],
)
def test_incoming_gradients_past_the_pairs_range(size, incoming):
    # An incoming gradient among the subnormals, or past 2^900, over rows
    # whose norms bring the slopes back into the range: a pair formed from
    # the gradient would hold its low part among the subnormals, or
    # overflow splitting it, and each slope is the nearest float all the
    # same.
    rng = np.random.default_rng(67)
    base = rng.standard_normal((5, 6))
    a = base * size
    b = (1.3 * base + 0.3 * rng.standard_normal((5, 6))) * size
    eps = 1e-320
    x1 = mt.tensor(a.tolist(), dtype="float64", requires_grad=True)
    x2 = mt.tensor(b.tolist(), dtype="float64", requires_grad=True)
    out = F.cosine_similarity(x1, x2, 1, eps)
    out.backward(mt.tensor([incoming] * len(a), dtype="float64"))
    g1, g2 = np.array(x1.grad.tolist()), np.array(x2.grad.tolist())
    mt.clear_autograd_graph()
    with localcontext() as context:
        context.prec = PREC
        context.Emin = -(10**6)
        context.Emax = 10**6
        factor = Decimal(incoming)
        for r in range(len(a)):
            _, da, db = _pair(a[r], b[r], "float64", eps)
            _check(
                f"row {r} in input1",
                g1[r],
                [_nearest(factor * s, "float64") for s in da],
            )
            _check(
                f"row {r} in input2",
                g2[r],
                [_nearest(factor * s, "float64") for s in db],
            )
