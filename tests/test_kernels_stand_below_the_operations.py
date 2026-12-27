# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""What the families of operations share, against the table that names it.

`engine/src/ops/mod.rs` lists at its head the modules that every family stands
on, and says that none of them takes anything from a family: so that a family
can change with nothing below it to follow, and a kernel can be read without
one. `engine/src/ops/arithmetic.rs` lists its kernels, and says that none takes
from the module that reads operands for them. Nothing in the compiler holds them
to it, a cycle between two modules of one crate being no error, so this reads
what each of their files names.
"""

import pathlib
import re

import pytest

ENGINE = pathlib.Path(__file__).parents[1] / "engine/src/ops"

pytestmark = pytest.mark.skipif(
    not ENGINE.is_dir(), reason="needs the engine's sources beside the tests"
)


def _table(name):
    """The modules that each row of the table at the head of a file names."""
    text = (ENGINE / name).read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("//! | `")]
    return [re.findall(r"`(\w+)`", row.split("|")[1]) for row in rows]


def _shared():
    """The modules of `ops` that every family stands on."""
    return sum(_table("mod.rs"), [])


def _families():
    """The modules of `ops` that the table does not name."""
    text = (ENGINE / "mod.rs").read_text(encoding="utf-8")
    modules = re.findall(r"^(?:pub(?:\(crate\))? )?mod (\w+);", text, re.MULTILINE)
    return set(modules) - set(_shared())


def _code(text):
    """A file's own code: without its comments, and without its tests."""
    text = re.sub(r"//[^\n]*", "", text)
    return re.sub(
        r"^#\[cfg\(test\)\]\nmod \w+ \{\n.*?^\}\n", "", text, flags=re.M | re.S
    )


def _leaves(tree):
    """The paths that the tree of a `use` names."""
    head, brace, rest = tree.partition("{")
    if not brace:
        return [tree]
    parts, depth, start = [], 0, 0
    inner = rest[: rest.rindex("}")]
    for at, letter in enumerate(inner):
        if letter == "," and depth == 0:
            parts.append(inner[start:at])
            start = at + 1
        depth += (letter == "{") - (letter == "}")
    parts.append(inner[start:])
    return [head + leaf for part in parts if part for leaf in _leaves(part)]


def _taken(text, top=False):
    """The modules of `ops` that a file names, in a `use` or in a path: `*` for all
    of them. For a file `top` in `ops` itself, `super` is `crate::ops`."""
    code = _code(text)
    if top:
        code = re.sub(r"(?<!::)\bsuper::", "crate::ops::", code)
    paths = re.findall(r"\bcrate(?:::\w+)+", code)
    for tree in re.findall(r"\buse\s+(crate\b[^;]*);", code):
        paths += _leaves(re.sub(r"\s+", "", tree))
    return {path.split("::")[2] for path in paths if path.startswith("crate::ops::")}


def _files(module):
    return [ENGINE / f"{module}.rs", *sorted((ENGINE / module).rglob("*.rs"))]


def test_the_table_names_modules_of_the_operations():
    shared, families = _shared(), _families()
    assert len(shared) == len(set(shared))
    assert {"arithmetic", "simd", "map", "util"} <= set(shared)
    assert {"activation", "reduction", "linalg", "loss"} <= families
    for module in shared:
        assert any(path.is_file() for path in _files(module)), module


def test_nothing_shared_takes_from_a_family():
    shared, read, taken = set(_shared()), 0, set()
    for module in _shared():
        for path in _files(module):
            if not path.is_file():
                continue
            names = _taken(path.read_text(encoding="utf-8"), top=path.parent == ENGINE)
            late = sorted(names - shared)
            assert not late, f"{path.relative_to(ENGINE)} takes from {late}"
            taken |= names
            read += 1
    assert read > 60, "the files are no longer found"
    assert {"arithmetic", "simd", "map"} <= taken, "the names are no longer read"


def test_no_kernel_takes_from_what_reads_operands_for_it():
    text = (ENGINE / "arithmetic.rs").read_text(encoding="utf-8")
    *kernels, operations = _table("arithmetic.rs")
    named = sorted(sum(kernels, []) + operations)
    modules = re.findall(r'^#\[path = "arithmetic/(\w+)\.rs"\]', text, re.MULTILINE)
    modules += re.findall(r"^pub\(crate\) mod (extended);", text, re.MULTILINE)
    assert named == sorted(modules), "the table and the modules disagree"
    # The children of `exact_sum` lie beside it.
    files = sorted((ENGINE / "arithmetic").glob("*.rs"))
    files = [path for path in files if path.stem not in operations]
    assert len(files) > 50, "the files are no longer found"
    for path in files:
        assert "floats" not in _taken(path.read_text(encoding="utf-8")), path.name


def test_a_name_from_a_family_is_seen():
    source = """
use crate::{
    error::Result,
    ops::{activation::softmax, map::{par_map, par_fold}, util::first_place},
};
use super::search::sort;
// use crate::ops::pooling::max_pool;
fn f() { crate::ops::reduction::sum() }
#[cfg(test)]
mod tests {
    use crate::ops::linalg::matmul;
}
"""
    named = {"activation", "map", "reduction", "util"}
    assert _taken(source) == named
    assert _taken(source, top=True) == named | {"search"}
    assert _taken("use crate::ops::*;") == {"*"}
    assert _taken("use super::{loss::nll, util};", top=True) == {"loss", "util"}
