# Copyright (c) Soumyadip Sarkar.
# All rights reserved.
#
# This source code is licensed under the Apache-style license found in the
# LICENSE file in the root directory of this source tree.

"""The modules of the reductions, against the table of layers at their head.

`engine/src/ops/reduction.rs` says which of its modules stand on which: each
takes from those in the rows above its own, or before it in its row. Nothing in
the compiler holds them to it, a cycle between two modules of one crate being
no error, so this reads what each of them imports.
"""

import pathlib
import re

import pytest

ENGINE = pathlib.Path(__file__).parents[1] / "engine/src/ops"

pytestmark = pytest.mark.skipif(
    not ENGINE.is_dir(), reason="needs the engine's sources beside the tests"
)


def _table():
    """The modules in the order the table gives them, row after row."""
    text = (ENGINE / "reduction.rs").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith("//! | `")]
    return [name for row in rows for name in re.findall(r"`(\w+)`", row.split("|")[1])]


def _taken(source):
    """The modules beside it that a module's `use super::` names."""
    imports = re.search(r"^use super::(.*?);", source, re.MULTILINE | re.DOTALL)
    return re.findall(r"\b(\w+)_impl\b", imports.group(1)) if imports else []


def test_every_module_is_in_the_table_once():
    files = {path.stem for path in (ENGINE / "reduction").glob("*.rs")} - {"tests"}
    table = _table()
    assert len(table) == len(set(table))
    assert set(table) == files


def test_a_module_takes_only_from_those_before_it():
    table = _table()
    imported = 0
    for place, name in enumerate(table):
        taken = _taken(
            (ENGINE / "reduction" / f"{name}.rs").read_text(encoding="utf-8")
        )
        late = [other for other in taken if other not in table[:place]]
        assert not late, f"{name} takes from {late}, which the table puts after it"
        imported += len(taken)
    assert imported > 40, "the imports are no longer read"
