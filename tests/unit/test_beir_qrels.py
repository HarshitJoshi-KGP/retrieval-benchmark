"""Regression tests: BEIR ships 3-column qrels, TREC uses 4 columns."""

from pathlib import Path

import pytest

from retrieval_benchmark.core.exceptions import DatasetError
from retrieval_benchmark.data.beir import _load_qrels_tsv


def test_beir_three_column_qrels(tmp_path: Path) -> None:
    p = tmp_path / "test.tsv"
    p.write_text("query-id\tcorpus-id\tscore\n1\td1\t1\n1\td2\t1\n3\td9\t2\n")
    assert _load_qrels_tsv(p) == {"1": {"d1": 1, "d2": 1}, "3": {"d9": 2}}


def test_trec_four_column_qrels_without_header(tmp_path: Path) -> None:
    p = tmp_path / "test.tsv"
    p.write_text("1\t0\td1\t1\n2\t0\td5\t0\n")
    assert _load_qrels_tsv(p) == {"1": {"d1": 1}, "2": {"d5": 0}}


def test_empty_parse_raises(tmp_path: Path) -> None:
    p = tmp_path / "test.tsv"
    p.write_text("query-id\tcorpus-id\tscore\nbad-row\n")
    with pytest.raises(DatasetError):
        _load_qrels_tsv(p)
