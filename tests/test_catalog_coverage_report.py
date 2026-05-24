"""Test coverage report generation."""

import pytest
from pathlib import Path

from scfd_syn.ast.schemas import LineStructureRecord, NodeInfo, Span
from scfd_syn.catalog.loader import load_catalog
from scfd_syn.catalog.matcher import match_line
from scfd_syn.catalog.report import CoverageReport
from scfd_syn.catalog.schema import TargetCatalog


CATALOG_PATH = Path("configs/target_types/catalog.yaml")


@pytest.fixture
def catalog() -> TargetCatalog:
    return load_catalog(CATALOG_PATH)


def _make_record(
    statement_kind: str = "",
    parent_node_type: str = "",
    role_in_parent: str = "",
    covering_node_type: str = "",
) -> LineStructureRecord:
    covering = None
    if covering_node_type:
        covering = NodeInfo(
            node_type=covering_node_type,
            span=Span(start_line=1, end_line=1, start_col=0, end_col=10),
        )
    return LineStructureRecord(
        file_path="Test.java",
        release="test-1.0",
        original_line_number=1,
        statement_kind=statement_kind,
        parent_node_type=parent_node_type,
        role_in_parent=role_in_parent,
        covering_node=covering,
    )


class TestCoverageReport:
    def test_empty_report(self, catalog):
        report = CoverageReport(catalog)
        assert report.total_lines == 0
        assert report.coverage_rate() == 0.0

    def test_single_matched_line(self, catalog):
        report = CoverageReport(catalog)
        rec = _make_record(statement_kind="break_statement")
        result = match_line(rec, catalog)
        report.add_result(result)
        assert report.total_lines == 1
        assert report.matched_lines == 1
        assert report.coverage_rate() == 1.0

    def test_single_unmatched_line(self, catalog):
        report = CoverageReport(catalog)
        rec = _make_record(statement_kind="assert_statement", parent_node_type="block")
        result = match_line(rec, catalog)
        report.add_result(result)
        assert report.total_lines == 1
        assert report.unmatched_lines == 1
        assert report.coverage_rate() == 0.0

    def test_mixed_lines(self, catalog):
        report = CoverageReport(catalog)
        matched_rec = _make_record(statement_kind="break_statement")
        unmatched_rec = _make_record(statement_kind="assert_statement", parent_node_type="block")
        report.add_result(match_line(matched_rec, catalog))
        report.add_result(match_line(unmatched_rec, catalog))
        assert report.total_lines == 2
        assert report.matched_lines == 1
        assert report.unmatched_lines == 1
        assert report.coverage_rate() == 0.5

    def test_family_counts(self, catalog):
        report = CoverageReport(catalog)
        rec = _make_record(statement_kind="break_statement")
        report.add_result(match_line(rec, catalog))
        assert report.family_counts["C"] >= 1

    def test_subtype_counts(self, catalog):
        report = CoverageReport(catalog)
        rec = _make_record(statement_kind="break_statement")
        report.add_result(match_line(rec, catalog))
        assert report.subtype_counts["C3"] >= 1

    def test_unmatched_tracking(self, catalog):
        report = CoverageReport(catalog)
        rec = _make_record(statement_kind="assert_statement", parent_node_type="block")
        report.add_result(match_line(rec, catalog))
        assert "assert_statement" in report.unmatched_stmt_kinds


class TestCoverageExport:
    def test_to_coverage_dict(self, catalog):
        report = CoverageReport(catalog)
        rec = _make_record(statement_kind="break_statement")
        report.add_result(match_line(rec, catalog))
        d = report.to_coverage_dict()
        assert "total_lines" in d
        assert "matched_lines" in d
        assert "coverage_rate" in d
        assert "per_family" in d
        assert len(d["per_family"]) == 5

    def test_to_unmatched_dict(self, catalog):
        report = CoverageReport(catalog)
        rec = _make_record(statement_kind="assert_statement", parent_node_type="block")
        report.add_result(match_line(rec, catalog))
        d = report.to_unmatched_dict()
        assert "unmatched_lines" in d
        assert "by_statement_kind" in d
        assert "examples" in d

    def test_export_creates_files(self, catalog, tmp_path):
        report = CoverageReport(catalog)
        rec = _make_record(statement_kind="break_statement")
        report.add_result(match_line(rec, catalog))
        report.export(tmp_path)
        assert (tmp_path / "catalog_coverage.json").exists()
        assert (tmp_path / "unmatched_structures.json").exists()

    def test_summary_text(self, catalog):
        report = CoverageReport(catalog)
        rec = _make_record(statement_kind="break_statement")
        report.add_result(match_line(rec, catalog))
        text = report.summary_text()
        assert "Coverage:" in text
        assert "C3" in text
