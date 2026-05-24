"""Shared helpers for training integration tests."""

from scfd_syn.schemas.catalog import CatalogRef
from scfd_syn.schemas.validation import AcceptedSample


def make_accepted_sample() -> AcceptedSample:
    return AcceptedSample(
        sample_id="gen-1",
        catalog_ref=CatalogRef(family="B", subtype="B1"),
        original_file="src/Foo.java",
        original_line_number=4,
        filtered_line_number=3,
        function_local_line_number=2,
        aligned_original_lines=[4],
        aligned_filtered_lines=[3],
        aligned_line_labels=[1],
        edited_line="x = z;",
        edited_function="void f() {\n  x = z;\n}",
        round_index=0,
    )


def make_file_record() -> dict:
    return {
        "file_path": "src/Foo.java",
        "release": "activemq-5.0.0",
        "file_label": False,
        "is_test_file": False,
        "lines": [
            {"original_line_number": 1, "filtered_line_number": 1, "source_text": "package a;", "is_comment": False, "is_blank": False, "line_label": False},
            {"original_line_number": 2, "filtered_line_number": 2, "source_text": "void f() {", "is_comment": False, "is_blank": False, "line_label": False},
            {"original_line_number": 3, "filtered_line_number": None, "source_text": "", "is_comment": False, "is_blank": True, "line_label": False},
            {"original_line_number": 4, "filtered_line_number": 3, "source_text": "x = y;", "is_comment": False, "is_blank": False, "line_label": False},
            {"original_line_number": 5, "filtered_line_number": 4, "source_text": "}", "is_comment": False, "is_blank": False, "line_label": False},
            {"original_line_number": 6, "filtered_line_number": 5, "source_text": "void g() {", "is_comment": False, "is_blank": False, "line_label": False},
        ],
    }
