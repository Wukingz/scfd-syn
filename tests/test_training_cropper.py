"""Tests for accepted sample window cropping."""

from scfd_syn.training.cropper import WindowCropConfig, crop_training_window

from tests.test_training_helpers import make_accepted_sample, make_file_record


class TestTrainingCropper:
    def test_crops_target_centered_window_and_injects_edit(self):
        window = crop_training_window(
            make_accepted_sample(),
            make_file_record(),
            config=WindowCropConfig(window_before=1, window_after=1, include_function_header=True),
        )

        assert window.sample_id == "gen-1"
        assert window.project == "activemq"
        assert window.release == "activemq-5.0.0"
        assert window.source_file == "src/Foo.java"
        assert window.code_lines == ["void f() {", "x = z;", "}"]
        assert window.original_line_numbers == [2, 4, 5]
        assert window.filtered_line_numbers == [2, 3, 4]
        assert window.line_labels == [0, 1, 0]
        assert window.target_index == 1
        assert window.family_id == "B"
        assert window.subtype_id == "B1"

    def test_respects_max_window_length(self):
        window = crop_training_window(
            make_accepted_sample(),
            make_file_record(),
            config=WindowCropConfig(window_before=10, window_after=10, max_window_length=2),
        )

        assert len(window.code_lines) == 2
        assert 1 in window.line_labels
