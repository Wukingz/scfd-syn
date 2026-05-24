"""Tests for subprocess predictor adapter wiring."""

from pathlib import Path
import subprocess

from scfd_syn.training.predictor_adapter import PredictorAdapter, PredictorAdapterConfig


def fake_runner(cmd, cwd=None, capture_output=None, text=None):
    assert "train_model.py" in cmd
    assert "-save_model_dir" in cmd
    assert "-loss_dir" in cmd
    return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")


class TestPredictorAdapterMock:
    def test_builds_reference_training_command(self):
        cfg = PredictorAdapterConfig(
            reference_root=Path("E:/ref"),
            dataset_name="activemq",
            augmented_data_dir=Path("artifacts/training/augmented_release"),
            output_dir=Path("artifacts/test_stage9/predictor"),
            python_executable="python",
            num_epochs=1,
            batch_size=2,
        )
        result = PredictorAdapter(cfg, runner=fake_runner).train()

        assert result.return_code == 0
        assert result.stdout == "ok"
        assert result.command[:2] == ["python", "train_model.py"]
        assert "-file_lvl_gt" in result.command

    def test_collects_loss_metrics_when_present(self):
        out = Path("artifacts/test_stage9/predictor_metrics")
        loss_dir = out / "loss"
        loss_dir.mkdir(parents=True, exist_ok=True)
        (loss_dir / "activemq-loss_record.csv").write_text(
            "epoch,train_loss,valid_loss,valid_auc,valid_recall_at_20_loc,valid_effort_at_20_recall\n"
            "1,0.5,0.4,0.75,0.6,0.2\n",
            encoding="utf-8",
        )

        def runner(cmd, cwd=None, capture_output=None, text=None):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        cfg = PredictorAdapterConfig(
            reference_root=Path("E:/ref"),
            dataset_name="activemq",
            augmented_data_dir=Path("data"),
            output_dir=out,
        )
        result = PredictorAdapter(cfg, runner=runner).train()

        assert result.metrics["valid_auc"] == 0.75
        assert result.metrics["valid_recall_at_20_loc"] == 0.6

    def test_evaluate_reads_existing_metrics_without_subprocess(self):
        out = Path("artifacts/test_stage9/predictor_eval")
        loss_dir = out / "loss"
        loss_dir.mkdir(parents=True, exist_ok=True)
        (loss_dir / "activemq-loss_record.csv").write_text(
            "epoch,train_loss,valid_loss,valid_auc,valid_recall_at_20_loc,valid_effort_at_20_recall\n"
            "1,0.5,0.4,0.81,0.7,0.2\n",
            encoding="utf-8",
        )

        def runner(cmd, cwd=None, capture_output=None, text=None):
            raise AssertionError("evaluate should not invoke the reference trainer")

        cfg = PredictorAdapterConfig(
            reference_root=Path("E:/ref"),
            dataset_name="activemq",
            augmented_data_dir=Path("data"),
            output_dir=out,
        )
        result = PredictorAdapter(cfg, runner=runner).evaluate()

        assert result.return_code == 0
        assert result.command == []
        assert result.metrics["valid_auc"] == 0.81
