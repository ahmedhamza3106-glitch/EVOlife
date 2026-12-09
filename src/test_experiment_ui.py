from pathlib import Path

from main import Viewer


def test_experiment_ui_lifecycle_with_temp_archive(tmp_path):
    archive_root = tmp_path / "experiments"
    viewer = Viewer(seed=7, size=(1200, 700), archive_root=str(archive_root), headless=True)

    exp = viewer.create_experiment(
        title="UI lifecycle test",
        research_question="Can the app document a run?",
        objective="Track a short runtime and final report.",
        hypothesis="The archive captures a valid run.",
        expected_outcome="A finished experiment with metadata and report files.",
        variables_investigated=["population", "time"],
        variables_constant=["seed", "arena"],
        initial_notes=["Start of integration test."],
    )

    assert exp.status == "Running"
    assert exp.seed == 7
    assert exp.initial_conditions["seed"] == 7

    before = len(exp.history_data)
    for _ in range(4):
        viewer.eco.step()
        viewer._capture_active_experiment(force=False)
    after = len(exp.history_data)
    assert after > before, "the runtime snapshot should be captured during simulation"
    # The viewer captures the latest eco.history frame, which is only appended
    # on the ecosystem's snapshot cadence, not on every physics step.
    assert exp.history_data[-1]["time"] == viewer.eco.history[-1]["time"]

    viewer.add_observation("First note", "General")
    viewer.add_observation("Second note", "Result")
    assert len(exp.manual_observations) == 2

    viewer.finish_experiment(final_summary="Completed successfully.", final_note="No further questions.")
    assert exp.status == "Completed"
    assert exp.report_md_path.exists()
    assert exp.report_html_path.exists()
    assert exp.ai_context_path.exists()
    assert exp.history_csv_path.exists()
    assert exp.records_csv_path.exists()

    reloaded = viewer.archive.load_experiment(exp.experiment_id)
    assert reloaded.title == "UI lifecycle test"
    assert len(reloaded.manual_observations) == 2
    assert len(reloaded.history_data) == len(exp.history_data)
    assert reloaded.status == "Completed"

    viewer.shutdown()


def test_interrupted_experiment_is_preserved_on_shutdown(tmp_path):
    archive_root = tmp_path / "interrupted"
    viewer = Viewer(seed=11, size=(1200, 700), archive_root=str(archive_root), headless=True)

    exp = viewer.create_experiment(title="Interrupted run")
    viewer.add_observation("Run started", category="General")
    for _ in range(2):
        viewer.eco.step()
        viewer._capture_active_experiment(force=False)

    viewer.shutdown()

    loaded = viewer.archive.load_experiment(exp.experiment_id)
    assert loaded.status == "Interrupted"
    assert len(loaded.manual_observations) >= 1
    assert loaded.simulation_ended_at is not None
    assert loaded.experiment_json_path.exists()
