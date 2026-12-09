from __future__ import annotations

import html
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from engine import TIME_STEP
from evolution import Ecosystem


EXPERIMENT_ROOT = Path(__file__).resolve().parent.parent / "experiments"


@dataclass
class Observation:
    timestamp: str
    simulation_time: Optional[float]
    text: str
    category: str = "Other"

    def as_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "simulation_time": self.simulation_time,
            "text": self.text,
            "category": self.category,
        }


class ExperimentStatus:
    PLANNED = "Planned"
    RUNNING = "Running"
    COMPLETED = "Completed"
    INTERRUPTED = "Interrupted"

    @classmethod
    def all(cls) -> List[str]:
        return [cls.PLANNED, cls.RUNNING, cls.COMPLETED, cls.INTERRUPTED]


class ExperimentArchive:
    """Persistent archive for EvoLife experiments."""

    def __init__(self, root_dir: Optional[str | Path] = None) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else EXPERIMENT_ROOT
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "index.json"
        self._ensure_index()

    def _ensure_index(self) -> None:
        if not self.index_path.exists():
            self.index_path.write_text(json.dumps({"experiments": []}, indent=2), encoding="utf-8")

    def _load_index(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            data = {"experiments": []}
        if "experiments" not in data or not isinstance(data["experiments"], list):
            data["experiments"] = []
        return data

    def _write_index(self, data: Dict[str, Any]) -> None:
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.index_path)

    def _parse_id(self, experiment_id: str) -> int:
        try:
            return int(experiment_id.split("-")[-1])
        except (IndexError, ValueError):
            return -1

    def next_experiment_id(self) -> str:
        ids = self.list_experiment_ids()
        if not ids:
            return "EXP-0001"
        numbers = [self._parse_id(item) for item in ids if self._parse_id(item) >= 0]
        return f"EXP-{max(numbers) + 1:04d}"

    def list_experiment_ids(self) -> List[str]:
        index = self._load_index()
        return [entry.get("id", "") for entry in index.get("experiments", []) if entry.get("id")]

    def search_experiments(self, query: str) -> List["Experiment"]:
        q = (query or "").strip().lower()
        if not q:
            return self.list_experiments()
        matches: List["Experiment"] = []
        for experiment in self.list_experiments():
            if q in experiment.experiment_id.lower() or q in experiment.title.lower():
                matches.append(experiment)
        return matches

    def filter_by_status(self, status: str) -> List["Experiment"]:
        return [exp for exp in self.list_experiments() if exp.status == status]

    def list_experiments(self) -> List["Experiment"]:
        return [self.load_experiment(exp_id) for exp_id in self.list_experiment_ids()]

    def _register_experiment(self, experiment: "Experiment") -> None:
        data = self._load_index()
        entries = data["experiments"]
        updated = False
        for item in entries:
            if item.get("id") == experiment.experiment_id:
                item["title"] = experiment.title
                item["status"] = experiment.status
                item["path"] = experiment.directory.name
                item["updated_at"] = experiment.updated_at
                updated = True
                break
        if not updated:
            entries.append({
                "id": experiment.experiment_id,
                "title": experiment.title,
                "status": experiment.status,
                "path": experiment.directory.name,
                "created_at": experiment.created_at,
                "updated_at": experiment.updated_at,
            })
        self._write_index({"experiments": entries})

    def create_experiment(
        self,
        title: str,
        research_question: str = "",
        objective: str = "",
        hypothesis: str = "",
        expected_outcome: str = "",
        variables_investigated: Optional[List[str]] = None,
        variables_constant: Optional[List[str]] = None,
        differences_from_previous: str = "",
        initial_notes: Optional[List[str]] = None,
        status: str = ExperimentStatus.PLANNED,
        seed: Optional[int] = None,
    ) -> "Experiment":
        exp_id = self.next_experiment_id()
        directory = self.root_dir / exp_id
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "assets").mkdir(parents=True, exist_ok=True)
        experiment = Experiment(
            archive=self,
            experiment_id=exp_id,
            title=title,
            created_at=utc_now(),
            updated_at=utc_now(),
            status=status,
            research_question=research_question,
            objective=objective,
            hypothesis=hypothesis,
            expected_outcome=expected_outcome,
            variables_investigated=variables_investigated or [],
            variables_constant=variables_constant or [],
            differences_from_previous=differences_from_previous,
            initial_notes=initial_notes or [],
            seed=seed,
        )
        experiment.save()
        self._register_experiment(experiment)
        return experiment

    def load_experiment(self, experiment_id: str) -> "Experiment":
        directory = self.root_dir / experiment_id
        if not directory.exists():
            raise FileNotFoundError(f"Experiment {experiment_id} not found")
        return Experiment.load(self, experiment_id)

    def open_experiment(self, experiment_id: str) -> "Experiment":
        return self.load_experiment(experiment_id)

    def compare_experiments(self, left_id: str, right_id: str) -> Dict[str, Any]:
        left = self.load_experiment(left_id)
        right = self.load_experiment(right_id)
        left_meta = left.summary_metadata()
        right_meta = right.summary_metadata()
        return {
            "left_experiment": left.experiment_id,
            "right_experiment": right.experiment_id,
            "metadata_diff": {
                key: {"left": left_meta.get(key), "right": right_meta.get(key)}
                for key in sorted(set(left_meta) | set(right_meta))
                if left_meta.get(key) != right_meta.get(key)
            },
            "history_rows": {
                "left": len(left.history_data),
                "right": len(right.history_data),
            },
            "records_rows": {
                "left": len(left.records_data),
                "right": len(right.records_data),
            },
        }


class Experiment:
    """A single, persistent experiment record."""

    def __init__(
        self,
        archive: ExperimentArchive,
        experiment_id: str,
        title: str,
        created_at: str,
        updated_at: str,
        status: str = ExperimentStatus.PLANNED,
        research_question: str = "",
        objective: str = "",
        hypothesis: str = "",
        expected_outcome: str = "",
        variables_investigated: Optional[List[str]] = None,
        variables_constant: Optional[List[str]] = None,
        differences_from_previous: str = "",
        initial_notes: Optional[List[str]] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.archive = archive
        self.experiment_id = experiment_id
        self.title = title
        self.created_at = created_at
        self.updated_at = updated_at
        self.status = status
        self.research_question = research_question
        self.objective = objective
        self.hypothesis = hypothesis
        self.expected_outcome = expected_outcome
        self.variables_investigated = variables_investigated or []
        self.variables_constant = variables_constant or []
        self.differences_from_previous = differences_from_previous
        self.initial_notes = initial_notes or []
        self.seed = seed
        self.directory = self.archive.root_dir / self.experiment_id
        self.directory.mkdir(parents=True, exist_ok=True)
        self.assets_dir = self.directory / "assets"
        self.assets_dir.mkdir(parents=True, exist_ok=True)

        self.initial_conditions: Dict[str, Any] = {}
        self.manual_observations: List[Observation] = []
        self.final_summary: str = ""
        self.final_note: str = ""
        self.simulation_started_at: Optional[str] = None
        self.simulation_ended_at: Optional[str] = None
        self.simulation_duration_seconds: Optional[float] = None
        self.history_data: List[Dict[str, Any]] = []
        self.records_data: List[Dict[str, Any]] = []
        self.data_status: Dict[str, Any] = {
            "available": ["history snapshots", "creature lifetime records", "manual observations"],
            "unavailable": [
                "unvalidated scientific explanations",
                "causal claims",
                "raw video output",
                "genome-level lineage graph",
            ],
            "derived": ["history snapshots", "records tables"],
            "validation_notes": ["Movement telemetry validation status is reported separately in the report."],
        }

    @property
    def report_md_path(self) -> Path:
        return self.directory / "report.md"

    @property
    def report_html_path(self) -> Path:
        return self.directory / "report.html"

    @property
    def ai_context_path(self) -> Path:
        return self.directory / "AI_CONTEXT.md"

    @property
    def experiment_json_path(self) -> Path:
        return self.directory / "experiment.json"

    @property
    def observations_json_path(self) -> Path:
        return self.directory / "observations.json"

    @property
    def history_csv_path(self) -> Path:
        return self.directory / "history.csv"

    @property
    def records_csv_path(self) -> Path:
        return self.directory / "creature_records.csv"

    @classmethod
    def load(cls, archive: ExperimentArchive, experiment_id: str) -> "Experiment":
        directory = archive.root_dir / experiment_id
        if not directory.exists():
            raise FileNotFoundError(f"Experiment {experiment_id} not found")

        payload = json.loads((directory / "experiment.json").read_text(encoding="utf-8")) if (directory / "experiment.json").exists() else {}
        exp = cls(
            archive=archive,
            experiment_id=payload.get("experiment_id", experiment_id),
            title=payload.get("title", experiment_id),
            created_at=payload.get("created_at", utc_now()),
            updated_at=payload.get("updated_at", utc_now()),
            status=payload.get("status", ExperimentStatus.PLANNED),
            research_question=payload.get("research_question", ""),
            objective=payload.get("objective", ""),
            hypothesis=payload.get("hypothesis", ""),
            expected_outcome=payload.get("expected_outcome", ""),
            variables_investigated=payload.get("variables_investigated", []),
            variables_constant=payload.get("variables_constant", []),
            differences_from_previous=payload.get("differences_from_previous", ""),
            initial_notes=payload.get("initial_notes", []),
            seed=payload.get("seed"),
        )
        exp.initial_conditions = payload.get("initial_conditions", {})
        exp.manual_observations = [Observation(**o) for o in payload.get("manual_observations", [])]
        exp.final_summary = payload.get("final_summary", "")
        exp.final_note = payload.get("final_note", "")
        exp.simulation_started_at = payload.get("simulation_started_at")
        exp.simulation_ended_at = payload.get("simulation_ended_at")
        exp.simulation_duration_seconds = payload.get("simulation_duration_seconds")
        exp.history_data = payload.get("history_data", [])
        exp.records_data = payload.get("records_data", [])
        exp.data_status = payload.get("data_status", exp.data_status)
        exp._load_observations_json()
        return exp

    def _load_observations_json(self) -> None:
        obs_path = self.observations_json_path
        if not obs_path.exists():
            self.manual_observations = []
            return
        try:
            raw = json.loads(obs_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raw = []
        self.manual_observations = [Observation(**item) for item in raw]

    def attach_ecosystem(self, ecosystem: Ecosystem, notes: Optional[List[str]] = None, seed: Optional[int] = None) -> None:
        self.seed = seed if seed is not None else getattr(ecosystem, "seed", None)
        self.initial_conditions = self._capture_initial_conditions(ecosystem)
        if notes:
            self.initial_notes.extend(notes)
        if self.status == ExperimentStatus.PLANNED:
            self.status = ExperimentStatus.RUNNING
        self.simulation_started_at = utc_now()
        self.updated_at = utc_now()
        self.save()

    def _capture_initial_conditions(self, ecosystem: Ecosystem) -> Dict[str, Any]:
        engine = ecosystem.engine
        config = ecosystem.cfg
        world_config = engine.config
        return {
            "seed": self.seed,
            "initial_population": config.founders,
            "world_width": world_config.width,
            "world_height": world_config.height,
            "biome_count": len(world_config.biomes),
            "biomes": [asdict(biome) for biome in world_config.biomes],
            "food_config": [asdict(biome.food) for biome in world_config.biomes],
            "energy_config": asdict(world_config.energy),
            "mutation_rate": config.mutation_rate,
            "mutation_sigma": config.mutation_sigma,
            "reset_rate": config.reset_rate,
            "max_population": config.max_population,
            "max_age": config.max_age,
            "maturity_age": config.maturity_age,
            "snapshot_interval": config.snapshot_interval,
            "reproduction_interval": config.reproduction_interval,
            "spawn_distance": list(config.spawn_distance),
            "time_step": TIME_STEP,
            "software": {
                "project": "EvoLife",
                "python_version": __import__("sys").version.split()[0],
            },
        }

    def add_observation(self, text: str, category: str = "Other", simulation_time: Optional[float] = None) -> Observation:
        item = Observation(
            timestamp=utc_now(),
            simulation_time=simulation_time if simulation_time is not None else None,
            text=text,
            category=category,
        )
        self.manual_observations.append(item)
        self.updated_at = utc_now()
        self._save_observations_json()
        self.save()
        return item

    def update_runtime_data(self, ecosystem: Ecosystem) -> None:
        self.history_data = [dict(entry) for entry in ecosystem.history]
        self.records_data = [dict(record) for record in ecosystem.records_frame().to_dict(orient="records")]
        self._save_history_csv(ecosystem)
        self._save_records_csv(ecosystem)
        self.updated_at = utc_now()
        self.save()

    def capture_current_state(self, ecosystem: Ecosystem) -> Dict[str, Any]:
        self.update_runtime_data(ecosystem)
        return {
            "time": ecosystem.time,
            "population": ecosystem.population,
            "alive_ids": sorted(c.id for c in ecosystem.living),
            "history_rows": len(ecosystem.history),
            "record_rows": len(ecosystem.records),
            "mean_speed": float(sum(c.speed for c in ecosystem.living) / len(ecosystem.living)) if ecosystem.living else 0.0,
            "stationary_count": sum(1 for c in ecosystem.living if c.speed < 1.0),
        }

    def finalize(self, final_summary: str = "", final_note: str = "") -> None:
        if self.status == ExperimentStatus.RUNNING:
            self.status = ExperimentStatus.COMPLETED
        self.final_summary = final_summary
        self.final_note = final_note
        self.simulation_ended_at = utc_now()
        if self.simulation_started_at is not None:
            started = datetime.fromisoformat(self.simulation_started_at)
            ended = datetime.fromisoformat(self.simulation_ended_at)
            self.simulation_duration_seconds = (ended - started).total_seconds()
        self.updated_at = utc_now()
        self.save()
        self.generate_report()

    def interrupt(self, note: str = "") -> None:
        self.status = ExperimentStatus.INTERRUPTED
        if note:
            self.add_observation(note, category="Other")
        self.simulation_ended_at = utc_now()
        self.updated_at = utc_now()
        self.save()

    def save(self) -> None:
        payload = {
            "experiment_id": self.experiment_id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "status": self.status,
            "research_question": self.research_question,
            "objective": self.objective,
            "hypothesis": self.hypothesis,
            "expected_outcome": self.expected_outcome,
            "variables_investigated": self.variables_investigated,
            "variables_constant": self.variables_constant,
            "differences_from_previous": self.differences_from_previous,
            "initial_notes": self.initial_notes,
            "seed": self.seed,
            "initial_conditions": self.initial_conditions,
            "manual_observations": [obs.as_dict() for obs in self.manual_observations],
            "final_summary": self.final_summary,
            "final_note": self.final_note,
            "simulation_started_at": self.simulation_started_at,
            "simulation_ended_at": self.simulation_ended_at,
            "simulation_duration_seconds": self.simulation_duration_seconds,
            "history_data": self.history_data,
            "records_data": self.records_data,
            "data_status": self.data_status,
        }
        _atomic_write_json(self.experiment_json_path, payload)
        self._save_observations_json()
        self.archive._register_experiment(self)

    def _save_observations_json(self) -> None:
        item_list = [obs.as_dict() for obs in self.manual_observations]
        _atomic_write_json(self.observations_json_path, item_list)

    def _save_history_csv(self, ecosystem: Ecosystem) -> None:
        frame = ecosystem.history_frame()
        if frame.empty:
            frame = pd.DataFrame(self.history_data)
        _write_csv(self.history_csv_path, frame)

    def _save_records_csv(self, ecosystem: Ecosystem) -> None:
        frame = ecosystem.records_frame()
        if frame.empty:
            frame = pd.DataFrame(self.records_data)
        _write_csv(self.records_csv_path, frame)

    def generate_report(self) -> None:
        history_df = self._history_dataframe()
        records_df = self._records_dataframe()
        md = self._generate_markdown(history_df, records_df)
        html_doc = self._generate_html(history_df, records_df)
        self.report_md_path.write_text(md, encoding="utf-8")
        self.report_html_path.write_text(html_doc, encoding="utf-8")
        self.ai_context_path.write_text(self._generate_ai_context(history_df, records_df), encoding="utf-8")

    def _history_dataframe(self) -> pd.DataFrame:
        if self.history_data:
            return pd.DataFrame(self.history_data)
        if self.history_csv_path.exists():
            return pd.read_csv(self.history_csv_path)
        return pd.DataFrame()

    def _records_dataframe(self) -> pd.DataFrame:
        if self.records_data:
            return pd.DataFrame(self.records_data)
        if self.records_csv_path.exists():
            return pd.read_csv(self.records_csv_path)
        return pd.DataFrame()

    def _format_data_table(self, frame: pd.DataFrame, limit: int = 20) -> str:
        if frame.empty:
            return "No data was recorded."
        preview = frame.head(limit).copy()
        columns = list(preview.columns)
        if not columns:
            return "No columns available."
        rows = ["| " + " | ".join(str(col) for col in columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
        for _, row in preview.iterrows():
            values = []
            for col in columns:
                val = row[col]
                if isinstance(val, float):
                    values.append(f"{val:.6g}")
                else:
                    values.append(str(val))
            rows.append("| " + " | ".join(values) + " |")
        return "\n".join(rows)

    def _generate_markdown(self, history_df: pd.DataFrame, records_df: pd.DataFrame) -> str:
        title = f"# EvoLife Experiment Report: {self.experiment_id}"
        objective = self.objective or "Not provided"
        h = []
        h.append(title)
        h.append("")
        h.append(f"- Experiment title: {self.title}")
        h.append(f"- ID: {self.experiment_id}")
        h.append(f"- Created: {self.created_at}")
        h.append(f"- Status: {self.status}")
        h.append(f"- Objective: {objective}")
        h.append("")
        h.append("## 1. Experimental design")
        h.append(f"- Research question: {self.research_question or 'Not provided'}")
        h.append(f"- Hypothesis: {self.hypothesis or 'Not provided'}")
        h.append(f"- Expected outcome: {self.expected_outcome or 'Not provided'}")
        h.append(f"- Variables investigated: {', '.join(self.variables_investigated) if self.variables_investigated else 'Not provided'}")
        h.append(f"- Variables kept constant: {', '.join(self.variables_constant) if self.variables_constant else 'Not provided'}")
        h.append(f"- Differences from previous experiments: {self.differences_from_previous or 'Not provided'}")
        h.append("")
        h.append("## 2. Initial conditions")
        h.append(json.dumps(self.initial_conditions, indent=2, sort_keys=True) if self.initial_conditions else "No initial configuration was recorded.")
        h.append("")
        h.append("## 3. Timeline")
        h.append(f"- Start time: {self.simulation_started_at or 'Not recorded'}")
        h.append(f"- End time: {self.simulation_ended_at or 'Not recorded'}")
        h.append(f"- Duration: {self.simulation_duration_seconds if self.simulation_duration_seconds is not None else 'Not recorded'} seconds")
        if self.manual_observations:
            for obs in self.manual_observations:
                h.append(f"- [{obs.timestamp}] {obs.category}: {obs.text}")
        else:
            h.append("- No manual observations were recorded.")
        h.append("")
        h.append("## 4. Results")
        if history_df.empty:
            h.append("No historical simulation data was recorded.")
        else:
            h.append(self._format_data_table(history_df, 20))
        if records_df.empty:
            h.append("No creature lifetime records were recorded.")
        else:
            h.append(self._format_data_table(records_df, 10))
        h.append("")
        h.append("## 5. Final notes")
        h.append(self.final_summary or "No final summary was provided.")
        h.append("")
        if self.final_note:
            h.append(self.final_note)
        h.append("")
        h.append("## 6. Data integrity")
        h.append("- Recorded data: " + ", ".join(self.data_status.get("available", [])) if self.data_status.get("available") else "- Recorded data: none explicitly marked")
        h.append("- Data unavailable: " + ", ".join(self.data_status.get("unavailable", [])))
        h.append("- Derived results: " + ", ".join(self.data_status.get("derived", [])))
        h.append("- Validation notes: " + "; ".join(self.data_status.get("validation_notes", [])))
        return "\n".join(h) + "\n"

    def _generate_html(self, history_df: pd.DataFrame, records_df: pd.DataFrame) -> str:
        rows = ""
        if not history_df.empty:
            rows = history_df.head(20).to_html(index=False, border=0)
        else:
            rows = "<p>No history snapshot data is available.</p>"

        records_rows = ""
        if not records_df.empty:
            records_rows = records_df.head(10).to_html(index=False, border=0)
        else:
            records_rows = "<p>No creature records are available.</p>"

        observations_html = ""
        if self.manual_observations:
            for obs in self.manual_observations:
                observations_html += (
                    "<li><strong>" + html.escape(obs.timestamp) + "</strong> [" + html.escape(obs.category) + "] "
                    + html.escape(obs.text) + "</li>"
                )
        else:
            observations_html = "<li>No manual observations were recorded.</li>"

        doc = f"""
        <!doctype html>
        <html>
        <head>
          <meta charset="utf-8">
          <title>EvoLife Experiment {self.experiment_id}</title>
          <style>
            body {{ font-family: Arial, sans-serif; margin: 32px; color: #1f2933; }}
            h1, h2 {{ color: #0f172a; }}
            .meta {{ background: #f8fafc; border: 1px solid #dfe7ef; padding: 16px; margin: 12px 0; }}
            table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
            th, td {{ border: 1px solid #dfe7ef; padding: 8px; text-align: left; vertical-align: top; }}
            th {{ background: #eff6ff; }}
            .note {{ margin-top: 12px; }}
            ul {{ padding-left: 18px; }}
          </style>
        </head>
        <body>
          <h1>EvoLife</h1>
          <h2>Experiment {self.experiment_id}: {html.escape(self.title)}</h2>
          <div class="meta">
            <p><strong>Status:</strong> {html.escape(self.status)}</p>
            <p><strong>Created:</strong> {html.escape(self.created_at)}</p>
            <p><strong>Objective:</strong> {html.escape(self.objective or 'Not provided')}</p>
          </div>

          <h3>Experimental design</h3>
          <p><strong>Research question:</strong> {html.escape(self.research_question or 'Not provided')}</p>
          <p><strong>Hypothesis:</strong> {html.escape(self.hypothesis or 'Not provided')}</p>
          <p><strong>Expected outcome:</strong> {html.escape(self.expected_outcome or 'Not provided')}</p>
          <p><strong>Variables investigated:</strong> {html.escape(', '.join(self.variables_investigated) if self.variables_investigated else 'Not provided')}</p>

          <h3>Timeline</h3>
          <p><strong>Start:</strong> {html.escape(self.simulation_started_at or 'Not recorded')}</p>
          <p><strong>End:</strong> {html.escape(self.simulation_ended_at or 'Not recorded')}</p>
          <p><strong>Duration:</strong> {html.escape(str(self.simulation_duration_seconds) if self.simulation_duration_seconds is not None else 'Not recorded')} seconds</p>
          <ul>{observations_html}</ul>

          <h3>Results</h3>
          {rows}
          <h3>Creature records</h3>
          {records_rows}

          <h3>Final notes</h3>
          <div class="note">{html.escape(self.final_summary or 'No final summary was provided.')}</div>
          <div class="note">{html.escape(self.final_note or '')}</div>

          <h3>Data integrity</h3>
          <p><strong>Available:</strong> {html.escape(', '.join(self.data_status.get('available', [])) or 'Not specified')}</p>
          <p><strong>Unavailable:</strong> {html.escape(', '.join(self.data_status.get('unavailable', [])))}</p>
          <p><strong>Derived:</strong> {html.escape(', '.join(self.data_status.get('derived', [])))}</p>
          <p><strong>Validation notes:</strong> {html.escape('; '.join(self.data_status.get('validation_notes', [])))}</p>
        </body>
        </html>
        """
        return doc

    def _generate_ai_context(self, history_df: pd.DataFrame, records_df: pd.DataFrame) -> str:
        lines: List[str] = []
        lines.append("# AI Experiment Context")
        lines.append("")
        lines.append("## EvoLife overview")
        lines.append("EvoLife is a 2D artificial-life simulation in Python using a physics-backed arena, biome-driven ecology, evolving creature bodies, and history/records exported from the ecosystem runtime.")
        lines.append("")
        lines.append("## Experiment summary")
        lines.append(f"- Experiment ID: {self.experiment_id}")
        lines.append(f"- Title: {self.title}")
        lines.append(f"- Status: {self.status}")
        lines.append(f"- Created: {self.created_at}")
        lines.append(f"- Objective: {self.objective or 'Not provided'}")
        lines.append(f"- Research question: {self.research_question or 'Not provided'}")
        lines.append(f"- Hypothesis: {self.hypothesis or 'Not provided'}")
        lines.append(f"- Expected outcome: {self.expected_outcome or 'Not provided'}")
        lines.append("")
        lines.append("## Verified recorded facts")
        lines.append(json.dumps(self.initial_conditions, indent=2, sort_keys=True) if self.initial_conditions else "No initial-condition metadata was recorded.")
        lines.append("")
        lines.append("## User-written observations")
        if self.manual_observations:
            for obs in self.manual_observations:
                lines.append(f"- [{obs.timestamp}] [{obs.category}] {obs.text}")
        else:
            lines.append("- No manual observations were recorded.")
        lines.append("")
        lines.append("## Derived numerical results")
        if history_df.empty:
            lines.append("- No history snapshots were recorded.")
        else:
            lines.append(history_df.head(20).to_json(indent=2, orient="records"))
        if records_df.empty:
            lines.append("- No creature records were recorded.")
        else:
            lines.append(records_df.head(20).to_json(indent=2, orient="records"))
        lines.append("")
        lines.append("## User interpretation")
        lines.append(self.final_summary or "No final summary was provided.")
        lines.append("")
        lines.append("## Remaining questions")
        lines.append(self.final_note or "No unanswered questions were recorded.")
        lines.append("")
        lines.append("## Missing or unavailable information")
        for item in self.data_status.get("unavailable", []):
            lines.append(f"- {item}")
        lines.append("")
        lines.append("## Validation status")
        for item in self.data_status.get("validation_notes", []):
            lines.append(f"- {item}")
        return "\n".join(lines) + "\n"

    def summary_metadata(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "title": self.title,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "seed": self.seed,
            "objective": self.objective,
            "record_count": len(self.records_data),
            "history_count": len(self.history_data),
            "observation_count": len(self.manual_observations),
        }


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def create_experiment_archive(root_dir: Optional[str | Path] = None) -> ExperimentArchive:
    return ExperimentArchive(root_dir=root_dir)


def create_experiment(
    root_dir: Optional[str | Path] = None,
    title: str = "New experiment",
    **kwargs: Any,
) -> Experiment:
    archive = ExperimentArchive(root_dir=root_dir)
    return archive.create_experiment(title=title, **kwargs)
