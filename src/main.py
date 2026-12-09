"""main.py - the EvoLife viewer: watch a living world from above.

Run from the project folder with:   python src/main.py        (optional: python src/main.py 7)
The optional number is the random seed: the same seed gives the same world and the same founders.
BRIEF-002 worlds:  python src/main.py 7 --k 3                 (local depletion, k = 3)
                   python src/main.py 7 --k 3 --patches 3     (+ 3 drifting fertile patches per biome)
Fertile patches are drawn as faint yellow-green circles; eaten food grows back faster inside them.

LEFT : the arena. Four biomes (tinted rectangles), food (coloured dots), creatures coloured by
       the trait they emphasise most.
RIGHT: a panel with the state of the world, the colour legend, the biomes, a history chart,
       the creature you clicked, and a scorecard that compares several kinds of success.

Mouse                                   Keyboard
  left click   inspect a creature         Space      pause / resume
  right drag   move the camera            Up / Down  faster / slower
  wheel        zoom                       Tab        next creature      F  follow selected
                                          M / N      more / fewer mutations (live)
                                          H  show/hide food      C  fit the whole arena
                                          G  new world      R  restart this world      Esc  quit
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
import time
import webbrowser
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import pygame

import analytics
from creature import Creature
from engine import TIME_STEP, PatchConfig, WorldConfig, default_world, with_depletion, with_patches
from evolution import Ecosystem
from experiment import Experiment, ExperimentArchive, ExperimentStatus
from genome import MAX_SEGMENTS, N_GENES

# --- Settings ----------------------------------------------------------------- #
PANEL_WIDTH = 560
COLUMN_WIDTH = 262
FPS = 60
SPEEDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
DEFAULT_SPEED_INDEX = 2
STEP_BUDGET = 0.030          # seconds of real time per frame we allow the physics to use

BACKGROUND = (30, 32, 38)
PANEL_BG = (22, 24, 30)
TEXT = (226, 228, 234)
DIM = (140, 146, 158)
LINE = (52, 56, 66)
# Fertile patch overlay (BRIEF-002). Fixed in advance: yellow-green = "fertile ground", drawn faint so it
# never hides food or creatures. Alpha is 0..255.
PATCH_FILL = (200, 235, 110, 46)
PATCH_EDGE = (150, 190, 60, 120)
BAR_BG = (46, 50, 60)
OK = (120, 200, 140)
WARN = (220, 170, 90)
ERROR = (220, 110, 90)


class Viewer:
    def __init__(self, seed: int = 1, size: Optional[Tuple[int, int]] = None,
                 archive_root: Optional[str | os.PathLike[str]] = None,
                 headless: bool = False, world: Optional[WorldConfig] = None) -> None:
        pygame.init()
        self.world: Optional[WorldConfig] = world   # None = default_world() (inside Ecosystem)
        if size is None:
            info = pygame.display.Info()
            screen_w = info.current_w if info.current_w > 0 else 1440
            screen_h = info.current_h if info.current_h > 0 else 900
            size = (min(1400, screen_w - 40), min(800, screen_h - 90))
        self.headless = headless
        if headless:
            self.screen = pygame.Surface(size)
        else:
            self.screen = pygame.display.set_mode(size)
        if not headless:
            pygame.display.set_caption("EvoLife viewer")
        self.width, self.height = size
        self.view_w = self.width - PANEL_WIDTH
        self.clock = pygame.time.Clock()
        self.f_title = pygame.font.Font(None, 26)
        self.f_text = pygame.font.Font(None, 20)
        self.f_small = pygame.font.Font(None, 17)

        self.seed = seed
        self.speed_index = DEFAULT_SPEED_INDEX
        self.paused = False
        self.running = True
        self.show_food = True
        self.follow = False
        self.archive = ExperimentArchive(root_dir=archive_root) if archive_root is not None else ExperimentArchive()
        self.active_experiment: Optional[Experiment] = None
        self.prompt: Optional[dict] = None
        self.archive_browser: Optional[dict] = None
        self.status_message = ""
        self._last_experiment_snapshot: Optional[float] = None
        self.new_world(seed)

    # -- world ------------------------------------------------------------------ #

    def new_world(self, seed: int) -> None:
        self.seed = seed
        self.eco = Ecosystem(self.world, seed=seed)
        self.selected: Optional[int] = None
        self.trail: Deque[Tuple[float, float]] = deque(maxlen=400)
        self.accumulator = 0.0
        self.actual_speed = 0.0
        self._card_cache: dict = {}
        self._card_time = -1.0
        self.fit_camera()
        if self.active_experiment is not None and self.active_experiment.status not in (ExperimentStatus.COMPLETED, ExperimentStatus.INTERRUPTED):
            self._attach_experiment(self.active_experiment, seed=self.seed)

    def fit_camera(self) -> None:
        e = self.eco.engine
        self.zoom = min(self.view_w / e.width, self.height / e.height) * 0.96
        self.cam_x, self.cam_y = e.width / 2, e.height / 2

    # -- coordinates ---------------------------------------------------------------- #

    def to_screen(self, x: float, y: float) -> Tuple[int, int]:
        return (int((x - self.cam_x) * self.zoom + self.view_w / 2),
                int((y - self.cam_y) * self.zoom + self.height / 2))

    def to_world(self, sx: float, sy: float) -> Tuple[float, float]:
        return ((sx - self.view_w / 2) / self.zoom + self.cam_x, (sy - self.height / 2) / self.zoom + self.cam_y)

    # -- experiment UI ------------------------------------------------------------- #

    def create_experiment(self, title: str, research_question: str = "", objective: str = "",
                          hypothesis: str = "", expected_outcome: str = "",
                          variables_investigated: Optional[List[str]] = None,
                          variables_constant: Optional[List[str]] = None,
                          initial_notes: Optional[List[str]] = None,
                          differences_from_previous: str = "") -> Experiment:
        if not title.strip():
            title = "Untitled experiment"
        experiment = self.archive.create_experiment(
            title=title.strip(),
            research_question=research_question.strip(),
            objective=objective.strip(),
            hypothesis=hypothesis.strip(),
            expected_outcome=expected_outcome.strip(),
            variables_investigated=[v.strip() for v in (variables_investigated or []) if v and v.strip()],
            variables_constant=[v.strip() for v in (variables_constant or []) if v and v.strip()],
            differences_from_previous=differences_from_previous.strip(),
            initial_notes=[n.strip() for n in (initial_notes or []) if n and n.strip()],
            seed=self.seed,
        )
        self._attach_experiment(experiment, seed=self.seed)
        self.status_message = f"Experiment {experiment.experiment_id} is active."
        return experiment

    def _attach_experiment(self, experiment: Experiment, seed: Optional[int] = None) -> None:
        self.active_experiment = experiment
        experiment.attach_ecosystem(self.eco, seed=seed)
        self._last_experiment_snapshot = None
        self._capture_active_experiment(force=True)

    def add_observation(self, text: str, category: str = "Other") -> None:
        if self.active_experiment is None:
            self.status_message = "Create an experiment before adding observations."
            return
        if not text.strip():
            self.status_message = "Observation text cannot be empty."
            return
        self.active_experiment.add_observation(text.strip(), category=category.strip() or "Other",
                                              simulation_time=self.eco.time)
        self.status_message = f"Observation saved to {self.active_experiment.experiment_id}."

    def finish_experiment(self, final_summary: str = "", final_note: str = "") -> None:
        if self.active_experiment is None:
            self.status_message = "There is no active experiment to finish."
            return
        self._capture_active_experiment(force=True)
        self.active_experiment.finalize(final_summary=final_summary.strip(), final_note=final_note.strip())
        self.status_message = f"Finished experiment {self.active_experiment.experiment_id}."

    def open_archive(self) -> None:
        self.archive_browser = {
            "query": "",
            "selected": 0,
            "items": self.archive.search_experiments(""),
        }

    def open_experiment_detail(self, experiment_id: str) -> None:
        exp = self.archive.load_experiment(experiment_id)
        self.archive_browser = {
            "query": "",
            "selected": 0,
            "items": self.archive.search_experiments(""),
            "detail": exp,
        }

    def _open_file(self, path: Path) -> None:
        if not path.exists():
            self.status_message = f"Missing file: {path.name}"
            return
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(path))
            elif sys.platform == "darwin":
                subprocess.run(["open", str(path)], check=False)
            else:
                subprocess.run(["xdg-open", str(path)], check=False)
        except Exception:
            try:
                webbrowser.open(path.as_uri())
            except Exception:
                self.status_message = f"Could not open {path.name}."

    def open_report(self, experiment: Experiment) -> None:
        if experiment.report_html_path.exists():
            self._open_file(experiment.report_html_path)
        else:
            self.status_message = "Report has not been generated yet."

    def open_markdown(self, experiment: Experiment) -> None:
        if experiment.report_md_path.exists():
            self._open_file(experiment.report_md_path)
        else:
            self.status_message = "Markdown report has not been generated yet."

    def open_ai_context(self, experiment: Experiment) -> None:
        if experiment.ai_context_path.exists():
            self._open_file(experiment.ai_context_path)
        else:
            self.status_message = "AI context has not been generated yet."

    def open_csv_files(self, experiment: Experiment) -> None:
        files = [experiment.history_csv_path, experiment.records_csv_path]
        for path in files:
            if path.exists():
                self._open_file(path)
                return
        self.status_message = "No CSV data file is available for this experiment."

    def _capture_active_experiment(self, force: bool = False) -> None:
        if self.active_experiment is None:
            return
        if self.active_experiment.status in (ExperimentStatus.COMPLETED, ExperimentStatus.INTERRUPTED):
            return
        if not self.eco.history:
            return
        latest = self.eco.history[-1].get("time")
        if not force and self._last_experiment_snapshot == latest:
            return
        self.active_experiment.capture_current_state(self.eco)
        self._last_experiment_snapshot = latest

    def _begin_experiment_form(self, kind: str) -> None:
        if kind == "experiment":
            self.prompt = {
                "title": "Create Experiment",
                "kind": "experiment",
                "fields": [
                    {"label": "Title", "value": ""},
                    {"label": "Research question", "value": ""},
                    {"label": "Objective", "value": ""},
                    {"label": "Hypothesis", "value": ""},
                    {"label": "Expected outcome", "value": ""},
                    {"label": "Variables investigated", "value": ""},
                    {"label": "Variables kept constant", "value": ""},
                    {"label": "Initial notes", "value": ""},
                ],
                "index": 0,
            }
        elif kind == "observation":
            self.prompt = {
                "title": "Add Observation",
                "kind": "observation",
                "fields": [
                    {"label": "Observation", "value": ""},
                    {"label": "Category", "value": "General"},
                ],
                "index": 0,
            }

    def _form_submit(self) -> None:
        if self.prompt is None:
            return
        kind = self.prompt["kind"]
        values = [field["value"] for field in self.prompt["fields"]]
        self.prompt = None
        if kind == "experiment":
            title, research_question, objective, hypothesis, expected_outcome, variables_investigated, variables_constant, initial_notes = values
            self.create_experiment(
                title=title,
                research_question=research_question,
                objective=objective,
                hypothesis=hypothesis,
                expected_outcome=expected_outcome,
                variables_investigated=[v.strip() for v in variables_investigated.split(",") if v.strip()],
                variables_constant=[v.strip() for v in variables_constant.split(",") if v.strip()],
                initial_notes=[n.strip() for n in initial_notes.splitlines() if n.strip()],
            )
        elif kind == "observation":
            text, category = values
            self.add_observation(text, category)

    def _archive_submit(self) -> None:
        if self.archive_browser is None:
            return
        items = self.archive.search_experiments(self.archive_browser["query"])
        if not items:
            self.status_message = "No experiments match the current search."
            return
        idx = min(self.archive_browser["selected"], len(items) - 1)
        exp = items[idx]
        self.archive_browser["detail"] = exp
        self.status_message = f"Loaded {exp.experiment_id}: {exp.title}"

    def _close_modal(self) -> None:
        self.prompt = None
        self.archive_browser = None

    # -- input ------------------------------------------------------------------------ #

    def handle_events(self) -> None:
        for event in pygame.event.get():
            if self.prompt is not None:
                self._handle_prompt_event(event)
                continue
            if self.archive_browser is not None:
                self._handle_archive_event(event)
                continue
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                self.on_key(event.key)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.pos[0] < self.view_w:
                if event.button == 1:
                    self.select_at(event.pos)
                elif event.button == 4:
                    self.zoom_at(event.pos, 1.15)
                elif event.button == 5:
                    self.zoom_at(event.pos, 1 / 1.15)
            elif event.type == pygame.MOUSEWHEEL:
                mouse = pygame.mouse.get_pos()
                if mouse[0] < self.view_w:
                    self.zoom_at(mouse, 1.15 ** event.y)
            elif event.type == pygame.MOUSEMOTION and event.buttons[2] and event.pos[0] < self.view_w:
                self.cam_x -= event.rel[0] / self.zoom
                self.cam_y -= event.rel[1] / self.zoom
                self.follow = False

    def _handle_prompt_event(self, event: pygame.event.Event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        key = event.key
        fields = self.prompt["fields"]
        idx = self.prompt["index"]
        if key in (pygame.K_ESCAPE,):
            self.prompt = None
            return
        if key in (pygame.K_TAB, pygame.K_DOWN):
            self.prompt["index"] = (idx + 1) % len(fields)
            return
        if key == pygame.K_UP:
            self.prompt["index"] = (idx - 1) % len(fields)
            return
        if key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self._form_submit()
            return
        if key == pygame.K_BACKSPACE:
            if fields[idx]["value"]:
                fields[idx]["value"] = fields[idx]["value"][:-1]
            return
        if key == pygame.K_SPACE:
            fields[idx]["value"] += " "
            return
        if event.unicode and event.unicode.isprintable() and not pygame.key.get_mods() & pygame.KMOD_CTRL:
            fields[idx]["value"] += event.unicode

    def _handle_archive_event(self, event: pygame.event.Event) -> None:
        if event.type != pygame.KEYDOWN:
            return
        key = event.key
        if key == pygame.K_ESCAPE:
            self.archive_browser = None
            return
        if key == pygame.K_RETURN:
            self._archive_submit()
            return
        if key in (pygame.K_UP, pygame.K_w):
            self.archive_browser["selected"] = max(0, self.archive_browser["selected"] - 1)
            return
        if key in (pygame.K_DOWN, pygame.K_s):
            self.archive_browser["selected"] = min(len(self.archive_browser["items"]) - 1, self.archive_browser["selected"] + 1)
            return
        if key == pygame.K_r:
            exp = self.archive.search_experiments(self.archive_browser["query"])[self.archive_browser["selected"]]
            self.open_report(exp)
            return
        if key == pygame.K_m:
            exp = self.archive.search_experiments(self.archive_browser["query"])[self.archive_browser["selected"]]
            self.open_markdown(exp)
            return
        if key == pygame.K_a:
            exp = self.archive.search_experiments(self.archive_browser["query"])[self.archive_browser["selected"]]
            self.open_ai_context(exp)
            return
        if key == pygame.K_c:
            exp = self.archive.search_experiments(self.archive_browser["query"])[self.archive_browser["selected"]]
            self.open_csv_files(exp)
            return
        if key == pygame.K_o:
            exp = self.archive.search_experiments(self.archive_browser["query"])[self.archive_browser["selected"]]
            self.archive_browser["detail"] = exp
            return
        if key == pygame.K_BACKSPACE:
            self.archive_browser["query"] = self.archive_browser["query"][:-1]
            self.archive_browser["items"] = self.archive.search_experiments(self.archive_browser["query"])
            if self.archive_browser["selected"] >= len(self.archive_browser["items"]):
                self.archive_browser["selected"] = max(0, len(self.archive_browser["items"]) - 1)
            return
        if event.unicode and event.unicode.isprintable() and not pygame.key.get_mods() & pygame.KMOD_CTRL:
            self.archive_browser["query"] += event.unicode
            self.archive_browser["items"] = self.archive.search_experiments(self.archive_browser["query"])
            self.archive_browser["selected"] = 0

    def on_key(self, key: int) -> None:
        if key == pygame.K_ESCAPE:
            self.running = False
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_UP:
            self.speed_index = min(len(SPEEDS) - 1, self.speed_index + 1)
        elif key == pygame.K_DOWN:
            self.speed_index = max(0, self.speed_index - 1)
        elif key == pygame.K_TAB:
            ids = sorted(c.id for c in self.eco.living)
            if ids:
                later = [i for i in ids if self.selected is None or i > self.selected]
                self.select(later[0] if later else ids[0])
        elif key == pygame.K_f:
            self.follow = not self.follow
        elif key == pygame.K_m:
            self.eco.mutation_scale = min(8.0, self.eco.mutation_scale * 1.25)
        elif key == pygame.K_n:
            self.eco.mutation_scale = max(0.05, self.eco.mutation_scale / 1.25)
        elif key == pygame.K_h:
            self.show_food = not self.show_food
        elif key == pygame.K_c:
            self.fit_camera()
        elif key == pygame.K_g:
            self.new_world(self.seed + 1)
        elif key == pygame.K_r:
            self.new_world(self.seed)
        elif key == pygame.K_e:
            self._begin_experiment_form("experiment")
        elif key == pygame.K_o:
            self._begin_experiment_form("observation")
        elif key == pygame.K_x:
            self.finish_experiment(final_summary="Experiment finished from the in-app controls.")
        elif key == pygame.K_a:
            self.open_archive()

    def select(self, creature_id: Optional[int]) -> None:
        self.selected = creature_id
        self.trail.clear()

    def select_at(self, pos: Tuple[int, int]) -> None:
        wx, wy = self.to_world(*pos)
        best, best_d = None, 80.0 / max(self.zoom, 0.2)   # pick radius in world units
        for c in self.eco.creatures.values():
            d = math.hypot(c.position[0] - wx, c.position[1] - wy)
            if d < best_d:
                best, best_d = c.id, d
        self.select(best)

    def zoom_at(self, pos: Tuple[int, int], factor: float) -> None:
        before = self.to_world(*pos)
        self.zoom = min(4.0, max(0.15, self.zoom * factor))
        after = self.to_world(*pos)
        self.cam_x += before[0] - after[0]
        self.cam_y += before[1] - after[1]

    # -- simulation ---------------------------------------------------------------------- #

    def update(self, frame_seconds: float) -> None:
        simulated = 0.0
        if not self.paused and not self.eco.extinct:
            self.accumulator += min(frame_seconds, 0.05) * SPEEDS[self.speed_index]
            start = time.perf_counter()
            while self.accumulator >= TIME_STEP and time.perf_counter() - start < STEP_BUDGET:
                self.eco.step()
                self._capture_active_experiment(force=False)
                self.accumulator -= TIME_STEP
                simulated += TIME_STEP
            self.accumulator = min(self.accumulator, 0.5)   # if we cannot keep up, drop the backlog
        if frame_seconds > 0:
            self.actual_speed += (simulated / frame_seconds - self.actual_speed) * 0.1

        creature = self.eco.creatures.get(self.selected) if self.selected else None
        if creature is not None:
            self.trail.append(creature.position)
            if self.follow:
                self.cam_x += (creature.position[0] - self.cam_x) * 0.15
                self.cam_y += (creature.position[1] - self.cam_y) * 0.15

    def shutdown(self) -> None:
        if self.active_experiment is not None and self.active_experiment.status not in (ExperimentStatus.COMPLETED, ExperimentStatus.INTERRUPTED):
            self._capture_active_experiment(force=True)
            self.active_experiment.interrupt("Application closed before the experiment was manually finished.")
            self.status_message = f"Experiment {self.active_experiment.experiment_id} was interrupted and preserved."
        pygame.quit()

    # -- drawing: the arena ------------------------------------------------------------------ #

    def draw_arena(self) -> None:
        eco, engine = self.eco, self.eco.engine
        view = pygame.Rect(0, 0, self.view_w, self.height)
        self.screen.set_clip(view)
        self.screen.fill(BACKGROUND)

        for index, biome in enumerate(engine.config.biomes):
            x0, y0, x1, y1 = engine.biome_rect(index)
            ax, ay = self.to_screen(x0, y0)
            bx, by = self.to_screen(x1, y1)
            pygame.draw.rect(self.screen, biome.tint, (ax, ay, bx - ax, by - ay))
            pygame.draw.rect(self.screen, (120, 124, 134), (ax, ay, bx - ax, by - ay), 2)
            label = self.f_text.render(f"{biome.name}  ({biome.food.name})", True, (70, 76, 86))
            self.screen.blit(label, (max(ax + 8, 4), max(ay + 6, 4)))

        if self.show_food:
            for i, (fx, fy) in enumerate(zip(engine.food_x, engine.food_y)):
                sx, sy = self.to_screen(fx, fy)
                if not (-20 < sx < self.view_w + 20 and -20 < sy < self.height + 20):
                    continue
                food = engine.food_type(i)
                radius = max(2, int(food.radius * self.zoom * 0.6))
                if engine.food_available(i):
                    pygame.draw.circle(self.screen, food.color, (sx, sy), radius)
                else:
                    pygame.draw.circle(self.screen, food.color, (sx, sy), max(2, radius // 2), 1)

        self.draw_patches()

        if len(self.trail) > 1:
            pygame.draw.lines(self.screen, (255, 255, 255), False, [self.to_screen(*p) for p in self.trail], 1)

        for creature in eco.creatures.values():
            self.draw_creature(creature, creature.id == self.selected)
        self.screen.set_clip(None)

        hint = "click: inspect | right-drag: pan | wheel: zoom | Space | Up/Down speed | M/N mutation | F follow | H food | C fit | G new world | E exp | O obs | X finish | A archive"
        shadow = self.f_small.render(hint, True, (30, 30, 36))
        self.screen.blit(shadow, (11, self.height - 21))
        self.screen.blit(self.f_small.render(hint, True, (235, 235, 240)), (10, self.height - 22))

    def draw_patches(self) -> None:
        """Faint circles for the drifting fertile patches (BRIEF-002); nothing if patches are off."""
        engine = self.eco.engine
        if not engine.patches.enabled:
            return
        radius = max(2, int(engine.patches.radius * self.zoom))
        overlay = pygame.Surface((self.view_w, self.height), pygame.SRCALPHA)
        for b in range(engine.patch_x.shape[0]):
            for px, py in zip(engine.patch_x[b], engine.patch_y[b]):
                sx, sy = self.to_screen(float(px), float(py))
                pygame.draw.circle(overlay, PATCH_FILL, (sx, sy), radius)
                pygame.draw.circle(overlay, PATCH_EDGE, (sx, sy), radius, 2)
        self.screen.blit(overlay, (0, 0))

    def draw_creature(self, creature: Creature, selected: bool) -> None:
        rec = self.eco.records[creature.id]
        if creature.alive:
            base = analytics.class_color(rec.trait_class, rec.specialization, creature.energy_fraction)
        else:
            base = (110, 106, 100)
        for spec, shape in zip(creature.specs, creature.shapes):
            points = [self.to_screen(*shape.body.local_to_world(v)) for v in shape.get_vertices()]
            if spec.parent is None:
                colour = base
            else:
                glow = creature.activity[spec.index] * 0.35
                colour = tuple(int(c + (255 - c) * glow) for c in base)
            pygame.draw.polygon(self.screen, colour, points)
            pygame.draw.polygon(self.screen, (255, 255, 255) if selected else (28, 28, 34), points, 2 if selected else 1)
        if self.zoom >= 0.7 and creature.alive:
            sx, sy = self.to_screen(*creature.position)
            w = int(34 * min(self.zoom, 1.5))
            pygame.draw.rect(self.screen, (40, 40, 46), (sx - w // 2, sy - 30, w, 4))
            pygame.draw.rect(self.screen, OK if creature.energy_fraction > 0.3 else (230, 110, 90), (sx - w // 2, sy - 30, int(w * creature.energy_fraction), 4))

    # -- drawing: panel helpers ------------------------------------------------------------------ #

    def text(self, s: str, x: int, y: int, font=None, color=TEXT) -> int:
        font = font or self.f_text
        self.screen.blit(font.render(s, True, color), (x, y))
        return y + font.get_height() + 1

    def title(self, s: str, x: int, y: int) -> int:
        self.text(s.upper(), x, y, self.f_small, DIM)
        pygame.draw.line(self.screen, LINE, (x, y + 15), (x + COLUMN_WIDTH, y + 15))
        return y + 20

    def bar(self, x: int, y: int, w: int, h: int, fraction: float, color) -> None:
        pygame.draw.rect(self.screen, BAR_BG, (x, y, w, h))
        pygame.draw.rect(self.screen, color, (x, y, int(w * min(max(fraction, 0.0), 1.0)), h))

    def draw_experiment_panel(self, x: int, y: int) -> int:
        if self.active_experiment is None:
            return y
        exp = self.active_experiment
        y = self.title("Experiment", x, y)
        y = self.text(f"{exp.experiment_id}  {exp.title}", x, y)
        y = self.text(f"status  {exp.status}", x, y, self.f_small, DIM)
        if exp.initial_conditions:
            y = self.text(f"seed  {exp.seed}", x, y, self.f_small, DIM)
        if self.status_message:
            y = self.text(self.status_message[:70], x, y, self.f_small, WARN)
        return y + 8

    # -- drawing: the panel ---------------------------------------------------------------------------- #

    def draw_panel(self) -> None:
        pygame.draw.rect(self.screen, PANEL_BG, (self.view_w, 0, PANEL_WIDTH, self.height))
        left = self.view_w + 14
        right = left + COLUMN_WIDTH + 16
        y = self.draw_world_column(left, 10)
        y = self.draw_experiment_panel(left, y + 6)
        self.draw_history(left, y + 6)
        y = self.draw_selected(right, 10)
        self.draw_scorecard(right, y + 6)

    def draw_world_column(self, x: int, y: int) -> int:
        eco = self.eco
        state = "PAUSED" if self.paused else f"x{SPEEDS[self.speed_index]:g} (running at x{self.actual_speed:.1f})"
        y = self.text(f"EvoLife   t = {int(eco.time // 60):02d}:{int(eco.time % 60):02d}", x, y, self.f_title)
        y = self.text(state, x, y, self.f_small, DIM) + 6

        y = self.title("World", x, y)
        living = eco.living
        n_genes = MAX_SEGMENTS * N_GENES
        cfg = eco.cfg
        y = self.text(f"population  {len(living)} / {cfg.max_population}" + ("   EXTINCT" if eco.extinct else ""), x, y)
        y = self.text(f"births {eco.counters['births']}   starved {eco.counters['deaths_starvation']}   old age {eco.counters['deaths_old_age']}", x, y, self.f_small, DIM)
        mean_gen = sum(eco.records[c.id].generation for c in living) / len(living) if living else 0
        y = self.text(f"mean generation  {mean_gen:.1f}", x, y)
        y = self.text(f"mutation x{eco.mutation_scale:.2f}  (~{cfg.mutation_rate * eco.mutation_scale * n_genes:.1f} genes/child)", x, y)
        eaten = "  ".join(f"{k} {v}" for k, v in eco.engine.food_eaten_by_type.items())
        y = self.text(eaten, x, y, self.f_small, DIM) + 6

        y = self.title("Colours = what evolution emphasised", x, y)
        counts = {key: 0 for key in analytics.CLASSES}
        for c in living:
            counts[eco.records[c.id].trait_class] += 1
        total = max(len(living), 1)
        for key, (label, colour) in analytics.CLASSES.items():
            pygame.draw.rect(self.screen, colour, (x, y + 3, 12, 12))
            self.text(label, x + 18, y)
            self.bar(x + 142, y + 5, 76, 9, counts[key] / total, colour)
            self.text(str(counts[key]), x + 228, y)
            y += 19
        y += 4

        y = self.title("Biomes (population)", x, y)
        for index, biome in enumerate(eco.engine.config.biomes):
            n = sum(1 for c in living if eco.engine.biome_index(*c.position) == index)
            pygame.draw.rect(self.screen, biome.tint, (x, y + 3, 12, 12))
            self.text(biome.name, x + 18, y)
            self.bar(x + 142, y + 5, 76, 9, n / total, biome.food.color)
            self.text(str(n), x + 228, y)
            y += 19
        return y

    def draw_history(self, x: int, y: int) -> None:
        h = self.eco.history
        y = self.title("History: pop (white), limbs (purple)", x, y)
        box = pygame.Rect(x, y, COLUMN_WIDTH, 96)
        pygame.draw.rect(self.screen, BAR_BG, box)
        points = h[-120:]
        if len(points) < 2:
            return
        for key, colour in (("population", (235, 235, 240)), ("mean_limbs", analytics.CLASSES["limbs"][1])):
            values = [p.get(key, 0.0) for p in points]
            top = max(max(values), 1e-9)
            pts = [(box.x + i * box.w / (len(values) - 1), box.bottom - 4 - (v / top) * (box.h - 8)) for i, v in enumerate(values)]
            pygame.draw.lines(self.screen, colour, False, pts, 2)
            self.text(f"{values[-1]:.1f} (max {top:.0f})" if key == "population" else f"{values[-1]:.2f}",
                      box.x + (4 if key == "population" else 150), box.y + 2, self.f_small, colour)

    def draw_selected(self, x: int, y: int) -> int:
        eco = self.eco
        y = self.title("Selected creature", x, y)
        if self.selected is None or self.selected not in eco.records:
            return self.text("click a creature to inspect it", x, y, self.f_small, DIM) + 120
        rec = eco.records[self.selected]
        c = eco.creatures.get(self.selected)
        label, colour = analytics.CLASSES[rec.trait_class]

        y = self.text(f"#{rec.id}   line #{rec.founder_id}   gen {rec.generation}", x, y)
        pygame.draw.rect(self.screen, colour, (x, y + 3, 12, 12))
        y = self.text(f"{label}  (z {rec.specialization:+.1f})", x + 18, y)
        if c is None or not c.alive:
            cause = rec.death_cause or "dead"
            y = self.text(f"DIED: {cause} at t={rec.death_time or 0:.0f}s in {rec.death_biome}", x, y, self.f_small, (230, 120, 100))
        if c is not None:
            y = self.text(f"energy {c.energy:.0f} / {c.energy_capacity:.0f}", x, y, self.f_small, DIM)
            self.bar(x, y, COLUMN_WIDTH, 8, c.energy_fraction, OK if c.energy_fraction > 0.3 else (230, 110, 90))
            y += 12
            mature = min(c.age / eco.cfg.maturity_age, 1.0)
            y = self.text(f"age {c.age:.0f} s   {'mature' if mature >= 1 else 'growing up'}", x, y, self.f_small, DIM)
            self.bar(x, y, COLUMN_WIDTH, 6, c.age / eco.cfg.max_age, (150, 150, 170))
            y += 10

        y = self.text("traits (vs ordinary creature)", x, y + 2, self.f_small, DIM)
        for name, level in zip(analytics.TRAIT_NAMES, analytics.trait_levels(rec.traits)):
            self.text(name, x, y, self.f_small)
            self.bar(x + 62, y + 3, 150, 8, level, analytics.CLASSES[name][1])
            value = rec.traits[analytics.TRAIT_NAMES.index(name)]
            shown = f"{value / 1000:.0f}k" if name == "power" else f"{value:.0f}" if name == "size" else f"{value:.1f}"
            self.text(shown, x + 218, y, self.f_small, DIM)
            y += 16

        y = self.text(f"litter size {rec.clutch}   kids so far {rec.offspring}", x, y + 3)
        if c is not None:
            y = self.text(f"speed {c.speed:.0f} px/s   path {c.path_length:.0f} px", x, y, self.f_small)
            y = self.text(f"in {eco.engine.biome_at(*c.position).name}", x, y, self.f_small, DIM)
            diet = c.diet
            total = sum(diet.values())
            y = self.text("diet (energy eaten)" + ("" if total else ": nothing yet"), x, y, self.f_small, DIM)
            if total:
                bx = x
                for kind, amount in diet.items():
                    w = int(COLUMN_WIDTH * amount / total)
                    colour_food = next(b.food.color for b in eco.engine.config.biomes if b.food.name == kind)
                    pygame.draw.rect(self.screen, colour_food, (bx, y, w, 8))
                    bx += w
                y += 10
                y = self.text("  ".join(f"{k} {v:.0f}" for k, v in diet.items()), x, y, self.f_small, DIM)
            y = self.text("muscles (live)", x, y + 2, self.f_small, DIM)
            for i, level in enumerate(c.activity[1:]):
                self.bar(x + i * 36, y, 30, 8, level, (200, 160, 230))
            y += 14
        return y

    def draw_scorecard(self, x: int, y: int) -> None:
        eco = self.eco
        if eco.time - self._card_time >= 1.0 or not self._card_cache:
            self._card_cache, self._card_time = eco.scorecard(), eco.time
        y = self.title("Scorecard (for watching only)", x, y)
        for criterion, rows in self._card_cache.items():
            y = self.text(criterion, x, y, self.f_small, (190, 196, 210))
            line = "   ".join(f"{who} {value}" for who, value in rows) or "-"
            y = self.text(line, x + 8, y, self.f_small, DIM)

    def draw_prompt(self) -> None:
        if self.prompt is None:
            return
        rect = pygame.Rect(self.width * 0.12, self.height * 0.14, self.width * 0.76, self.height * 0.72)
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 120))
        self.screen.blit(overlay, (0, 0))
        pygame.draw.rect(self.screen, PANEL_BG, rect)
        pygame.draw.rect(self.screen, LINE, rect, 2)
        self.text(self.prompt["title"], int(rect.x + 18), int(rect.y + 12), self.f_title)
        for i, field in enumerate(self.prompt["fields"]):
            label = field["label"]
            value = field["value"]
            y = rect.y + 60 + i * 52
            color = OK if i == self.prompt["index"] else TEXT
            self.text(f"{label}:", int(rect.x + 18), int(y), self.f_text, color)
            box = pygame.Rect(rect.x + 18, y + 22, rect.width - 36, 28)
            pygame.draw.rect(self.screen, BACKGROUND, box)
            pygame.draw.rect(self.screen, LINE, box, 1)
            self.text(value[:80], int(box.x + 8), int(box.y + 4), self.f_text, TEXT)
        self.text("TAB / ↑ / ↓ to move   ENTER to save   ESC to cancel", int(rect.x + 18), int(rect.bottom - 22), self.f_small, DIM)

    def draw_archive(self) -> None:
        if self.archive_browser is None:
            return
        rect = pygame.Rect(self.width * 0.08, self.height * 0.08, self.width * 0.84, self.height * 0.84)
        overlay = pygame.Surface((self.width, self.height), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 130))
        self.screen.blit(overlay, (0, 0))
        pygame.draw.rect(self.screen, PANEL_BG, rect)
        pygame.draw.rect(self.screen, LINE, rect, 2)
        self.text("Experiment Archive", int(rect.x + 18), int(rect.y + 12), self.f_title)
        self.text(f"Search: {self.archive_browser['query']}", int(rect.x + 18), int(rect.y + 42), self.f_small, DIM)
        items = self.archive.search_experiments(self.archive_browser["query"])
        self.archive_browser["items"] = items
        if not items:
            self.text("No experiments found.", int(rect.x + 18), int(rect.y + 72), self.f_text)
            self.text("Type a title or ID and press Enter.", int(rect.x + 18), int(rect.y + 96), self.f_small, DIM)
            return
        start = max(0, min(self.archive_browser["selected"], len(items) - 1))
        self.archive_browser["selected"] = start
        limit = 10
        for offset in range(min(limit, len(items))):
            index = start + offset
            if index >= len(items):
                break
            exp = items[index]
            y = rect.y + 70 + offset * 42
            selected = index == start
            rect_bg = pygame.Rect(rect.x + 12, y, rect.width - 24, 36)
            pygame.draw.rect(self.screen, (44, 48, 58) if selected else (29, 31, 38), rect_bg)
            title = f"{exp.experiment_id}  {exp.title}"
            self.text(title[:64], int(rect.x + 18), int(y + 8), self.f_text, TEXT)
            self.text(f"{exp.status} | {exp.created_at[:10]} | obs {len(exp.manual_observations)} | hist {len(exp.history_data)}", int(rect.x + 18), int(y + 22), self.f_small, DIM)
        detail = self.archive_browser.get("detail")
        if detail is not None:
            y = rect.bottom - 150
            pygame.draw.rect(self.screen, BACKGROUND, (rect.x + 12, y, rect.width - 24, 120))
            self.text(f"Selected: {detail.experiment_id}  {detail.title}", int(rect.x + 22), int(y + 8), self.f_text)
            self.text(f"Status: {detail.status}   Updated: {detail.updated_at}", int(rect.x + 22), int(y + 28), self.f_small, DIM)
            self.text(f"Observations: {len(detail.manual_observations)}   History rows: {len(detail.history_data)}", int(rect.x + 22), int(y + 46), self.f_small, DIM)
            self.text("R: report   M: markdown   A: AI   C: CSV   O: overview   ESC: close", int(rect.x + 22), int(y + 92), self.f_small, DIM)
        else:
            self.text("ENTER to open  R report  M markdown  A AI  C csv  O overview  ESC close", int(rect.x + 18), int(rect.bottom - 18), self.f_small, DIM)

    # -- loop ----------------------------------------------------------------------------------------------- #

    def draw(self) -> None:
        self.draw_arena()
        self.draw_panel()
        if self.prompt is not None:
            self.draw_prompt()
        elif self.archive_browser is not None:
            self.draw_archive()
        if self.eco.extinct:
            msg = self.f_title.render("EXTINCT - press R to restart or G for a new world", True, (240, 120, 100))
            self.screen.blit(msg, msg.get_rect(center=(self.view_w // 2, self.height // 2)))

    def run(self) -> None:
        try:
            while self.running:
                frame_seconds = self.clock.tick(FPS) / 1000.0
                self.handle_events()
                self.update(frame_seconds)
                self.draw()
                if not self.headless:
                    pygame.display.flip()
        finally:
            self.shutdown()


def build_world_from_args(k: float, n_patches: int, radius: float, speed: float,
                          contrast: float) -> Optional[WorldConfig]:
    """The world chosen on the command line, or None for the default world (BRIEF-002 options)."""
    if k == 1.0 and n_patches == 0:
        return None
    world = with_depletion(default_world(), k)
    if n_patches > 0:
        world = with_patches(world, PatchConfig(n_patches=n_patches, radius=radius, speed=speed, contrast=contrast))
    return world


def main(argv: Optional[List[str]] = None) -> None:
    d = PatchConfig()
    parser = argparse.ArgumentParser(description="EvoLife viewer")
    parser.add_argument("seed", nargs="?", type=int, default=1, help="random seed (default 1)")
    parser.add_argument("--k", type=float, default=1.0, help="local depletion factor (BRIEF-002); 1 = off")
    parser.add_argument("--patches", type=int, default=0, help="drifting fertile patches per biome; 0 = off")
    parser.add_argument("--radius", type=float, default=d.radius, help="patch radius in px")
    parser.add_argument("--speed", type=float, default=d.speed, help="patch drift speed in px/s")
    parser.add_argument("--contrast", type=float, default=d.contrast, help="regrowth speed inside/outside a patch")
    args = parser.parse_args(argv)
    world = build_world_from_args(args.k, args.patches, args.radius, args.speed, args.contrast)
    Viewer(args.seed, world=world).run()


if __name__ == "__main__":
    main()