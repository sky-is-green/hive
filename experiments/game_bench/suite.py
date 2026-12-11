"""Frozen Game Bench v2 suite.

The suite is deliberately minimal: A0 is a short task brief; A1 is the same
brief plus one short code example.  The benchmark measures the model, so the
prompt must not become a hidden design document.  Every prompt is hashed and
reported; changing a prompt means bumping the task version and rerunning every
cell that will be compared.

Layout::

    suite/<family>/family.json
    suite/<family>/brief.md          # {{EXAMPLE_SECTION}} placeholder
    suite/<family>/example.html      # A1 only
    suite/<family>/rubric.md
    suite/<family>/a0/task.json
    suite/<family>/a1/task.json
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

HERE = Path(__file__).resolve().parent
SUITE_ROOT = HERE / "suite"
SUITE_VERSION = 2
LEVELS = ("A0", "A1")
EXAMPLE_PLACEHOLDER = "{{EXAMPLE_SECTION}}"
CHECKER_KEYS = ("move_key", "action_key", "action_field", "effect")


class SuiteError(ValueError):
    """The suite package is malformed or a frozen task cannot be loaded."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SuiteError(f"cannot read {path}: {exc}") from exc


def _example_section(example: str) -> str:
    return (
        "\n\n## One minimal example\n\n"
        "This is a starting point, not a finished game.\n\n"
        "```html\n" + example.rstrip() + "\n```\n"
    )


@dataclass(frozen=True)
class Task:
    id: str
    family: str
    level: str
    title: str
    prompt: str
    brief_without_example: str
    checker: dict
    max_tokens: int
    temperature: float
    required_disciplines: tuple[str, ...]
    family_title: str
    brief_sha256: str
    example_sha256: str
    prompt_sha256: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "prompt_sha256", _sha(self.prompt))

    @property
    def provided(self) -> list[str]:
        return ["brief"] if self.level == "A0" else ["brief", "example"]

    def to_spec(self) -> dict:
        """The shape the existing runner/checker already understands."""
        return {
            **self.checker,
            "id": self.id,
            "family": self.family,
            "level": self.level,
            "assistance": self.level,
            "title": self.title,
            "prompt": self.prompt,
            "provided": self.provided,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "required_disciplines": list(self.required_disciplines),
        }

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "family": self.family,
            "level": self.level,
            "title": self.title,
            "prompt_sha256": self.prompt_sha256,
            "brief_sha256": self.brief_sha256,
            "example_sha256": self.example_sha256,
            "provided": self.provided,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "checker": dict(self.checker),
        }


@dataclass
class Family:
    name: str
    title: str
    description: str
    required_disciplines: tuple[str, ...]
    rubric_path: Path
    tasks: dict[str, Task] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "required_disciplines": list(self.required_disciplines),
            "tasks": [task.to_dict() for task in self.tasks.values()],
        }


class Suite:
    def __init__(self, root: Path | str = SUITE_ROOT) -> None:
        self.root = Path(root)
        self.families: dict[str, Family] = {}

    def load(self) -> "Suite":
        self.families = {}
        if not self.root.is_dir():
            raise SuiteError(f"suite directory not found: {self.root}")
        for family_dir in sorted(p for p in self.root.iterdir() if p.is_dir()):
            if family_dir.name.startswith((".", "_")):
                continue
            self.families[family_dir.name] = self._load_family(family_dir)
        if not self.families:
            raise SuiteError(f"suite has no families under {self.root}")
        return self

    def _load_family(self, family_dir: Path) -> Family:
        meta_path = family_dir / "family.json"
        if not meta_path.is_file():
            raise SuiteError(f"{family_dir.name}: missing family.json")
        try:
            meta = json.loads(_read(meta_path))
        except json.JSONDecodeError as exc:
            raise SuiteError(f"{meta_path}: invalid JSON: {exc}") from exc
        name = str(meta.get("name") or family_dir.name)
        if name != family_dir.name:
            raise SuiteError(f"{family_dir.name}: family name {name!r} does not match directory")
        brief = _read(family_dir / "brief.md")
        if EXAMPLE_PLACEHOLDER not in brief:
            raise SuiteError(f"{family_dir.name}: brief.md lacks {EXAMPLE_PLACEHOLDER}")
        brief_without_example = brief.replace(EXAMPLE_PLACEHOLDER, "").rstrip() + "\n"
        rubric = family_dir / "rubric.md"
        if not rubric.is_file():
            raise SuiteError(f"{family_dir.name}: missing rubric.md")
        family = Family(
            name=name,
            title=str(meta.get("title") or name),
            description=str(meta.get("description") or ""),
            required_disciplines=tuple(meta.get("required_disciplines") or ()),
            rubric_path=rubric,
        )
        for level in LEVELS:
            task_dir = family_dir / level.lower()
            task_path = task_dir / "task.json"
            if not task_path.is_file():
                raise SuiteError(f"{family_dir.name}/{level}: missing task.json")
            try:
                raw = json.loads(_read(task_path))
            except json.JSONDecodeError as exc:
                raise SuiteError(f"{task_path}: invalid JSON: {exc}") from exc
            task = self._load_task(family, family_dir, level, task_dir, raw, brief,
                                   brief_without_example)
            family.tasks[task.id] = task
        return family

    def _load_task(self, family: Family, family_dir: Path, level: str,
                   task_dir: Path, raw: dict, brief: str,
                   brief_without_example: str) -> Task:
        tid = str(raw.get("id") or "")
        if not tid:
            raise SuiteError(f"{task_dir}: task id is required")
        if raw.get("family") != family.name or raw.get("level") != level:
            raise SuiteError(f"{task_dir}: family/level must be {family.name}/{level}")
        example_rel = raw.get("example")
        if level == "A0" and example_rel:
            raise SuiteError(f"{tid}: A0 must not have an example")
        if level == "A1" and not example_rel:
            raise SuiteError(f"{tid}: A1 must name an example file")
        example = ""
        example_sha = ""
        if example_rel:
            example_path = family_dir / str(example_rel)
            if not example_path.is_file():
                raise SuiteError(f"{tid}: missing example {example_path}")
            example = _read(example_path)
            if not example.strip():
                raise SuiteError(f"{tid}: example is empty")
            example_sha = _sha(example)
        section = _example_section(example) if example else ""
        prompt = brief.replace(EXAMPLE_PLACEHOLDER, section).rstrip() + "\n"
        checker = raw.get("checker")
        if not isinstance(checker, dict):
            raise SuiteError(f"{tid}: checker must be an object")
        missing = [key for key in CHECKER_KEYS if not checker.get(key)]
        if missing:
            raise SuiteError(f"{tid}: checker lacks {', '.join(missing)}")
        max_tokens = int(raw.get("max_tokens") or 0)
        if max_tokens <= 0:
            raise SuiteError(f"{tid}: max_tokens must be positive")
        temperature = float(raw.get("temperature", 0.7))
        if not 0.0 <= temperature <= 2.0:
            raise SuiteError(f"{tid}: temperature must be 0..2")
        return Task(
            id=tid,
            family=family.name,
            level=level,
            title=str(raw.get("title") or tid),
            prompt=prompt,
            brief_without_example=brief_without_example,
            checker=dict(checker),
            max_tokens=max_tokens,
            temperature=temperature,
            required_disciplines=family.required_disciplines,
            family_title=family.title,
            brief_sha256=_sha(brief),
            example_sha256=example_sha,
        )

    # -- queries -----------------------------------------------------------
    def tasks(self) -> list[Task]:
        return [task for family in self.families.values()
                for task in family.tasks.values()]

    def select(self, *, family: Optional[str] = None,
               level: Optional[str] = None,
               task_id: Optional[str] = None) -> list[Task]:
        rows = self.tasks()
        if family:
            rows = [task for task in rows if task.family == family]
        if level:
            rows = [task for task in rows if task.level.upper() == level.upper()]
        if task_id:
            rows = [task for task in rows if task.id == task_id]
        return rows

    def manifest(self) -> dict:
        return {
            "suite_version": SUITE_VERSION,
            "task_count": len(self.tasks()),
            "tasks": [task.to_dict() for task in self.tasks()],
            "families": {
                name: {
                    "title": family.title,
                    "description": family.description,
                    "tasks": [task.to_dict() for task in family.tasks.values()],
                }
                for name, family in self.families.items()
            },
        }

    def validate(self) -> list[str]:
        errors: list[str] = []
        seen: set[str] = set()
        for family in self.families.values():
            if not family.required_disciplines:
                errors.append(f"{family.name}: required_disciplines is empty")
            a0 = next((task for task in family.tasks.values()
                       if task.level == "A0"), None)
            a1 = next((task for task in family.tasks.values()
                       if task.level == "A1"), None)
            if a0 is None or a1 is None:
                errors.append(f"{family.name}: needs one A0 and one A1 task")
                continue
            example = _read(self.root / family.name / "example.html")
            if a1.prompt.replace(_example_section(example), "") != a0.prompt:
                errors.append(f"{family.name}: A0/A1 prompts differ outside the example")
            for task in family.tasks.values():
                if task.id in seen:
                    errors.append(f"duplicate task id: {task.id}")
                seen.add(task.id)
                if EXAMPLE_PLACEHOLDER in task.prompt:
                    errors.append(f"{task.id}: prompt still contains the example placeholder")
                if task.level == "A0" and task.example_sha256:
                    errors.append(f"{task.id}: A0 must not render an example")
                if task.level == "A1" and not task.example_sha256:
                    errors.append(f"{task.id}: A1 has no example hash")
        return errors
        return errors


def load_suite(root: Path | str = SUITE_ROOT) -> Suite:
    return Suite(root).load()


def select_specs(tasks: Iterable[Task]) -> list[dict]:
    return [task.to_spec() for task in tasks]
