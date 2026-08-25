from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SkillDoc:
    name: str
    version: str
    content: str
    routes: tuple[str, ...]
    keywords: tuple[str, ...]
    priority: int


class SkillManager:
    def __init__(self, root_dir: str, max_prompt_chars: int = 5000):
        self.root_dir = Path(root_dir)
        self.max_prompt_chars = max(0, int(max_prompt_chars))
        self._skills: list[SkillDoc] = []

    def load(self) -> None:
        self._skills = []
        if not self.root_dir.exists():
            return
        for path in sorted(self.root_dir.glob("**/SKILL.md")):
            skill = _load_skill(path)
            if skill:
                self._skills.append(skill)

    def candidate_manifest(self, route: str) -> list[dict[str, Any]]:
        """Return route-compatible metadata; it never makes a semantic selection."""
        return [
            {
                "skill_id": skill.name,
                "name": skill.name,
                "version": skill.version,
                "routes": list(skill.routes),
                "priority": skill.priority,
                "content_summary": _summary(skill.content),
            }
            for skill in self._route_candidates(route)
        ]

    def render_selected(self, skill_ids: list[str]) -> str:
        """Render only IDs selected and validated by the LLM contract."""
        by_id = {skill.name: skill for skill in self._skills}
        selected = [by_id[skill_id] for skill_id in skill_ids if skill_id in by_id]
        prompt = "\n\n".join(
            f"[{skill.name}@{skill.version}]\n{skill.content.strip()}" for skill in selected if skill.content.strip()
        )
        if self.max_prompt_chars and len(prompt) > self.max_prompt_chars:
            return prompt[: self.max_prompt_chars]
        return prompt

    def summary(self) -> dict[str, Any]:
        return {
            "root_dir": str(self.root_dir),
            "count": len(self._skills),
            "skills": [
                {
                    "name": item.name,
                    "version": item.version,
                    "routes": list(item.routes),
                    "keywords": list(item.keywords),
                }
                for item in self._skills
            ],
        }

    def _route_candidates(self, route: str) -> list[SkillDoc]:
        return sorted((skill for skill in self._skills if _matches_route(skill, route)), key=_skill_sort_key)


def _load_skill(path: Path) -> SkillDoc | None:
    text = path.read_text(encoding="utf-8")
    meta, body = _split_frontmatter(text)
    name = str(meta.get("name") or path.parent.name or path.stem)
    version = str(meta.get("version") or "1.0.0")
    routes = _csv(meta.get("routes"))
    keywords = _csv(meta.get("keywords"))
    priority = _priority(meta.get("priority"))
    content = body.strip()
    if not content:
        return None
    return SkillDoc(
        name=name,
        version=version,
        content=content,
        routes=tuple(routes),
        keywords=tuple(keywords),
        priority=priority,
    )


def _split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    stripped = text.lstrip()
    if not stripped.startswith("---"):
        return {}, text
    parts = stripped.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta_text, body = parts[1], parts[2]
    meta: dict[str, str] = {}
    for line in meta_text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip()
    return meta, body


def _csv(value: Any) -> list[str]:
    if value is None:
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def _priority(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 100


def _skill_sort_key(skill: SkillDoc) -> tuple[int, str]:
    return skill.priority, skill.name


def _matches_route(skill: SkillDoc, route: str) -> bool:
    return not skill.routes or route in skill.routes or "*" in skill.routes


def _summary(content: str, limit: int = 320) -> str:
    normalized = " ".join(content.split())
    return normalized[:limit]


__all__ = ["SkillDoc", "SkillManager"]
