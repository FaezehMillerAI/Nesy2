"""Concept hierarchy and reasoning logic (Ticket A2-04 / docs/03 §3.7).

Follows CheXpert ontological subsumption:
- Negating a parent negates its children (e.g. ¬Lung Opacity → ¬Consolidation).
- Asserting a child asserts its parent (e.g. Consolidation → Lung Opacity).
- Negating a child says nothing about the parent.
"""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

log = logging.getLogger("nesyv.kb.hierarchy")


class ConceptHierarchy:
    """Manages concept inheritance and subsumption relationships."""

    def __init__(self, kb_config_path: Path | str | None = None) -> None:
        self.config_path = Path(kb_config_path or "configs/kb.yaml")
        self.parent_to_children: dict[str, list[str]] = {}
        self.child_to_parents: dict[str, set[str]] = {}
        self.image_checkable: set[str] = set()

        self._load_hierarchy()

    def _load_hierarchy(self) -> None:
        if self.config_path.exists():
            with open(self.config_path, encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            self.parent_to_children = data.get("hierarchy", {}) or {}
            self.image_checkable = set(data.get("image_checkable", []) or [])

            # Invert hierarchy
            for parent, children in self.parent_to_children.items():
                for child in children:
                    if child not in self.child_to_parents:
                        self.child_to_parents[child] = set()
                    self.child_to_parents[child].add(parent)

    def is_ancestor(self, ancestor: str, concept: str) -> bool:
        """Return True if ancestor is an ancestor of concept."""
        if ancestor == concept:
            return False
        curr_parents = self.child_to_parents.get(concept, set())
        if ancestor in curr_parents:
            return True
        for p in curr_parents:
            if self.is_ancestor(ancestor, p):
                return True
        return False

    def is_descendant(self, descendant: str, concept: str) -> bool:
        """Return True if descendant is a descendant of concept."""
        return self.is_ancestor(concept, descendant)

    def get_ancestors(self, concept: str) -> set[str]:
        """Return all transitive ancestor concepts."""
        ancestors = set()
        for p in self.child_to_parents.get(concept, set()):
            ancestors.add(p)
            ancestors.update(self.get_ancestors(p))
        return ancestors

    def get_descendants(self, concept: str) -> set[str]:
        """Return all transitive descendant concepts."""
        descendants = set()
        for c in self.parent_to_children.get(concept, []):
            descendants.add(c)
            descendants.update(self.get_descendants(c))
        return descendants
