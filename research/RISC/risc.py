"""RISC reference primitives: versioned, lineage-checked state manifests."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from threading import RLock
from typing import Mapping
from types import MappingProxyType

@dataclass(frozen=True)
class Component:
    epoch: int
    content_hash: str
    schema_hash: str
    parent_hash: str | None = None
    def validate(self) -> None:
        if self.epoch < 0: raise ValueError("negative component epoch")
        for name, value in (("content_hash", self.content_hash), ("schema_hash", self.schema_hash)):
            if not value: raise ValueError(f"empty {name}")

@dataclass(frozen=True)
class Manifest:
    topology_epoch: int
    components: Mapping[str, Component]
    parent_manifest_hash: str | None = None
    def __post_init__(self) -> None:
        # A frozen dataclass does not freeze the caller-owned mapping.
        object.__setattr__(self, "components", MappingProxyType(dict(self.components)))
    def __reduce__(self):
        # mappingproxy itself is not pickleable; reconstruct a frozen snapshot.
        return (type(self), (self.topology_epoch, dict(self.components), self.parent_manifest_hash))
    def canonical(self) -> str:
        payload = {"topology_epoch": self.topology_epoch,
                   "parent_manifest_hash": self.parent_manifest_hash,
                   "components": {k: {"epoch": v.epoch, "content_hash": v.content_hash,
                                      "schema_hash": v.schema_hash, "parent_hash": v.parent_hash}
                                  for k, v in sorted(self.components.items())}}
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))
    @property
    def digest(self) -> str:
        return hashlib.sha256(self.canonical().encode()).hexdigest()
    def validate(self) -> None:
        if self.topology_epoch < 0: raise ValueError("negative topology epoch")
        if not self.components: raise ValueError("manifest must contain components")
        for name, component in self.components.items():
            if not name: raise ValueError("empty component name")
            component.validate()

class ManifestStore:
    """Strict linearizable reference store; production needs transactional storage/CAS."""
    def __init__(self, initial: Manifest):
        initial.validate()
        if initial.parent_manifest_hash is not None: raise ValueError("initial manifest cannot have a parent")
        self._current = initial
        self._lock = RLock()
    @property
    def current(self) -> Manifest:
        with self._lock:
            return self._current
    def apply(self, candidate: Manifest) -> str:
        candidate.validate()
        with self._lock:
            return self._apply_locked(candidate)
    def _apply_locked(self, candidate: Manifest) -> str:
        current = self._current
        result = validate_transition(current, candidate)
        if result == "APPLIED":
            self._current = candidate
        return result

def validate_transition(current: Manifest, candidate: Manifest) -> str:
    """Validate a transition without mutating either immutable manifest."""
    current.validate()
    candidate.validate()
    if candidate.digest == current.digest: return "IDEMPOTENT"
    if candidate.parent_manifest_hash != current.digest: return "STALE_OR_FORKED_LINEAGE"
    if candidate.topology_epoch < current.topology_epoch: return "STALE_TOPOLOGY"
    if set(candidate.components) != set(current.components) and candidate.topology_epoch <= current.topology_epoch:
        return "TOPOLOGY_EPOCH_REQUIRED"
    removed = set(current.components) - set(candidate.components)
    added = set(candidate.components) - set(current.components)
    schema_changed = any(
        name in candidate.components and candidate.components[name].schema_hash != old.schema_hash
        for name, old in current.components.items()
    )
    topology_changed = bool(removed or added or schema_changed)
    if topology_changed and candidate.topology_epoch <= current.topology_epoch:
        return "TOPOLOGY_EPOCH_REQUIRED"
    for name in added:
        new = candidate.components[name]
        if new.epoch != 0 or new.parent_hash is not None:
            return f"NEW_COMPONENT_MUST_START_FRESH:{name}"
    for name, old in current.components.items():
        new = candidate.components.get(name)
        if new is None: continue
        if new.schema_hash != old.schema_hash:
            if new.epoch != 0 or new.parent_hash is not None:
                return f"SCHEMA_CHANGE_MUST_RESET_COMPONENT:{name}"
            continue
        if new.content_hash == old.content_hash:
            if new.epoch != old.epoch:
                return f"EPOCH_CHANGED_WITHOUT_CONTENT_CHANGE:{name}"
            if new.parent_hash != old.parent_hash:
                return f"PARENT_CHANGED_WITHOUT_CONTENT_CHANGE:{name}"
        else:
            if new.epoch <= old.epoch:
                return f"NON_MONOTONIC_COMPONENT_EPOCH:{name}"
            if new.parent_hash != old.content_hash:
                return f"BROKEN_COMPONENT_LINEAGE:{name}"
    return "APPLIED"
