"""Permissioned connector and device adapter contracts.

No provider account or physical device is activated by defining these interfaces.  Implementations must be
explicitly registered and state-changing operations still pass through the local capability policy.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from core.state_store import StateStore


@dataclass(frozen=True, slots=True)
class Draft:
    connector: str
    kind: str
    target: str
    content: str
    external_id: str = ""


class Connector(Protocol):
    name: str

    def search(self, query: str, *, limit: int = 20) -> list[dict]: ...
    def draft(self, kind: str, target: str, content: str) -> Draft: ...
    def commit(self, draft: Draft) -> dict: ...


class ConnectorRegistry:
    def __init__(self, store: StateStore):
        self.store, self._connectors = store, {}

    def register(self, connector: Connector) -> None:
        self._connectors[connector.name] = connector

    def search(self, name: str, query: str, *, limit: int = 20) -> list[dict]:
        if self.store.permission(f"connector:{name}:read", "deny") not in {"read", "draft", "confirm", "allow"}:
            raise PermissionError("connector read access is disabled")
        return self._connectors[name].search(query, limit=limit)

    def draft(self, name: str, kind: str, target: str, content: str) -> Draft:
        if self.store.permission(f"connector:{name}:write", "deny") not in {"draft", "confirm", "allow"}:
            raise PermissionError("connector drafting is disabled")
        return self._connectors[name].draft(kind, target, content)

    def commit(self, draft: Draft, *, confirmed: bool = False) -> dict:
        mode = self.store.permission(f"connector:{draft.connector}:write", "deny")
        if mode == "deny" or mode == "read" or mode == "draft" or (mode == "confirm" and not confirmed):
            raise PermissionError("explicit approval is required")
        result = self._connectors[draft.connector].commit(draft)
        self.store.record_audit("connector.commit", draft.target, "complete", risk="high",
                                metadata={"connector": draft.connector, "kind": draft.kind})
        return result


class DeviceAdapter(Protocol):
    name: str

    def capabilities(self, device_id: str) -> tuple[str, ...]: ...
    def execute(self, device_id: str, action: str, value=None) -> dict: ...
    def state(self, device_id: str) -> dict: ...


class DeviceController:
    def __init__(self, store: StateStore):
        self.store, self._adapters = store, {}

    def register(self, adapter: DeviceAdapter) -> None:
        self._adapters[adapter.name] = adapter

    def execute(self, adapter_name: str, device_id: str, action: str, *, value=None,
                confirmed: bool = False, dry_run: bool = True) -> dict:
        adapter = self._adapters[adapter_name]
        if action not in adapter.capabilities(device_id):
            raise ValueError("device action is not allowlisted")
        capability = f"device:{adapter_name}:{device_id}:{action}"
        mode = self.store.permission(capability, "deny")
        if mode == "deny" or (mode == "confirm" and not confirmed):
            raise PermissionError("device action is not approved")
        if dry_run:
            return {"dry_run": True, "device": device_id, "action": action, "value": value}
        result = adapter.execute(device_id, action, value)
        observed = adapter.state(device_id)
        self.store.record_audit("device.execute", device_id, "complete", risk="high",
                                metadata={"adapter": adapter_name, "action": action})
        return {"result": result, "verified_state": observed}

