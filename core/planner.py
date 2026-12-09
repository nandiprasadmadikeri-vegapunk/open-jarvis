"""Verified local action-plan execution with approval, idempotency and rollback hooks.

The engine has no shell, network, connector or device action by default.  A feature must register a narrow action
handler explicitly; unregistered or manual steps remain plans and cannot silently become side effects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from core.state_store import StateStore


Check = Callable[[dict], bool | tuple[bool, str]]
Run = Callable[[dict, str], Any]
Verify = Callable[[dict, Any, str], bool | tuple[bool, str]]
Rollback = Callable[[dict, Any, str], bool | tuple[bool, str]]


@dataclass(frozen=True, slots=True)
class PlanAction:
    check: Check
    run: Run
    verify: Verify
    rollback: Rollback | None = None


class PlanExecutionError(RuntimeError):
    def __init__(self, message: str, plan: dict | None = None):
        super().__init__(message)
        self.plan = plan


def _result(value: bool | tuple[bool, str], default: str) -> tuple[bool, str]:
    if isinstance(value, tuple):
        return bool(value[0]), str(value[1]).strip()
    return bool(value), default if value else ""


class PlanExecutor:
    def __init__(self, store: StateStore):
        self.store, self.actions = store, {}

    def register(self, name: str, action: PlanAction) -> None:
        name = name.strip()
        if not name or name == "manual":
            raise ValueError("an executable action name is required")
        self.actions[name] = action

    def approve(self, plan_id: str, *, confirmed: bool = False) -> dict:
        if not confirmed:
            raise PermissionError("explicit plan approval is required")
        return self.store.approve_plan(plan_id)

    def preview(self, plan_id: str) -> dict:
        plan = self.store.plan(plan_id)
        if not plan:
            raise ValueError("unknown plan")
        checks = []
        for step in plan["steps"]:
            registered = step["action"] in self.actions
            approval_required = bool(step["requires_approval"] or step["risk"] in {"high", "irreversible"})
            checks.append({
                "id": step["id"], "ordinal": step["ordinal"], "action": step["action"],
                "registered": registered, "approval_required": approval_required,
                "approved": bool(step["approved"]), "status": step["status"],
            })
        issues = [
            f"step {item['ordinal']} action {item['action'] or 'manual'} is not registered"
            for item in checks if not item["registered"] and item["status"] != "complete"
        ]
        return {"plan_id": plan_id, "ready": not issues and bool(checks), "issues": issues, "steps": checks}

    def execute(self, plan_id: str, *, approved_steps: set[str] | None = None,
                rollback_on_failure: bool = True) -> dict:
        plan = self.store.plan(plan_id)
        if not plan:
            raise ValueError("unknown plan")
        if plan["status"] == "complete":
            return plan
        if plan["status"] != "approved" or plan["approval"] != "approved":
            raise PermissionError("the plan has not been explicitly approved")
        preview = self.preview(plan_id)
        if not preview["ready"]:
            raise PlanExecutionError("; ".join(preview["issues"]) or "plan has no steps", plan)
        approved_steps = approved_steps or set()
        for item in preview["steps"]:
            if item["approval_required"] and not (item["approved"] or item["id"] in approved_steps):
                raise PermissionError(f"explicit approval is required for step {item['ordinal']}")
        for step_id in approved_steps:
            if any(step["id"] == step_id for step in plan["steps"]):
                self.store.approve_plan_step(step_id)

        self.store.set_plan_status(plan_id, "running")
        executed: list[tuple[dict, PlanAction, Any]] = []
        current: dict | None = None
        try:
            for current in self.store.plan(plan_id)["steps"]:
                if current["status"] == "complete":
                    continue
                action = self.actions[current["action"]]
                ok, reason = _result(action.check(current["input"]), "precondition verified")
                if not ok:
                    raise PlanExecutionError(reason or f"precondition failed for step {current['ordinal']}")
                self.store.update_plan_step(current["id"], status="running", evidence=reason)
                # If a previous attempt reached the action, reuse its persisted output and only verify it.  The
                # handler still receives a stable idempotency key on a first attempt for provider-side deduplication.
                if current.get("executed_at") is not None:
                    output = current["output"]
                else:
                    output = action.run(current["input"], current["idempotency_key"])
                    self.store.update_plan_step(current["id"], status="verifying", output=output)
                executed.append((current, action, output))
                verified, evidence = _result(
                    action.verify(current["input"], output, current["expected"]), "handler verified outcome",
                )
                if not verified or not evidence:
                    raise PlanExecutionError(evidence or f"verification failed for step {current['ordinal']}")
                self.store.update_plan_step(current["id"], status="complete", evidence=evidence, output=output)
                self.store.record_audit(
                    "plan.step", current["id"], "complete", risk=current["risk"],
                    metadata={"plan_id": plan_id, "action": current["action"], "evidence": evidence[:500]},
                )
            self.store.set_plan_status(plan_id, "complete")
            return self.store.plan(plan_id)
        except Exception as exc:
            if current:
                self.store.update_plan_step(current["id"], status="failed", evidence=str(exc)[:1200])
            rolled_back = False
            if rollback_on_failure:
                for step, action, output in reversed(executed):
                    if not step["rollback"] or action.rollback is None:
                        continue
                    ok, evidence = _result(
                        action.rollback(step["input"], output, step["rollback"]), "rollback verified",
                    )
                    if ok:
                        rolled_back = True
                        self.store.update_plan_step(step["id"], status="rolled_back", evidence=evidence)
            self.store.set_plan_status(plan_id, "rolled_back" if rolled_back else "failed")
            self.store.record_audit(
                "plan.execute", plan_id, "rolled_back" if rolled_back else "failed",
                risk=plan["risk"], metadata={"error": str(exc)[:500]},
            )
            raise PlanExecutionError(str(exc), self.store.plan(plan_id)) from exc
