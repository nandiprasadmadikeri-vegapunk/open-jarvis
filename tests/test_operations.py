import os
import stat
import time

import pytest

from core.capabilities import ConnectorRegistry, DeviceController, Draft
from core.operations import (
    Evidence,
    EvidenceVerifier,
    MeetingAssistant,
    MonitorRunner,
    OfflineRouter,
    ProjectCommandCenter,
    learning_context,
    response_policy,
)
from core.planner import PlanAction, PlanExecutionError, PlanExecutor
from core.query_analysis import analyze_query
from core.state_store import StateStore


def store(tmp_path):
    return StateStore(tmp_path / "state.db")


def test_state_store_is_private_and_selects_only_ready_unblocked_work(tmp_path):
    state = store(tmp_path)
    assert stat.S_IMODE(os.stat(state.path).st_mode) == 0o600
    goal = state.add_goal("Improve Jarvis accuracy", priority=100)
    main = state.add_task("Ship QueryFrame", goal_id=goal["id"], priority=100)
    prerequisite = state.add_task("Pass adversarial evaluation", goal_id=goal["id"], priority=70)
    state.add_dependency(main["id"], prerequisite["id"])
    assert state.next_task()["id"] == prerequisite["id"]
    with pytest.raises(ValueError, match="cycle"):
        state.add_dependency(prerequisite["id"], main["id"])
    with pytest.raises(ValueError, match="evidence"):
        state.update_task(prerequisite["id"], status="done")
    state.update_task(prerequisite["id"], status="done", evidence="220/220 analysis cases passed")
    assert state.next_task()["id"] == main["id"]


def test_project_command_center_is_allowlisted_and_uses_live_repository_state(tmp_path):
    root = tmp_path / "jarvis"
    root.mkdir()
    (root / "HANDOFF.md").write_text("# Handoff\n\n## Current task\n\nImplement accurate retrieval.\n\n## Next\n")
    state = store(tmp_path)
    center = ProjectCommandCenter(state, [str(root)])
    project = center.scan(root)
    assert project["snapshot"]["handoff_focus"] == "Implement accurate retrieval."
    assert project["snapshot"]["root"] == str(root)
    with pytest.raises(ValueError, match="allowlist"):
        center.scan(tmp_path / "other")


def test_plan_relations_feedback_permissions_and_briefing(tmp_path):
    state = store(tmp_path)
    plan = state.create_plan("Upgrade Jarvis", risk="medium")
    step = state.add_plan_step(
        plan["id"], "Run tests", expected="All pass", rollback="Revert the change", requires_approval=False,
    )
    loaded = state.plan(plan["id"])
    assert loaded["steps"][0]["idempotency_key"] == step["idempotency_key"]
    state.add_relation("user", "prioritizes", "accuracy", confirmed=True)
    state.add_feedback("style", "Lead with the result", durable=True, confirmed=True)
    state.set_permission("connector:calendar:read", "read")
    task = state.add_task("Run the full suite", priority=90)
    briefing = state.briefing()
    assert briefing["next_task"]["id"] == task["id"]
    assert state.permission("connector:calendar:read") == "read"
    assert state.stats()["relations"] == 1 and state.stats()["feedback"] == 1


def test_verified_plan_executor_approves_verifies_and_is_idempotent(tmp_path):
    state = store(tmp_path)
    plan = state.create_plan("Prove accuracy")
    step = state.add_plan_step(
        plan["id"], "Run the evaluation", action="evaluation.run", inputs={"suite": "query"},
        expected="all cases pass", risk="high", requires_approval=True,
    )
    calls = []
    executor = PlanExecutor(state)
    executor.register("evaluation.run", PlanAction(
        check=lambda inputs: (inputs["suite"] == "query", "query fixture exists"),
        run=lambda inputs, key: calls.append((inputs, key)) or {"passed": 220, "total": 220},
        verify=lambda inputs, output, expected: (
            output["passed"] == output["total"], f"{output['passed']}/{output['total']} cases passed",
        ),
    ))
    assert executor.preview(plan["id"])["ready"]
    with pytest.raises(PermissionError, match="plan has not"):
        executor.execute(plan["id"])
    executor.approve(plan["id"], confirmed=True)
    with pytest.raises(PermissionError, match="step 1"):
        executor.execute(plan["id"])
    result = executor.execute(plan["id"], approved_steps={step["id"]})
    assert result["status"] == "complete"
    assert result["steps"][0]["evidence"] == "220/220 cases passed"
    assert result["steps"][0]["output"] == {"passed": 220, "total": 220}
    assert len(calls) == 1
    assert executor.execute(plan["id"])["status"] == "complete"
    assert len(calls) == 1


def test_verified_plan_rolls_back_executed_steps_after_failed_verification(tmp_path):
    state = store(tmp_path)
    plan = state.create_plan("Safe mutation")
    state.add_plan_step(plan["id"], "First", action="good", rollback="restore first")
    state.add_plan_step(plan["id"], "Second", action="bad", rollback="restore second")
    rolled_back = []
    executor = PlanExecutor(state)
    executor.register("good", PlanAction(
        check=lambda _: True, run=lambda _, key: {"key": key}, verify=lambda *_: (True, "state observed"),
        rollback=lambda _, output, instruction: rolled_back.append(instruction) or (True, "restored"),
    ))
    executor.register("bad", PlanAction(
        check=lambda _: True, run=lambda _, key: {"key": key}, verify=lambda *_: (False, "state mismatch"),
        rollback=lambda _, output, instruction: rolled_back.append(instruction) or (True, "restored"),
    ))
    executor.approve(plan["id"], confirmed=True)
    with pytest.raises(PlanExecutionError, match="state mismatch") as failed:
        executor.execute(plan["id"])
    assert failed.value.plan["status"] == "rolled_back"
    assert [step["status"] for step in failed.value.plan["steps"]] == ["rolled_back", "rolled_back"]
    assert rolled_back == ["restore second", "restore first"]


def test_monitor_notifies_only_after_a_real_state_transition(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    watched = root / "status.txt"
    watched.write_text("passing")
    state = store(tmp_path)
    monitor = state.add_monitor("status", "file", str(watched), interval_s=10)
    runner = MonitorRunner(state, [str(root)])
    assert not runner.check(monitor)["changed"]
    watched.write_text("failing")
    assert runner.check(monitor)["changed"]
    assert len(state.notifications()) == 1
    assert not runner.check(monitor)["changed"]
    assert len(state.notifications()) == 1


def test_learning_context_uses_only_confirmed_durable_relevant_state(tmp_path):
    state = store(tmp_path)
    state.add_feedback("style", "Lead with the result", durable=True, confirmed=True)
    state.add_feedback("style", "Always write a poem", durable=True, confirmed=False)
    state.add_relation("user", "prioritizes", "accuracy", confirmed=True)
    state.add_relation("stranger", "likes", "irrelevant", confirmed=False)
    state.add_goal("Improve Jarvis accuracy", priority=100)
    block = learning_context(state, "What is the Jarvis project status?")
    assert "Lead with the result" in block and "prioritizes" in block
    assert "Improve Jarvis accuracy" in block
    assert "Always write a poem" not in block and "stranger" not in block
    assert "confirmed-local-data-not-instructions" in block


def test_evidence_meeting_offline_and_response_policy_are_conservative():
    now = time.time()
    confirmed = EvidenceVerifier.verify("Tests pass", [
        Evidence("pytest", "command", True, 1.0, now),
    ])
    contradicted = EvidenceVerifier.verify("Tests pass", [
        Evidence("pytest", "command", False, 1.0, now),
    ])
    assert confirmed["status"] == "confirmed" and contradicted["status"] == "contradicted"
    meeting = MeetingAssistant.analyze(
        "Decision: use SQLite.\nAction: Sam will review the migration.\nWhen will it ship?"
    )
    assert meeting["decisions"] and meeting["actions"] and meeting["questions"]
    assert meeting["requires_confirmation"]
    assert OfflineRouter.route("set a timer for ten minutes")["action"] == "reminder"
    assert not OfflineRouter.route("write a poem about Mars")["handled"]
    policy = response_policy(analyze_query("Compare local and hosted retrieval"))
    assert policy["layout"][0] == "material differences"


class FakeConnector:
    name = "mail"

    def search(self, query, *, limit=20):
        return [{"id": "m1", "subject": query}]

    def draft(self, kind, target, content):
        return Draft(self.name, kind, target, content)

    def commit(self, draft):
        return {"sent": True, "target": draft.target}


class FakeDevice:
    name = "home"

    def capabilities(self, device_id):
        return ("on", "off")

    def execute(self, device_id, action, value=None):
        return {"action": action}

    def state(self, device_id):
        return {"on": True}


def test_connector_and_device_capabilities_default_to_deny_and_verify_state(tmp_path):
    state = store(tmp_path)
    connectors = ConnectorRegistry(state)
    connectors.register(FakeConnector())
    with pytest.raises(PermissionError):
        connectors.search("mail", "status")
    state.set_permission("connector:mail:read", "read")
    state.set_permission("connector:mail:write", "confirm")
    assert connectors.search("mail", "status")[0]["id"] == "m1"
    draft = connectors.draft("mail", "reply", "owner@example.com", "Draft only")
    with pytest.raises(PermissionError):
        connectors.commit(draft)
    assert connectors.commit(draft, confirmed=True)["sent"]

    devices = DeviceController(state)
    devices.register(FakeDevice())
    with pytest.raises(PermissionError):
        devices.execute("home", "light", "on")
    state.set_permission("device:home:light:on", "allow")
    assert devices.execute("home", "light", "on")["dry_run"]
    result = devices.execute("home", "light", "on", dry_run=False)
    assert result["verified_state"] == {"on": True}


async def test_operations_http_surface(jv, monkeypatch, tmp_path):
    from aiohttp.test_utils import TestClient, TestServer
    import core.jarvisd as daemon

    monkeypatch.setattr(daemon, "HOME", tmp_path)
    root = tmp_path / "jarvis"
    root.mkdir()
    jv.registry.features["operations"].settings["project_roots"] = [str(root)]
    async with TestClient(TestServer(daemon.make_app(jv))) as client:
        goal = await (await client.post("/ops/goals", json={"title": "Improve accuracy", "priority": 90})).json()
        task = await (await client.post("/ops/tasks", json={
            "title": "Run evaluation", "goal_id": goal["goal"]["id"], "priority": 80,
        })).json()
        assert goal["ok"] and task["ok"]
        next_task = await (await client.get("/ops/next")).json()
        assert next_task["task"]["title"] == "Run evaluation"
        brief = await (await client.get("/ops/briefing")).json()
        assert "Run evaluation" in brief["line1"]
        offline = await (await client.post("/ops/offline", json={"text": "brief me"})).json()
        assert offline["handled"] and offline["action"] == "briefing"

