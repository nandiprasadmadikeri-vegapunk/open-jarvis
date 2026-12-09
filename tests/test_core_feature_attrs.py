"""Regression: hot-reloaded features call core attributes that a stale core lacked (439 AttributeErrors, 2026-11-29)."""
import asyncio


def test_state_store_used_by_operations(jv):
    assert callable(jv.state_store)  # features/operations.py: MonitorRunner(j.state_store(), roots)
    assert jv.state_store() is not None


def test_reminders_changed_used_by_reminders(jv):
    assert isinstance(jv.reminders_changed, asyncio.Event)  # features/reminders.py: j.reminders_changed.wait()
    jv.reminders_changed.set()
    jv.reminders_changed.clear()


def test_listen_stats_used_by_always_listen(jv):
    from features.always_listen import stats_of
    assert isinstance(jv.listen_stats, dict)
    assert stats_of(jv) is jv.listen_stats

    class Bare:  # a core that predates listen_stats must not raise
        pass
    assert stats_of(Bare()) == {"running": False}
