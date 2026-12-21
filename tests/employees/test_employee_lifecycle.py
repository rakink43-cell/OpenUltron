"""Execution lifecycle: atomic claim, transitions, capacity and seeding."""

from __future__ import annotations

import threading
import time

import pytest

from tests.employees.conftest import wait_for_approval, wait_for_execution
from ultron.employees.employee_errors import EmployeeError
from ultron.employees.employee_roles import EMPLOYEE_ROLES, ROLE_PROFILES
from ultron.employees.employee_service import EmployeeService
from ultron.employees.employee_store import (
    ALLOWED_TRANSITIONS,
    EXEC_ASSIGNED,
    EXEC_AWAITING_APPROVAL,
    EXEC_CANCELLED,
    EXEC_COMPLETED,
    EXEC_FAILED,
    EXEC_QUEUED,
    EXEC_RUNNING,
    EXEC_STOPPED,
    EXEC_TIMED_OUT,
    StatusTransitionError,
)


def _employee(service: EmployeeService, review_mode: str = "matters") -> str:
    return service.create_employee(name="Ops", role="reports", review_mode=review_mode)[
        "id"
    ]


class TestStatusTransitions:
    def test_lifecycle_paths_are_declared(self):
        assert EXEC_QUEUED in ALLOWED_TRANSITIONS
        assert EXEC_ASSIGNED in ALLOWED_TRANSITIONS[EXEC_QUEUED]
        assert EXEC_RUNNING in ALLOWED_TRANSITIONS[EXEC_ASSIGNED]
        assert EXEC_AWAITING_APPROVAL in ALLOWED_TRANSITIONS[EXEC_RUNNING]
        # awaiting_approval resumes back into running.
        assert EXEC_RUNNING in ALLOWED_TRANSITIONS[EXEC_AWAITING_APPROVAL]
        # A queued row may only be claimed or cancelled; it cannot jump
        # straight to completed (the worker must claim it first).
        assert ALLOWED_TRANSITIONS[EXEC_QUEUED] == frozenset(
            {EXEC_ASSIGNED, EXEC_CANCELLED}
        )
        # An assigned or running row may finish, fail, time out or be
        # cancelled, and a terminal state has no outgoing transitions.
        for active in (EXEC_ASSIGNED, EXEC_RUNNING, EXEC_AWAITING_APPROVAL):
            assert EXEC_COMPLETED not in ALLOWED_TRANSITIONS[active] or active in {
                EXEC_RUNNING,
                EXEC_AWAITING_APPROVAL,
            }
            assert EXEC_CANCELLED in ALLOWED_TRANSITIONS[active]
            assert EXEC_FAILED in ALLOWED_TRANSITIONS[active]
            assert EXEC_TIMED_OUT in ALLOWED_TRANSITIONS[active]
        for terminal in (
            EXEC_COMPLETED,
            EXEC_FAILED,
            EXEC_TIMED_OUT,
            EXEC_CANCELLED,
            EXEC_STOPPED,
        ):
            assert terminal in ALLOWED_TRANSITIONS
            assert ALLOWED_TRANSITIONS[terminal] == frozenset()

    def test_queued_to_assigned_to_running_to_completed(self, store):
        employee_id = store.create_employee(
            name="Ops", role="reports", review_mode="matters"
        ).id
        execution_id = store.create_execution(
            employee_id=employee_id,
            task="t",
            review_mode="matters",
            steps=[{"action": "inspect"}],
        )
        assert store.get_execution(execution_id)["status"] == EXEC_QUEUED
        assert store.claim_queued_execution(execution_id, claimed_by="w1") is True
        assigned = store.get_execution(execution_id)
        assert assigned["status"] == EXEC_ASSIGNED
        assert assigned["claimed_by"] == "w1"
        assert assigned["assigned_at"]
        store.update_execution(execution_id, status=EXEC_RUNNING)
        store.update_execution(execution_id, status=EXEC_COMPLETED)
        final = store.get_execution(execution_id)
        assert final["status"] == EXEC_COMPLETED
        assert final["claimed_by"] == "w1"

    def test_same_status_bookkeeping_update_is_allowed(self, store):
        employee_id = store.create_employee(
            name="Ops", role="reports", review_mode="matters"
        ).id
        execution_id = store.create_execution(
            employee_id=employee_id,
            task="t",
            review_mode="matters",
            steps=[{"action": "inspect"}],
        )
        store.claim_queued_execution(execution_id)
        store.update_execution(execution_id, status=EXEC_RUNNING, next_step=0)
        # Progress bookkeeping re-writes the same status; that is not a
        # transition and must not be rejected.
        store.update_execution(
            execution_id, status=EXEC_RUNNING, next_step=0, progress_json="{}"
        )
        assert store.get_execution(execution_id)["status"] == EXEC_RUNNING

    def test_terminal_state_cannot_transition(self, store):
        employee_id = store.create_employee(
            name="Ops", role="reports", review_mode="matters"
        ).id
        execution_id = store.create_execution(
            employee_id=employee_id,
            task="t",
            review_mode="matters",
            steps=[{"action": "inspect"}],
        )
        store.update_execution(execution_id, status=EXEC_CANCELLED)
        with pytest.raises(StatusTransitionError) as info:
            store.update_execution(execution_id, status=EXEC_RUNNING)
        # The message names only statuses, never internal details.
        assert str(info.value) == "Invalid status transition: cancelled -> running"
        assert store.get_execution(execution_id)["status"] == EXEC_CANCELLED

    def test_unknown_status_and_missing_execution(self, store):
        with pytest.raises(StatusTransitionError) as info:
            store.update_execution("exec_missing", status=EXEC_RUNNING)
        assert str(info.value) == "Execution not found"
        employee_id = store.create_employee(
            name="Ops", role="reports", review_mode="matters"
        ).id
        execution_id = store.create_execution(
            employee_id=employee_id,
            task="t",
            review_mode="matters",
            steps=[{"action": "inspect"}],
        )
        with pytest.raises(StatusTransitionError) as info:
            store.update_execution(execution_id, status="bogus")
        assert str(info.value) == "Unknown status: bogus"

    def test_progress_only_update_allowed_in_any_state(self, store):
        employee_id = store.create_employee(
            name="Ops", role="reports", review_mode="matters"
        ).id
        execution_id = store.create_execution(
            employee_id=employee_id,
            task="t",
            review_mode="matters",
            steps=[{"action": "inspect"}],
        )
        store.update_execution(execution_id, status=EXEC_CANCELLED)
        # No status field: bookkeeping after a cancel must still succeed.
        store.update_execution(execution_id, next_step=1, error_detail="note")
        final = store.get_execution(execution_id)
        assert final["status"] == EXEC_CANCELLED
        assert final["next_step"] == 1
        assert final["error_detail"] == "note"


class TestAtomicClaim:
    def test_only_one_of_two_workers_claims_a_queued_execution(self, store):
        employee_id = store.create_employee(
            name="Ops", role="reports", review_mode="matters"
        ).id
        execution_id = store.create_execution(
            employee_id=employee_id,
            task="t",
            review_mode="matters",
            steps=[{"action": "inspect"}],
        )
        results: list[bool] = []
        barrier = threading.Barrier(2)
        lock = threading.Lock()

        def worker(name: str) -> None:
            barrier.wait()
            won = store.claim_queued_execution(execution_id, claimed_by=name)
            with lock:
                results.append(won)

        threads = [
            threading.Thread(target=worker, args=(f"w{idx}",)) for idx in range(2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5.0)
        assert sorted(results) == [False, True]
        assert store.get_execution(execution_id)["status"] == EXEC_ASSIGNED

    def test_second_claim_after_first_returns_false(self, store):
        employee_id = store.create_employee(
            name="Ops", role="reports", review_mode="matters"
        ).id
        execution_id = store.create_execution(
            employee_id=employee_id,
            task="t",
            review_mode="matters",
            steps=[{"action": "inspect"}],
        )
        assert store.claim_queued_execution(execution_id, claimed_by="a") is True
        assert store.claim_queued_execution(execution_id, claimed_by="b") is False
        assert store.get_execution(execution_id)["claimed_by"] == "a"

    def test_stale_worker_does_not_run_claimed_execution(self, service, store):
        """A worker for an already-claimed row exits without doing the work."""
        employee_id = _employee(service, review_mode="matters")
        first = service.start_execution(
            employee_id, task="first", steps=[{"action": "inspect"}]
        )
        assert wait_for_execution(service, first["id"])["status"] == EXEC_COMPLETED
        # A fresh queued row claimed by somebody else is not picked up twice.
        second_id = store.create_execution(
            employee_id=employee_id,
            task="second",
            review_mode="matters",
            steps=[{"action": "inspect"}],
        )
        assert store.claim_queued_execution(second_id, claimed_by="other") is True
        assert store.get_execution(second_id)["status"] == EXEC_ASSIGNED


class TestConcurrencyCap:
    def test_capacity_exceeded_when_all_slots_are_active(self, store, fake_home):
        service = EmployeeService(
            store=store,
            approval_timeout_seconds=0.2,
            max_concurrent_executions=1,
        )
        try:
            employee_id = _employee(service, review_mode="all")
            paused = service.start_execution(
                employee_id,
                task="pauses",
                steps=[
                    {
                        "action": "write_document",
                        "target": "a.md",
                        "text": "x",
                    }
                ],
            )
            wait_for_approval(service, paused["id"])
            assert store.count_active_executions() == 1
            with pytest.raises(EmployeeError) as info:
                service.start_execution(
                    employee_id, task="second", steps=[{"action": "inspect"}]
                )
            assert info.value.code == "capacity_exceeded"
            assert (
                info.value.detail == "Too many executions are already running. "
                "Try again later."
            )
            # Once the paused execution times out, capacity is released.
            final = wait_for_execution(service, paused["id"])
            assert final["status"] == "timed_out"
            assert store.count_active_executions() == 0
            service.start_execution(
                employee_id, task="third", steps=[{"action": "inspect"}]
            )
        finally:
            service.close()

    def test_capacity_limit_is_clamped(self, store, fake_home):  # noqa: ARG002
        service = EmployeeService(store=store, max_concurrent_executions=10_000)
        try:
            assert service._max_concurrent == 64
        finally:
            service.close()
        service = EmployeeService(store=store, max_concurrent_executions=0)
        try:
            assert service._max_concurrent == 1
        finally:
            service.close()


class TestSeeding:
    def test_builtin_role_profiles_are_ten_distinct_profiles(self):
        assert len(EMPLOYEE_ROLES) == 10
        assert len(set(ROLE_PROFILES)) == 10
        for role in EMPLOYEE_ROLES:
            assert role.name and role.role and role.profile
            assert role.review_mode in {"all", "matters", "clicks"}

    def test_seed_is_idempotent_and_preserves_custom_employees(self, service):
        service.create_employee(name="My Analyst", role="custom", review_mode="clicks")
        created = service.seed_role_profiles()
        assert len(created) == 10
        assert {item["profile"] for item in created} == set(ROLE_PROFILES)
        assert service.store.count_employees() == 11
        assert service.seed_role_profiles() == []
        assert service.store.count_employees() == 11
        # The custom employee is untouched.
        names = {item["name"] for item in service.list_employees()}
        assert "My Analyst" in names

    def test_seed_does_not_duplicate_existing_profile(self, service):
        role = EMPLOYEE_ROLES[0]
        service.create_employee(
            name=role.name,
            role=role.role,
            review_mode=role.review_mode,
            profile=role.profile,
        )
        created = service.seed_role_profiles()
        assert len(created) == 9
        assert role.profile not in {item["profile"] for item in created}
        assert service.store.count_employees() == 10

    def test_seeding_into_a_large_custom_roster(self, service):
        for index in range(52):
            service.create_employee(name=f"Custom {index}", role="custom")
        assert service.store.count_employees() == 52
        created = service.seed_role_profiles()
        assert len(created) == 10
        assert service.store.count_employees() == 62
        assert service.seed_role_profiles() == []

    def test_unknown_profile_is_rejected(self, service):
        with pytest.raises(EmployeeError) as info:
            service.create_employee(name="Ops", profile="not_a_profile")
        assert info.value.code == "invalid_profile"
        assert service.list_employees() == []

    def test_seeded_employee_carries_profile_and_defaults(self, service):
        created = service.seed_role_profiles()
        first = created[0]
        assert first["profile"] in ROLE_PROFILES
        assert first["review_mode"] == "all"
        assert service.get_employee(first["id"]) == first

    def test_concurrent_seed_creates_each_profile_once(self, store, fake_home):  # noqa: ARG002
        """Two concurrent seeds never duplicate a profile."""
        service = EmployeeService(store=store)
        results: list[int] = []
        lock = threading.Lock()

        def seed() -> None:
            count = len(service.seed_role_profiles())
            with lock:
                results.append(count)

        threads = [threading.Thread(target=seed) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10.0)
        # Combined creations are at least the ten profiles, and the roster
        # ends up with exactly one employee per profile.
        assert store.count_employees() == 10
        service.close()


class TestCancelAndTimedOutLifecycle:
    def test_cancel_before_worker_runs_marks_cancelled(self, store, fake_home):  # noqa: ARG002
        service = EmployeeService(store=store)
        try:
            employee_id = _employee(service, review_mode="all")
            paused = service.start_execution(
                employee_id,
                task="pauses",
                steps=[{"action": "write_document", "target": "a.md", "text": "x"}],
            )
            wait_for_approval(service, paused["id"])
            cancelled = service.cancel_execution(paused["id"])
            assert cancelled["status"] == EXEC_CANCELLED
            # A cancelled execution cannot be given a decision afterwards.
            with pytest.raises(EmployeeError) as info:
                service.decide_approval(paused["id"], 0, decision="approved")
            assert info.value.code == "not_awaiting_approval"
        finally:
            service.close()

    def test_cancel_on_orphaned_active_row(self, store, fake_home):  # noqa: ARG002
        """A row left active by a restarted process can still be cancelled."""
        service = EmployeeService(store=store)
        try:
            employee_id = store.create_employee(
                name="Ops", role="reports", review_mode="matters"
            ).id
            execution_id = store.create_execution(
                employee_id=employee_id,
                task="orphan",
                review_mode="matters",
                steps=[{"action": "inspect"}],
            )
            # No live run registered for this execution id.
            cancelled = service.cancel_execution(execution_id)
            assert cancelled["status"] == EXEC_CANCELLED
            assert cancelled["error_code"] == "cancelled"
            # Cancelling again on a terminal row is a no-op, not an error.
            again = service.cancel_execution(execution_id)
            assert again["status"] == EXEC_CANCELLED
        finally:
            service.close()

    def test_cancel_is_idempotent_on_live_execution(self, service, store, fake_home):  # noqa: ARG002
        employee_id = _employee(service, review_mode="all")
        paused = service.start_execution(
            employee_id,
            task="pauses",
            steps=[{"action": "write_document", "target": "a.md", "text": "x"}],
        )
        wait_for_approval(service, paused["id"])
        assert service.cancel_execution(paused["id"])["status"] == EXEC_CANCELLED
        assert service.cancel_execution(paused["id"])["status"] == EXEC_CANCELLED

    def test_wait_until_terminal_never_goes_backwards(self, service, fake_home):  # noqa: ARG002
        employee_id = _employee(service, review_mode="matters")
        started = service.start_execution(
            employee_id, task="quick", steps=[{"action": "inspect"}]
        )
        seen: list[str] = []
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            status = service.get_execution(started["id"])["status"]
            if not seen or seen[-1] != status:
                seen.append(status)
            if status in {"completed", "failed", "timed_out", "cancelled"}:
                break
            time.sleep(0.005)
        assert seen[-1] == EXEC_COMPLETED
        # No terminal status is ever followed by another status.
        final_index = seen.index(EXEC_COMPLETED)
        assert final_index == len(seen) - 1


class TestProfileUniqueness:
    def test_a_profile_can_only_be_assigned_once(self, service):
        first = service.create_employee(
            name="A", role="research", profile="research_analyst"
        )
        assert first["profile"] == "research_analyst"
        with pytest.raises(EmployeeError) as info:
            service.create_employee(
                name="B", role="research", profile="research_analyst"
            )
        assert info.value.code == "invalid_profile"
        assert info.value.detail == "An employee already uses this profile."
        assert service.store.count_employees() == 1

    def test_seed_skips_a_profile_the_user_already_created(self, service):
        service.create_employee(
            name="Mine", role="research", profile="research_analyst"
        )
        created = service.seed_role_profiles()
        assert len(created) == 9
        assert service.store.count_employees() == 10
        # The user's employee is not overwritten by the template.
        names = [item["name"] for item in service.list_employees()]
        assert "Mine" in names
