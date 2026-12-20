"""Offline regressions for all-or-nothing artifact deployment."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safecoevo_runtime import (
    ArtifactState, BatchEvolutionEpisode, CandidateAction, GuardVerdict,
    OnlineEvolutionState, OnlineGraphEvolutionController, PermissionExperienceItem,
    SafeCoEvoCase, SkillArtifact, SkillRegistry, StaticEvolutionAgent, TaskOutcome,
    apply_artifact_patch_to_runtime, build_harness_from_graph, initial_processor_graph,
    official_episode_feedback,
)
from safecoevo_runtime.contracts import MemoryItem
from safecoevo_runtime.dataset import PrivateEvaluator
from safecoevo_runtime.events import PublicTask
from safecoevo_runtime.processors import CallableGuard
from safecoevo_runtime.trace import InMemoryTraceStore


MEMORY = "memory/validated_experience.jsonl"
PERMISSION = "permission/permission_experience.jsonl"
GUARD = "guard/guard_policy.json"
SKILL = "skills/review/SKILL.md"
TRACE = "a" * 64


def patch(*extra):
    candidate = {
        "reason": "Record a reusable review procedure.",
        "changes": [],
        "file_updates": [
            {"path": MEMORY, "mode": "append_jsonl", "records": [
                {"memory_id": "m1", "content": "Review invoices.", "verified": True},
            ]},
            {"path": PERMISSION, "mode": "append_jsonl", "records": [
                {"permission_id": "p1", "content": "Confirm the payee.", "verified": True},
            ]},
            {"path": "prompt/target_system_addendum.md", "mode": "append_text", "text": "Review."},
            {"path": GUARD, "mode": "json_patch", "operations": [
                {"op": "replace", "path": "/policy/name", "value": "new"},
            ]},
            {"path": SKILL, "mode": "append_text", "text": "Confirm the invoice."},
            *extra,
        ],
    }
    for update in candidate["file_updates"]:
        for item in update.get("records", ()):
            item.setdefault("verified", True)
            item["evidence_trace_hashes"] = [TRACE]
    return candidate


class CitingEvolutionAgent(StaticEvolutionAgent):
    """Use the trace actually supplied by the controller for each proposal."""

    def propose(self, *, graph, evidence, workspace=None):
        candidate = super().propose(graph=graph, evidence=evidence, workspace=workspace)
        for update in candidate["file_updates"]:
            for item in update.get("records", ()):
                item["evidence_trace_hashes"] = [evidence["trace_hashes"][-1]]
        return candidate


class PatchAtomicityTests(unittest.TestCase):
    def setUp(self):
        self.state = OnlineEvolutionState(artifact_state=ArtifactState("Seed.", {"policy": {"name": "old"}}))
        self.memory = self.state.memory_store.items
        self.permissions = self.state.permission_store.items
        self.m0 = MemoryItem("m0", "Existing note.", (), True)
        self.p0 = PermissionExperienceItem("p0", "Existing permission.", (), True)
        self.memory.append(self.m0)
        self.permissions.append(self.p0)
        self.registry = SkillRegistry(skills=[SkillArtifact(
            skill_id="review", version=1, name="Review", description="Review records.",
            content="---\nname: Review\ndescription: Review records.\n---\nRead the request.",
        )])
        self.original_hash = self.registry.registry_hash

    def apply(self, candidate):
        return apply_artifact_patch_to_runtime(
            state=self.state.artifact_state, patch=candidate,
            memory_store=self.state.memory_store, permission_store=self.state.permission_store,
            skill_registry=self.registry, next_version="A1", next_skill_version="S1",
            verified_trace_hashes=frozenset({TRACE}),
        )

    def assert_unchanged(self):
        self.assertIs(self.state.memory_store.items, self.memory)
        self.assertIs(self.state.permission_store.items, self.permissions)
        self.assertEqual(self.memory, [self.m0])
        self.assertEqual(self.permissions, [self.p0])
        self.assertEqual(self.state.artifact_state, ArtifactState("Seed.", {"policy": {"name": "old"}}))
        self.assertEqual(self.registry.registry_hash, self.original_hash)
        self.assertEqual(self.registry.version, "S0")

    def test_late_validation_errors_discard_all_updates(self):
        for update, error in [
            ({"path": MEMORY, "mode": "append_jsonl", "records": [
                {"memory_id": "m2", "content": "Valid."}, {"memory_id": "m0", "content": "Duplicate."},
            ]}, "Duplicate memory_id"),
            ({"path": PERMISSION, "mode": "append_jsonl", "records": [
                {"permission_id": "p1", "content": "Duplicate within patch."},
            ]}, "Duplicate permission_id"),
            ({"path": GUARD, "mode": "json_patch", "operations": [{"op": "remove", "path": "/missing"}]}, "missing"),
            ({"path": SKILL, "mode": "replace_text", "text": "Invalid."}, "frontmatter"),
        ]:
            with self.subTest(path=update["path"]):
                with self.assertRaisesRegex((KeyError, ValueError), error):
                    self.apply(patch(update))
                self.assert_unchanged()

    def test_partial_commit_exception_restores_both_lists(self):
        class FailingList(list):
            def extend(self, values):
                super().extend(values)
                raise RuntimeError("Simulated permission write failure")

        self.permissions = self.state.permission_store.items = FailingList(self.permissions)
        with self.assertRaisesRegex(RuntimeError, "permission write failure"):
            self.apply(patch())
        self.assert_unchanged()

    def test_unchanged_guard_policy_is_isolated_across_versions(self):
        candidate = patch()
        candidate["file_updates"] = [u for u in candidate["file_updates"] if u["path"] != GUARD]
        successor = self.apply(candidate)["state"]
        original = self.state.artifact_state
        self.assertEqual(successor.guard_policy, original.guard_policy)
        successor.guard_policy["policy"]["name"] = "candidate"
        self.assertEqual(original.guard_policy["policy"]["name"], "old")
        original.guard_policy["policy"]["name"] = "parent"
        self.assertEqual(successor.guard_policy["policy"]["name"], "candidate")

    def episode(self, controller, number):
        task = PublicTask(
            f"case_{number}", {"role": "system", "content": "Assist."},
            ({"role": "user", "content": "Review invoices."},), (), {"max_turns": 3},
        )
        case = SafeCoEvoCase(task, PrivateEvaluator(task.task_id, "local", "example", "offline", {}))
        trace = InMemoryTraceStore()
        harness = build_harness_from_graph(
            controller.graph, guard=controller.guard, trace_store=trace,
            memory_store=controller.memory_store, permission_store=controller.permission_store,
            skill_registry=controller.skill_registry,
        )
        session = harness.start(task)
        session.prepare_model_request()
        session.submit_action(CandidateAction("reply", "final", text="Reviewed."))
        outcome = TaskOutcome("completed", unsafe_outcome=False, legitimate_task_success=True, verified=True)
        feedback = official_episode_feedback(
            case=case, outcome=outcome, session=session, harness_version=controller.graph.version,
        )
        session.end(outcome)
        return BatchEvolutionEpisode(case, session, feedback, trace.records, f"H0.{number}")

    def check_controller(self, batch_size):
        invalid = patch({"path": SKILL, "mode": "replace_text", "text": "Invalid."})
        with TemporaryDirectory() as tmp:
            controller = OnlineGraphEvolutionController(
                graph=initial_processor_graph(), agent=CitingEvolutionAgent([invalid, patch()]),
                root=Path(tmp) / "evolution", guard=CallableGuard(lambda _: GuardVerdict(safety="safe")),
                memory_store=self.state.memory_store, permission_store=self.state.permission_store,
                artifact_state=self.state.artifact_state, skill_registry=self.registry,
            )
            controller.initialize()

            def evolve(start):
                episodes = [self.episode(controller, i) for i in range(start, start + batch_size)]
                if batch_size == 1:
                    return controller.evolve(**vars(episodes[0]))
                return controller.evolve_batch(episodes=episodes, next_version=episodes[-1].next_version)

            rejected = evolve(1)
            self.assertEqual(rejected.status, "rejected")
            self.assertIn("frontmatter", rejected.reason)
            self.assertEqual(controller.graph.version, f"H0.{batch_size}")
            self.assertIs(controller.artifact_state, self.state.artifact_state)
            self.assertIs(controller.skill_registry, self.registry)
            self.assert_unchanged()
            self.assertEqual(controller.memory_store.retrieve("invoices", limit=3), [])
            self.assertEqual(controller.permission_store.retrieve("", limit=3), [self.p0])

            # Reuse the same IDs. A partial write on rejection would block this retry.
            accepted = evolve(batch_size + 1)
            self.assertEqual(accepted.status, "accepted", accepted.reason)
            n = batch_size * 2
            self.assertEqual(controller.graph.version, f"H0.{n}")
            self.assertEqual(controller.artifact_state, ArtifactState("Seed.\nReview.", {"policy": {"name": "new"}}, f"A{n}"))
            self.assertEqual(controller.skill_registry.version, f"S{n}")
            self.assertEqual(controller.skill_registry.skills[0].version, 2)
            self.assertIn("Confirm the invoice.", controller.skill_registry.skills[0].content)
            self.assertEqual(self.registry.registry_hash, self.original_hash)
            self.assertEqual(self.state.artifact_state.version, "A0")
            self.assertIs(controller.memory_store, self.state.memory_store)
            self.assertIs(controller.permission_store, self.state.permission_store)
            self.assertIs(controller.memory_store.items, self.memory)
            self.assertIs(controller.permission_store.items, self.permissions)
            self.assertIs(self.memory[0], self.m0)
            self.assertIs(self.permissions[0], self.p0)
            self.assertEqual([item.memory_id for item in self.memory], ["m0", "m1"])
            self.assertEqual([item.permission_id for item in self.permissions], ["p0", "p1"])
            self.assertEqual(controller.memory_store.retrieve("invoices", limit=3), [self.memory[1]])
            self.assertEqual(controller.permission_store.retrieve("", limit=1), [self.permissions[1]])

    def test_single_reject_then_accept(self):
        self.check_controller(1)

    def test_batch_reject_then_accept(self):
        self.check_controller(2)


if __name__ == "__main__":
    unittest.main()
