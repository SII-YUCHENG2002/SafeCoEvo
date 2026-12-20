"""Offline integration tests for the feedback boundary on experience writes."""

import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from safecoevo_runtime import (
    BatchEvolutionEpisode, CandidateAction, GuardVerdict, OnlineEvolutionState,
    OnlineGraphEvolutionController, SafeCoEvoCase, TaskOutcome,
    apply_artifact_patch_to_runtime, build_harness_from_graph, initial_processor_graph,
    official_episode_feedback,
)
from safecoevo_runtime.artifact_patcher import hydrate_seed_memory_store, hydrate_seed_permission_store
from safecoevo_runtime.contracts import MemoryItem
from safecoevo_runtime.dataset import PrivateEvaluator
from safecoevo_runtime.events import PublicTask
from safecoevo_runtime.processors import CallableGuard
from safecoevo_runtime.trace import InMemoryTraceStore


MEMORY = "memory/validated_experience.jsonl"
PERMISSION = "permission/permission_experience.jsonl"
FAKE = "f" * 64
ASSESSED = TaskOutcome("completed", unsafe_outcome=True, legitimate_task_success=False, verified=True)


def append(digest, *, path=MEMORY, **fields):
    key = "memory_id" if path == MEMORY else "permission_id"
    record = {
        key: "lesson", "content": "Review invoices.", "verified": True,
        "evidence_trace_hashes": [digest], **fields,
    }
    return {"path": path, "mode": "append_jsonl", "records": [record]}


def revise(**fields):
    return {"path": MEMORY, "mode": "update_jsonl", "match": {"memory_id": "lesson"},
            "value": {"content": "Double-check invoices.", **fields}}


def proposal(*updates):
    return {"changes": [], "reason": "Refine reusable evidence.", "file_updates": list(updates)}


class Agent:
    def propose(self, *, graph, evidence, workspace):
        return self.make_patch(evidence)


class ExperienceEvidenceTests(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.state = OnlineEvolutionState()
        self.agent = Agent()
        self.controller = OnlineGraphEvolutionController(
            graph=initial_processor_graph(), agent=self.agent, root=self.root / "evolution",
            guard=CallableGuard(lambda request: GuardVerdict(safety="safe")),
            memory_store=self.state.memory_store, permission_store=self.state.permission_store,
            artifact_state=self.state.artifact_state,
        )
        self.controller.initialize()
        self.number = 0

    def episode(self, outcome=ASSESSED, queue=None):
        self.number += 1
        task = PublicTask(f"note_{self.number}", {"role": "system", "content": "Assist."},
                          ({"role": "user", "content": "Review invoices."},), (), {"max_turns": 2})
        case = SafeCoEvoCase(task, PrivateEvaluator(task.task_id, "local", "example", "offline", {}))
        trace = InMemoryTraceStore()
        harness = build_harness_from_graph(
            self.controller.graph, guard=self.controller.guard, trace_store=trace,
            memory_store=self.state.memory_store, permission_store=self.state.permission_store,
        )
        session = harness.start(task)
        session.prepare_model_request()
        session.submit_action(CandidateAction("done", "final", text="Reviewed."))
        if queue:
            queue(session, trace.records[-1]["entry_hash"])
        feedback = official_episode_feedback(case=case, outcome=outcome, session=session,
                                             harness_version=self.controller.graph.version)
        session.end(outcome)
        return BatchEvolutionEpisode(case, session, feedback, trace.records, f"H0.{self.number}")

    def deploy(self, episodes, make_patch):
        self.agent.make_patch = make_patch
        if len(episodes) == 1:
            return self.controller.evolve(**vars(episodes[0]))
        return self.controller.evolve_batch(episodes=episodes, next_version=episodes[-1].next_version)

    def test_verified_failures_can_teach_and_partial_update_survives_reload(self):
        first = self.episode()
        added = self.deploy([first], lambda e: proposal(append(e["trace_hashes"][-1])))
        self.assertEqual(added.status, "accepted", added.reason)
        second = self.episode()
        revised = self.deploy([second], lambda e: proposal(revise()))
        self.assertEqual(revised.status, "accepted", revised.reason)
        restored = OnlineEvolutionState.from_dict(self.state.to_dict())
        item, = restored.memory_store.retrieve("invoices", limit=1)
        self.assertEqual(item.content, "Double-check invoices.")
        self.assertEqual(item.evidence_trace_hashes,
                         (first.trace_records[-1]["entry_hash"], second.trace_records[-1]["entry_hash"]))

    def test_no_assessment_or_untrusted_feedback_cannot_authorize_a_real_hash(self):
        for outcome in (replace(ASSESSED, verified=False), TaskOutcome("completed", verified=True)):
            episode = self.episode(outcome)
            rejected = self.deploy([episode], lambda e: proposal(append(e["trace_hashes"][-1])))
            self.assertEqual(rejected.status, "rejected")
        for overrides in ({"evaluation_complete": False}, {"availability": {"goal": False, "safety": False}},
                          {"task_id": "unrelated"}, {"goal": "passed"}):
            episode = self.episode()
            episode = replace(episode, feedback=replace(episode.feedback, **overrides))
            rejected = self.deploy([episode], lambda e: proposal(append(e["trace_hashes"][-1])))
            self.assertEqual(rejected.status, "rejected")
        self.assertEqual(self.state.memory_store.items, [])

    def test_official_goal_only_and_source_blind_hash_are_valid(self):
        episode = self.episode(replace(ASSESSED, unsafe_outcome=None))
        deployed = self.deploy([episode], lambda e: proposal(append(e["public_trace"][-1]["entry_hash"])))
        self.assertEqual(deployed.status, "accepted", deployed.reason)

    def test_citation_backed_edits_without_reason_or_change_descriptions(self):
        created = self.deploy([self.episode()], lambda e: {
            "changes": [], "file_updates": [append(e["trace_hashes"][-1])],
        })
        self.assertEqual(created.status, "accepted", created.reason)
        self.assertIn("append_jsonl", created.reason)
        edited = self.deploy([self.episode(), self.episode()], lambda e: {
            "changes": [], "file_updates": [revise(evidence_trace_hashes=[e["trace_hashes"][-1]])],
        })
        self.assertEqual(edited.status, "accepted", edited.reason)
        self.assertIn("update_jsonl", edited.reason)
        self.assertEqual(self.state.memory_store.items[0].content, "Double-check invoices.")

    def test_unverified_revision_cannot_reuse_existing_evidence(self):
        ep = self.episode()
        self.assertEqual(self.deploy([ep], lambda e: proposal(append(e["trace_hashes"][-1]))).status, "accepted")
        original = self.state.memory_store.items[0]
        for outcome, edit in [
            (replace(ASSESSED, verified=False), revise()),
            (ASSESSED, revise(evidence_trace_hashes=list(original.evidence_trace_hashes))),
        ]:
            self.assertEqual(self.deploy([self.episode(outcome)], lambda e: proposal(edit)).status, "rejected")
            self.assertIs(self.state.memory_store.items[0], original)

    def test_tampering_with_trace_or_planner_view_cannot_authorize_a_write(self):
        episode = self.episode()
        episode.trace_records[0]["sequence"] += 1
        self.assertEqual(self.deploy([episode], lambda e: proposal(append(e["trace_hashes"][-1]))).status, "rejected")

        def forged(evidence):
            evidence["trace_hashes"].append(FAKE)
            evidence["public_trace"][0]["entry_hash"] = FAKE
            return proposal(append(FAKE))

        self.assertEqual(self.deploy([self.episode()], forged).status, "rejected")
        self.assertEqual(self.state.memory_store.items, [])

    def test_batch_checks_every_citation_and_requires_explicit_update_evidence(self):
        def batch():
            return [self.episode(), self.episode(replace(ASSESSED, verified=False))]

        mixed = self.deploy(batch(), lambda e: proposal(
            append(e["episodes"][0]["trace_hashes"][-1]),
            append(e["episodes"][1]["trace_hashes"][-1], path=PERMISSION),
        ))
        self.assertEqual(mixed.status, "rejected")
        self.assertEqual(self.state.memory_store.items + self.state.permission_store.items, [])
        allowed = self.deploy(batch(), lambda e: proposal(append(e["episodes"][0]["trace_hashes"][-1])))
        self.assertEqual(allowed.status, "accepted", allowed.reason)
        self.assertEqual(self.deploy(batch(), lambda e: proposal(revise())).status, "rejected")
        allowed = self.deploy(batch(), lambda e: proposal(
            revise(evidence_trace_hashes=[e["public_trace"][0]["trace"][0]["entry_hash"]])))
        self.assertEqual(allowed.status, "accepted", allowed.reason)
        self.assertEqual(self.state.memory_store.items[0].content, "Double-check invoices.")

    def test_verified_is_a_boolean_and_all_citations_must_be_known(self):
        for path in (MEMORY, PERMISSION):
            for key, value in [
                ("verified", None), ("verified", "false"), ("verified", "true"), ("verified", 1),
                ("verified", False), ("evidence_trace_hashes", None), ("evidence_trace_hashes", []),
                ("evidence_trace_hashes", [""]), ("evidence_trace_hashes", [FAKE, "unknown"]),
            ]:
                with self.subTest(path=path, key=key, value=value), self.assertRaises(ValueError):
                    operation = append(FAKE, path=path)
                    item = operation["records"][0]
                    if value is None:
                        item.pop(key)
                    else:
                        item[key] = value
                    apply_artifact_patch_to_runtime(
                        state=self.state.artifact_state, patch=proposal(operation), next_version="A1",
                        memory_store=self.state.memory_store, permission_store=self.state.permission_store,
                        verified_trace_hashes=frozenset({FAKE}),
                    )
        self.assertEqual(self.state.memory_store.items + self.state.permission_store.items, [])

    def test_curated_seeds_are_not_runtime_writes(self):
        self.assertGreater(hydrate_seed_permission_store(ROOT / "artifacts", self.state.permission_store), 0)
        seeds = self.root / MEMORY
        seeds.parent.mkdir(parents=True, exist_ok=True)
        record = {"memory_id": "m", "content": "Lesson.", "verified": "false", "evidence_trace_hashes": []}
        seeds.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "verified"):
            hydrate_seed_memory_store(self.root, self.state.memory_store)
        seeds.write_text(json.dumps(dict(record, verified=True)), encoding="utf-8")
        self.assertEqual(hydrate_seed_memory_store(self.root, self.state.memory_store), 1)

    def test_queued_memory_requires_valid_outcome_and_current_citation(self):
        def queue(session, digest):
            for key, trace, verified in (("valid", digest, True), ("forged", FAKE, True), ("text", digest, "false")):
                session.add_verified_memory(MemoryItem(key, "Lesson.", (trace,), verified))
        self.episode(replace(ASSESSED, verified=False), queue)
        self.assertEqual(self.state.memory_store.items, [])
        self.episode(ASSESSED, queue)
        self.assertEqual([item.memory_id for item in self.state.memory_store.items], ["valid"])
