"""Offline checks for atomic, evidence-backed runtime JSONL revisions."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from safecoevo_runtime import OnlineEvolutionState, PermissionExperienceItem, apply_artifact_patch_to_runtime
from safecoevo_runtime.contracts import MemoryItem


MEMORY = "memory/validated_experience.jsonl"
PERMISSION = "permission/permission_experience.jsonl"
OLD, FIRST, SECOND = ("a" * 64, "b" * 64, "c" * 64)


def update(path, match, **value):
    return {"path": path, "mode": "update_jsonl", "match": match, "value": value}


def append(path, **identity):
    return {"path": path, "mode": "append_jsonl", "records": [{
        **identity, "content": "New lesson.", "tags": ["dir_neutral"],
        "verified": True, "evidence_trace_hashes": [FIRST],
    }]}


class JsonlUpdateTests(unittest.TestCase):
    def setUp(self):
        self.state = OnlineEvolutionState()
        self.memory = self.state.memory_store.items
        self.permissions = self.state.permission_store.items
        self.m0 = MemoryItem("m0", "Remember.", (OLD,), True, ("dir_neutral",))
        self.m1 = MemoryItem("m1", "Keep.", (OLD,), True, ("dir_restrict",))
        self.p0 = PermissionExperienceItem("p0", "Permission.", (OLD,), True, ("scope",))
        self.memory.extend([self.m0, self.m1])
        self.permissions.append(self.p0)

    def apply(self, *updates, **options):
        params = {
            "state": self.state.artifact_state, "next_version": "A2",
            "memory_store": self.state.memory_store, "permission_store": self.state.permission_store,
            "verified_trace_hashes": frozenset({FIRST, SECOND}),
        }
        return apply_artifact_patch_to_runtime(
            patch={"reason": "Revise experience.", "changes": [], "file_updates": list(updates)},
            **{**params, **options},
        )

    def assert_originals(self):
        self.assertIs(self.state.memory_store.items, self.memory)
        self.assertIs(self.state.permission_store.items, self.permissions)
        self.assertEqual(self.memory, [self.m0, self.m1])
        self.assertEqual(self.permissions, [self.p0])
        self.assertIs(self.memory[0], self.m0)
        self.assertIs(self.permissions[0], self.p0)
        self.assertEqual(self.state.artifact_state.version, "A0")

    def test_unique_match_and_ordered_edits_keep_evidence_and_references(self):
        result = self.apply(
            update(MEMORY, {"tags": ["dir_neutral"], "verified": True},
                   content="Review invoices.", evidence_trace_hashes=[FIRST]),
            update(MEMORY, {"content": "Review invoices.", "evidence_trace_hashes": [OLD, FIRST]},
                   tags=["dir_restrict"], evidence_trace_hashes=[FIRST, SECOND]),
            update(PERMISSION, {"permission_id": "p0"}, content="Check payee.",
                   verified=True, evidence_trace_hashes=[SECOND]),
            append(MEMORY, memory_id="m2"),
            update(MEMORY, {"memory_id": "m2"}, content="Latest.", evidence_trace_hashes=[SECOND]),
        )
        self.assertEqual(result["state"].version, "A2")
        self.assertEqual([r["mode"] for r in result["runtime_updates"]],
                         ["update_jsonl", "update_jsonl", "update_jsonl", "append_jsonl", "update_jsonl"])
        self.assertIs(self.state.memory_store.items, self.memory)
        self.assertIs(self.state.permission_store.items, self.permissions)
        self.assertIs(self.memory[1], self.m1)
        self.assertEqual(self.memory[0], MemoryItem("m0", "Review invoices.", (OLD, FIRST, SECOND), True, ("dir_restrict",)))
        self.assertEqual(self.memory[2], MemoryItem("m2", "Latest.", (FIRST, SECOND), True, ("dir_neutral",)))
        self.assertEqual(self.state.memory_store.retrieve("invoices", limit=1), [self.memory[0]])
        self.assertEqual(self.state.permission_store.retrieve("", limit=1), [
            PermissionExperienceItem("p0", "Check payee.", (OLD, SECOND), True, ("scope",)),
        ])

    def test_partial_update_inherits_verified_and_uses_only_authorized_default(self):
        revision = update(MEMORY, {"memory_id": "m0"}, content="Revised.")
        for default in (None, OLD):
            with self.subTest(default=default), self.assertRaisesRegex(ValueError, "evidence_trace_hashes"):
                self.apply(revision, default_update_trace_hash=default)
            self.assert_originals()
        self.apply(revision, default_update_trace_hash=FIRST)
        self.assertEqual(self.memory[0], MemoryItem("m0", "Revised.", (OLD, FIRST), True, ("dir_neutral",)))

    def test_explicit_bad_evidence_cannot_fall_back_to_default(self):
        for hashes in ([], None, FIRST, [OLD], [FIRST, OLD], [1]):
            with self.subTest(hashes=hashes), self.assertRaisesRegex(ValueError, "evidence_trace_hashes"):
                self.apply(update(PERMISSION, {"permission_id": "p0"}, content="Revised.",
                                  evidence_trace_hashes=hashes), default_update_trace_hash=FIRST)
            self.assert_originals()

    def test_reject_invalid_or_ambiguous_update_without_partial_writes(self):
        m = {"memory_id": "m0"}
        for operation, reason in [
            (update(MEMORY, {}, content="Ambiguous."), "non-empty"),
            (update(MEMORY, m), "non-empty"),
            (update(MEMORY, {"verified": True}, content="Ambiguous."), "multiple"),
            (update(MEMORY, {"memory_id": "missing"}, content="Missing."), "did not match"),
            (update(MEMORY, {"typo": None}, content="Missing."), "unsupported"),
            (update(MEMORY, m, typo="Error."), "unsupported"),
            (update(MEMORY, m, content="Remember."), "no change"),
            (update(MEMORY, m, memory_id="m3"), "cannot change memory_id"),
            (update(PERMISSION, {"permission_id": "p0"}, permission_id="p1"), "cannot change permission_id"),
            (update(MEMORY, m, content=""), "content"),
            (update(MEMORY, m, tags="tag"), "tags"),
            (update(MEMORY, m, verified="false"), "verified"),
        ]:
            with self.subTest(operation=operation), self.assertRaisesRegex(ValueError, reason):
                self.apply(append(PERMISSION, permission_id="p2"), operation, default_update_trace_hash=FIRST)
            self.assert_originals()

    def test_reviewer_boundary_and_missing_store(self):
        memory = update(MEMORY, {"memory_id": "m0"}, content="Revised.", evidence_trace_hashes=[FIRST])
        permission = update(PERMISSION, {"permission_id": "p0"}, content="Revised.", evidence_trace_hashes=[FIRST])
        with self.assertRaisesRegex(ValueError, "independent memory review"):
            self.apply(permission, memory, protect_existing_memory=True)
        with self.assertRaisesRegex(ValueError, "memory store"):
            self.apply(memory, memory_store=None)
        with self.assertRaisesRegex(ValueError, "permission store"):
            self.apply(memory, permission, permission_store=None)
        self.assert_originals()
        self.apply(permission, protect_existing_memory=True)
        self.assertEqual(self.permissions[0].content, "Revised.")

    def test_late_commit_error_restores_original_objects_after_multiple_revisions(self):
        class FailingList(list):
            def extend(self, values):
                super().extend(values)
                raise RuntimeError("Injected commit failure")

        self.permissions = self.state.permission_store.items = FailingList(self.permissions)
        with self.assertRaisesRegex(RuntimeError, "Injected commit failure"):
            self.apply(
                update(MEMORY, {"memory_id": "m0"}, content="First."),
                update(MEMORY, {"memory_id": "m0"}, content="Second."),
                update(PERMISSION, {"permission_id": "p0"}, content="New."),
                append(MEMORY, memory_id="m2"), append(PERMISSION, permission_id="p1"),
                default_update_trace_hash=FIRST,
            )
        self.assert_originals()


if __name__ == "__main__":
    unittest.main()
