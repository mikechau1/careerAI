"""Storage tests run with pytest or dependency-free unittest discovery.

    PYTHONPATH=src python3 -B -m unittest discover -s tests -p test_memory.py -v

The config/hybrid integration tests skip explicitly if their optional runtime
dependencies are unavailable. Every database lives in a temporary directory.
"""

import importlib.util
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from skillpath.memory import MemoryStore
from skillpath.profile import Profile


def available(*modules):
    return all(importlib.util.find_spec(module) is not None for module in modules)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "nested" / "memory.db"
        self.store = MemoryStore(self.path)
        self.profile = self.store.save_profile(Profile(
            text="Déveloper's resume; DROP TABLE profiles; --",
            skills=["Python", "SQL"], target_role="Data Engineer", title="Developer",
            highest_degree="Master's", years_experience=2.5,
            skill_levels={"Python": "intermediate", "SQL": "beginner"},
        ))
        self.other = self.store.save_profile(Profile(text="Other person"))

    def test_profile_round_trip_across_connections(self):
        self.assertEqual(MemoryStore(self.path).get_profile(self.profile.profile_id), self.profile)
        self.assertIsNone(self.store.get_profile("unknown"))
        self.assertEqual({p.profile_id for p in self.store.list_profiles()},
                         {self.profile.profile_id, self.other.profile_id})
        loaded = self.store.get_profile(self.profile.profile_id)
        loaded.skills.append("AWS")
        self.assertEqual(self.store.get_profile(self.profile.profile_id), self.profile)

    def test_save_generates_id_without_mutating_input(self):
        original = Profile()
        saved = self.store.save_profile(original)
        self.assertIsNone(original.profile_id)
        self.assertTrue(saved.profile_id)
        self.assertEqual(self.store.get_profile(saved.profile_id), saved)

    def test_profile_update_preserves_sessions_messages_and_feedback(self):
        session = self.store.create_session(self.profile.profile_id)
        message = self.store.add_message(self.profile.profile_id, session.session_id, "user", "Hi")
        self.store.set_job_feedback(self.profile.profile_id, "j1", 1)
        updated = replace(self.profile, target_role="Data Scientist", skills=["Python"])
        self.store.save_profile(updated)
        reopened = MemoryStore(self.path)
        self.assertEqual(reopened.get_profile(updated.profile_id), updated)
        self.assertEqual(reopened.list_sessions(updated.profile_id), [session])
        self.assertEqual(reopened.get_messages(updated.profile_id, session.session_id), [message])
        self.assertEqual(reopened.get_job_feedback(updated.profile_id), {"j1": 1})
        self.assertEqual(reopened.get_profile(self.other.profile_id), self.other)

    def test_session_creation_and_message_order(self):
        pid = self.profile.profile_id
        session = self.store.create_session(pid)
        second = self.store.create_session(pid)
        expected = [self.store.add_message(pid, session.session_id, role, text)
                    for role, text in [("system", "Career advice"), ("user", "Python's next step?"),
                                       ("assistant", "Try SQL"), ("tool", "Found courses")]]
        self.store.add_message(pid, second.session_id, "user", "Separate conversation")
        reopened = MemoryStore(self.path)
        self.assertEqual(reopened.get_messages(pid, session.session_id), expected)
        self.assertEqual([m.message_id for m in expected], sorted(m.message_id for m in expected))
        self.assertEqual(len({m.message_id for m in expected}), 4)
        self.assertEqual({s.session_id for s in reopened.list_sessions(pid)},
                         {session.session_id, second.session_id})
        self.assertTrue(all(m.created_at.endswith("Z") for m in expected))

    def test_profile_and_session_isolation(self):
        pid, other_id = self.profile.profile_id, self.other.profile_id
        session = self.store.create_session(pid)
        other_session = self.store.create_session(other_id)
        self.store.add_message(pid, session.session_id, "user", "Private message")
        self.assertEqual(self.store.list_sessions(other_id), [other_session])
        self.assertEqual(self.store.get_messages(other_id, other_session.session_id), [])
        for owner, sid in [(other_id, session.session_id), (pid, other_session.session_id),
                           (pid, "missing"), ("unknown", session.session_id)]:
            with self.subTest(owner=owner, sid=sid):
                with self.assertRaises(KeyError):
                    self.store.get_messages(owner, sid)
                with self.assertRaises(KeyError):
                    self.store.add_message(owner, sid, "user", "Forbidden")
        self.assertEqual(len(self.store.get_messages(pid, session.session_id)), 1)

    def test_feedback_positive_negative_updated_and_isolated(self):
        pid, other_id = self.profile.profile_id, self.other.profile_id
        self.assertEqual(self.store.get_job_feedback(pid), {})
        self.store.set_job_feedback(pid, "j1", 1)
        self.store.set_job_feedback(pid, "j2", -1)
        self.store.set_job_feedback(other_id, "j1", -1)
        self.assertEqual(MemoryStore(self.path).get_job_feedback(pid), {"j1": 1, "j2": -1})
        self.store.set_job_feedback(pid, "j1", -1)
        self.store.set_job_feedback(pid, "j2", 1)
        self.store.set_job_feedback(pid, "j2", 1)
        self.assertEqual(self.store.get_job_feedback(pid), {"j1": -1, "j2": 1})
        self.assertEqual(self.store.get_job_feedback(other_id), {"j1": -1})

    def test_feedback_reset(self):
        pid = self.profile.profile_id
        self.store.set_job_feedback(pid, "j1", 1)
        self.store.set_job_feedback(self.other.profile_id, "j1", -1)
        self.store.clear_job_feedback(pid, "j1")
        self.store.clear_job_feedback(pid, "j1")
        self.assertEqual(MemoryStore(self.path).get_job_feedback(pid), {})
        self.assertEqual(self.store.get_job_feedback(self.other.profile_id), {"j1": -1})

    def test_feedback_contract_is_string_to_integer(self):
        self.store.set_job_feedback(self.profile.profile_id, "j1", 1)
        self.store.set_job_feedback(self.profile.profile_id, "j2", -1)
        feedback = self.store.get_job_feedback(self.profile.profile_id)
        self.assertIsInstance(feedback, dict)
        self.assertTrue(all(type(k) is str and type(v) is int for k, v in feedback.items()))
        self.assertEqual(set(feedback.values()), {-1, 1})

    def test_initialization_is_repeatable_and_preserves_data(self):
        pid = self.profile.profile_id
        session = self.store.create_session(pid)
        message = self.store.add_message(pid, session.session_id, "user", "Keep me")
        self.store.set_job_feedback(pid, "j1", -1)
        self.store.initialize()
        self.store.initialize()
        reopened = MemoryStore(self.path)
        self.assertEqual(reopened.get_profile(pid), self.profile)
        self.assertEqual(reopened.get_messages(pid, session.session_id), [message])
        self.assertEqual(reopened.get_job_feedback(pid), {"j1": -1})

    def test_unknown_profiles_cannot_create_or_read_owned_data(self):
        for operation in [lambda: self.store.create_session("unknown"),
                          lambda: self.store.list_sessions("unknown"),
                          lambda: self.store.set_job_feedback("unknown", "j1", 1),
                          lambda: self.store.get_job_feedback("unknown"),
                          lambda: self.store.clear_job_feedback("unknown", "j1")]:
            with self.assertRaises(KeyError):
                operation()

    def test_invalid_values_do_not_change_stored_data(self):
        pid = self.profile.profile_id
        session = self.store.create_session(pid)
        self.store.set_job_feedback(pid, "j1", 1)
        for value in [0, 2, -2, True, 1.0, "1", None]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.store.set_job_feedback(pid, "j1", value)
        for job_id in ["", " ", None, 1]:
            with self.subTest(job_id=job_id), self.assertRaises(ValueError):
                self.store.set_job_feedback(pid, job_id, 1)
        for profile_id in ["", " ", 1]:
            with self.subTest(profile_id=profile_id), self.assertRaises(ValueError):
                self.store.save_profile(Profile(profile_id=profile_id))
        with self.assertRaises(ValueError):
            self.store.add_message(pid, session.session_id, "invalid", "text")
        with self.assertRaises(ValueError):
            self.store.add_message(pid, session.session_id, "user", None)
        self.assertEqual(self.store.get_job_feedback(pid), {"j1": 1})
        self.assertEqual(self.store.get_messages(pid, session.session_id), [])

    def test_sql_characters_are_stored_as_data(self):
        pid = "person'); DROP TABLE profiles; --"
        job_id = "job'); DELETE FROM job_feedback; --"
        saved = self.store.save_profile(Profile(profile_id=pid, text="Quotes: ' and \""))
        self.store.set_job_feedback(pid, job_id, -1)
        session = self.store.create_session(pid)
        message = self.store.add_message(pid, session.session_id, "user", job_id)
        self.assertEqual(self.store.get_profile(pid), saved)
        self.assertEqual(self.store.get_job_feedback(pid), {job_id: -1})
        self.assertEqual(self.store.get_messages(pid, session.session_id), [message])
        self.assertEqual(self.store.get_profile(self.profile.profile_id), self.profile)

    def test_database_constraints_reject_invalid_ownership_and_feedback(self):
        pid = self.profile.profile_id
        session = self.store.create_session(pid)
        # closing(): sqlite3's own context manager commits but does not close, and Windows
        # can't delete the temp database while a connection is still open
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "INSERT INTO messages(profile_id, session_id, role, content) VALUES (?, ?, ?, ?)",
                    (self.other.profile_id, session.session_id, "user", "Wrong owner"),
                )
            with self.assertRaises(sqlite3.IntegrityError):
                connection.execute(
                    "INSERT INTO job_feedback(profile_id, job_id, value) VALUES (?, ?, ?)",
                    (pid, "j1", 0),
                )
        self.assertEqual(self.store.get_messages(pid, session.session_id), [])
        self.assertEqual(self.store.get_job_feedback(pid), {})

    def test_failed_write_rolls_back_and_next_connection_remains_usable(self):
        pid = self.profile.profile_id
        self.store.set_job_feedback(pid, "j1", 1)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            # FAIL leaves the update pending: the store must roll it back.
            connection.execute("""
                CREATE TRIGGER reject_feedback AFTER UPDATE ON job_feedback
                BEGIN SELECT RAISE(FAIL, 'simulated write failure'); END
            """)
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.set_job_feedback(pid, "j1", -1)
        self.assertEqual(MemoryStore(self.path).get_job_feedback(pid), {"j1": 1})
        self.store.set_job_feedback(pid, "j2", -1)
        self.assertEqual(self.store.get_job_feedback(pid), {"j1": 1, "j2": -1})

    def test_persistence_in_fresh_python_process(self):
        pid = self.profile.profile_id
        session = self.store.create_session(pid)
        self.store.add_message(pid, session.session_id, "user", "Remember this")
        self.store.set_job_feedback(pid, "j1", -1)
        code = """
import json, sys
from skillpath.memory import MemoryStore
s = MemoryStore(sys.argv[1])
p = s.get_profile(sys.argv[2])
print(json.dumps([p.skills, [m.content for m in s.get_messages(p.profile_id, sys.argv[3])],
                  s.get_job_feedback(p.profile_id), len(s.list_sessions(p.profile_id))]))
"""
        environment = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
        result = subprocess.run(
            [sys.executable, "-B", "-c", code, str(self.path), pid, session.session_id],
            env=environment, check=True, capture_output=True, text=True,
        )
        self.assertEqual(json.loads(result.stdout), [["Python", "SQL"], ["Remember this"], {"j1": -1}, 1])

    def test_shared_store_supports_independent_thread_connections(self):
        pid = self.profile.profile_id
        session = self.store.create_session(pid)
        def add(index):
            return self.store.add_message(pid, session.session_id, "user", str(index))
        with ThreadPoolExecutor(max_workers=4) as pool:
            messages = list(pool.map(add, range(12)))
        self.assertEqual(len({m.message_id for m in messages}), 12)
        self.assertEqual({m.content for m in self.store.get_messages(pid, session.session_id)},
                         {str(i) for i in range(12)})

    def test_memory_database_path_is_rejected(self):
        with self.assertRaises(ValueError):
            MemoryStore(":memory:")

    @unittest.skipUnless(available("dotenv"), "python-dotenv not installed; config integration unavailable")
    def test_default_path_uses_existing_config(self):
        with patch("skillpath.config.DB_PATH", self.path):
            self.assertEqual(MemoryStore().get_profile(self.profile.profile_id), self.profile)

    @unittest.skipUnless(available("pandas", "numpy", "dotenv", "mlxtend", "pytest"),
                         "hybrid test dependencies unavailable (pandas, numpy, python-dotenv, mlxtend, pytest)")
    def test_stored_feedback_drives_existing_hybrid(self):
        import numpy as np
        import pandas as pd
        from skillpath.recsys import hybrid, rules
        from conftest import TOY_JOBS

        class Fixed:
            job_vectors = np.eye(len(TOY_JOBS), dtype=np.float32)

            def scores(self, profile):
                return np.ones(len(TOY_JOBS))

        pid = self.profile.profile_id
        self.store.set_job_feedback(pid, "j1", -1)
        self.store.set_job_feedback(pid, "j3", 1)
        with patch.object(hybrid, "load_jobs", return_value=TOY_JOBS), \
             patch.object(rules, "related_skills", return_value=pd.DataFrame({"skill": []})):
            recommender = hybrid.HybridRecommender(Fixed(), Fixed())
            feedback = MemoryStore(self.path).get_job_feedback(pid)
            results = recommender.recommend(self.profile, k=4, feedback=feedback)
            self.assertNotIn("j1", results["job_id"].tolist())
            features = recommender.features(self.profile, feedback=feedback)
            self.assertEqual(features["feedback"].tolist(), [0.0, 0.0, 1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
