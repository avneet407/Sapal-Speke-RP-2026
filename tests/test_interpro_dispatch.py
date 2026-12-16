"""
Unit tests for how submitting_to_InterPro.py sends queued jobs when EBI does not reply, and for
its retry option. Uses a fake EBI client and a temporary database: nothing is sent.

Run with:   python tests/test_interpro_dispatch.py   (no pytest needed)
     or:    python -m pytest tests/                  (if pytest is installed)
"""

import logging
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT_FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_FOLDER))
sys.path.insert(0, str(ROOT_FOLDER / "5a_protein_sequence"))

import submitting_to_InterPro as interpro
from submitting_to_InterPro import InterProAPIError, InterProConfig, submit_sequences

logging.disable(logging.CRITICAL)   # the failures below are deliberate


class FakeEBI:
    """Gives one outcome per submission: "ok", "timeout" (no reply) or "invalid" (rejected)."""
    def __init__(self, outcomes):
        self.outcomes, self.calls = outcomes, 0

    def submit(self, *args, **kwargs):
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if outcome != "ok":
            raise InterProAPIError(outcome, submission_uncertain=outcome == "timeout")
        return f"job{self.calls}"


def dispatch(outcomes, n_proteins):
    """Submit n_proteins; returns the number of calls to EBI and the jobs' statuses in order."""
    proteins = {i: (f"T{i}", "M" + "A" * i) for i in range(1, n_proteins + 1)}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path, client = Path(folder) / "test.sqlite3", FakeEBI(outcomes)
        submit_sequences("GENE", proteins, email="test@example.com", db_path=path,
                         config=InterProConfig(submission_delay_seconds=0), client=client)
        connection = sqlite3.connect(path)
        statuses = [row[0] for row in connection.execute("SELECT status FROM jobs ORDER BY id")]
        connection.close()
    return client.calls, statuses


def test_one_timeout_is_skipped():
    assert dispatch(["ok", "timeout", "ok", "ok"], 4) == (
        4, ["RUNNING", "SUBMISSION_UNKNOWN", "RUNNING", "RUNNING"])


def test_three_in_a_row_stop_the_pass():
    assert dispatch(["ok", "timeout", "timeout", "timeout"], 6) == (
        4, ["RUNNING"] + ["SUBMISSION_UNKNOWN"] * 3 + ["QUEUED"] * 2)


def test_any_reply_resets_the_count():
    for reply, status in (("ok", "RUNNING"), ("invalid", "FAILED")):
        calls, statuses = dispatch(["timeout", "timeout", reply, "timeout", "timeout", "ok"], 6)
        assert calls == 6 and statuses[2] == status and statuses[5] == "RUNNING"


def test_default_timeout():
    assert InterProConfig().request_timeout_seconds == 180


def make_jobs(path, histories):
    """One protein per history; each history lists that protein's job statuses, oldest first."""
    interpro.initialize_database(path)
    connection = sqlite3.connect(path)
    for number, history in enumerate(histories):
        connection.execute("INSERT INTO sequences VALUES (?, 'MA', 'now')", (f"p{number}",))
        connection.execute("INSERT INTO isoforms VALUES (?, 'iso', 'GENE', 1, 'T')", (f"p{number}",))
        for status in history:
            connection.execute("INSERT INTO jobs(sequence_hash, status, attempt, email, created_at, "
                               "updated_at) VALUES (?, ?, 3, 'a@example.com', 'now', 'now')",
                               (f"p{number}", status))
    connection.commit()
    connection.close()


def jobs_in(path):
    connection = sqlite3.connect(path)
    rows = connection.execute("SELECT sequence_hash, status, attempt FROM jobs ORDER BY id").fetchall()
    connection.close()
    return rows


def test_retry_picks_only_failed_proteins():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        path = Path(folder) / "test.sqlite3"
        make_jobs(path, [["FAILED"], ["FINISHED"], ["FAILED", "FINISHED"], ["FINISHED", "FAILED"],
                         ["FAILED", "QUEUED"], ["FAILED", "FAILED"], ["EXPIRED"], ["RUNNING"]])
        assert interpro.count_failed(path) == 3
        assert interpro.requeue_failed(path) == 3
        assert jobs_in(path)[-3:] == [("p0", "QUEUED", 1), ("p5", "QUEUED", 1), ("p6", "QUEUED", 1)]
        assert interpro.requeue_failed(path) == 0   # asking twice does not queue them twice


def test_retry_from_the_menu():
    """Choosing "retry" then "y" sends the failed protein and waits; "n" changes nothing."""
    saved = (interpro.count_failed.__defaults__, interpro.DEFAULT_DB_PATH, interpro.InterProScanClient,
             interpro.check_jobs, interpro._interactive_input)
    try:
        for answer, expected in (("n", [("p0", "FAILED", 3)]),
                                 ("y", [("p0", "FAILED", 3), ("p0", "RUNNING", 1)])):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                path = Path(folder) / "test.sqlite3"
                make_jobs(path, [["FAILED"]])
                answers, watched = iter(["retry", answer, "q"]), []

                def check_once(**options):   # one pass, so the test does not wait 150 seconds
                    watched.append(options["watch"])
                    return saved[3](**{**options, "watch": False})

                interpro.count_failed.__defaults__ = (path,)
                interpro.DEFAULT_DB_PATH = path
                interpro.InterProScanClient = lambda config: FakeEBI(["ok"])
                interpro.check_jobs = check_once
                interpro._interactive_input = lambda prompt: next(answers)
                assert interpro._run_interactive() == 0
                assert jobs_in(path) == expected and watched == ([True] if answer == "y" else [])
    finally:
        (interpro.count_failed.__defaults__, interpro.DEFAULT_DB_PATH, interpro.InterProScanClient,
         interpro.check_jobs, interpro._interactive_input) = saved


if __name__ == "__main__":
    tests = [value for name, value in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"passed: {test.__name__}")
    print(f"All {len(tests)} tests passed.")
