import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parent


class DataBranchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.origin = root / "origin.git"
        self.seed = root / "seed"
        self.log = root / "gh.log"
        self.env = os.environ.copy()
        self.env.update(
            GH_TOKEN="test-token",
            GITHUB_SERVER_URL="https://github.com",
            GITHUB_REPOSITORY="owner/repo",
            GH_LOG=str(self.log),
            GIT_CONFIG_COUNT="0",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
            PATH=f"{root}:{self.env['PATH']}",
        )
        gh = root / "gh"
        gh.write_text(
            "#!/bin/sh\n"
            "echo \"$*\" >> \"$GH_LOG\"\n"
            "if [ \"$2\" = list ]; then\n"
            "  [ \"${GH_PR_EXISTS:-0}\" = 1 ] && echo 42\n"
            "  exit 0\n"
            "fi\n"
            "cat >/dev/null\n"
        )
        gh.chmod(0o755)
        self.run_cmd(root, "git", "init", "--bare", str(self.origin))
        self.run_cmd(root, "git", "init", "-b", "main", str(self.seed))
        self.run_cmd(self.seed, "git", "config", "user.name", "Test")
        self.run_cmd(self.seed, "git", "config", "user.email", "test@example.com")
        (self.seed / "data.csv").write_text("initial\n")
        (self.seed / "other.csv").write_text("initial\n")
        self.run_cmd(self.seed, "git", "add", "data.csv", "other.csv")
        self.run_cmd(self.seed, "git", "commit", "-m", "Initial")
        self.run_cmd(self.seed, "git", "remote", "add", "origin", str(self.origin))
        self.run_cmd(self.seed, "git", "push", "-u", "origin", "main")
        self.root = root

    def run_cmd(self, cwd, *args, check=True):
        return subprocess.run(
            args, cwd=cwd, env=self.env, check=check, text=True, capture_output=True
        )

    def checkout(self, name):
        path = self.root / name
        self.run_cmd(self.root, "git", "clone", "-b", "main", str(self.origin), str(path))
        return path

    def prepare(self, path, check=True):
        return self.run_cmd(path, "bash", str(SCRIPTS / "prepare-data-branch.sh"), check=check)

    def publish(self, path):
        return self.run_cmd(
            path, "bash", str(SCRIPTS / "publish-data-branch.sh"), "Data update"
        )

    def test_creates_then_updates_shared_branch_and_pr(self):
        first = self.checkout("first")
        self.prepare(first)
        self.publish(first)
        self.assertFalse(self.log.exists())

        (first / "data.csv").write_text("first update\n")
        self.run_cmd(first, "git", "add", "data.csv")
        self.publish(first)
        self.assertIn("pr create", self.log.read_text())

        second = self.checkout("second")
        self.prepare(second)
        self.assertEqual((second / "data.csv").read_text(), "first update\n")
        (second / "extra.csv").write_text("second update\n")
        self.run_cmd(second, "git", "add", "extra.csv")
        self.env["GH_PR_EXISTS"] = "1"
        self.publish(second)
        self.assertEqual(self.log.read_text().count("pr create"), 1)

        third = self.checkout("third")
        self.prepare(third)
        self.assertEqual((third / "data.csv").read_text(), "first update\n")
        self.assertEqual((third / "extra.csv").read_text(), "second update\n")
        self.env["GH_PR_EXISTS"] = "0"
        self.publish(third)
        self.assertEqual(self.log.read_text().count("pr create"), 2)

    def test_conflicting_main_change_fails_before_collection(self):
        first = self.checkout("first")
        self.prepare(first)
        (first / "data.csv").write_text("branch change\n")
        self.run_cmd(first, "git", "add", "data.csv")
        self.publish(first)

        (self.seed / "data.csv").write_text("main change\n")
        self.run_cmd(self.seed, "git", "add", "data.csv")
        self.run_cmd(self.seed, "git", "commit", "-m", "Main change")
        self.run_cmd(self.seed, "git", "push")
        second = self.checkout("second")
        result = self.prepare(second, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("CONFLICT", result.stdout)

    def test_merges_new_main_without_dropping_pending_outputs(self):
        first = self.checkout("first")
        self.prepare(first)
        (first / "pending.csv").write_text("pending data\n")
        self.run_cmd(first, "git", "add", "pending.csv")
        self.publish(first)

        (self.seed / "other.csv").write_text("main update\n")
        self.run_cmd(self.seed, "git", "add", "other.csv")
        self.run_cmd(self.seed, "git", "commit", "-m", "Main update")
        self.run_cmd(self.seed, "git", "push")
        second = self.checkout("second")
        self.prepare(second)
        self.assertEqual((second / "pending.csv").read_text(), "pending data\n")
        self.assertEqual((second / "other.csv").read_text(), "main update\n")
        self.env["GH_PR_EXISTS"] = "1"
        self.publish(second)

    def test_discards_unstaged_outputs_before_merging_new_main(self):
        collector = self.checkout("collector")
        self.prepare(collector)
        (collector / "data.csv").write_text("selected output\n")
        (collector / "other.csv").write_text("unstaged output\n")
        self.run_cmd(collector, "git", "add", "data.csv")

        (self.seed / "other.csv").write_text("main update\n")
        self.run_cmd(self.seed, "git", "add", "other.csv")
        self.run_cmd(self.seed, "git", "commit", "-m", "Main update")
        self.run_cmd(self.seed, "git", "push")
        self.publish(collector)
        self.assertEqual((collector / "data.csv").read_text(), "selected output\n")
        self.assertEqual((collector / "other.csv").read_text(), "main update\n")


if __name__ == "__main__":
    unittest.main()
