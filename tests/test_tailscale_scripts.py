import os
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY = REPO_ROOT / "deploy.sh"
RUN_FEDERATED = REPO_ROOT / "run_fd002_federated.sh"


def clean_transport_env():
    env = os.environ.copy()
    for name in (
        "FL_CA_CERT",
        "FL_CLIENT_CERT",
        "FL_CLIENT_KEY",
        "FL_SERVER_CERT",
        "FL_SERVER_KEY",
        "RPI_CA_CERT",
        "RPI_CLIENT_CERT",
        "RPI_CLIENT_KEY",
        "INSECURE",
    ):
        env.pop(name, None)
    return env


class TailscaleScriptTests(unittest.TestCase):
    def run_script(self, script, *args, env=None):
        return subprocess.run(
            ["bash", str(script), *args],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_scripts_have_valid_bash_syntax(self):
        for script in (DEPLOY, RUN_FEDERATED):
            with self.subTest(script=script.name):
                result = subprocess.run(
                    ["bash", "-n", str(script)],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_scripts_do_not_create_symlinks(self):
        for script in (DEPLOY, RUN_FEDERATED):
            with self.subTest(script=script.name):
                contents = script.read_text()
                self.assertNotIn("ln -s", contents)
                self.assertNotIn("ln -sf", contents)

    def test_deploy_help(self):
        result = self.run_script(DEPLOY, "--help", env=clean_transport_env())
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--include-server", result.stdout)
        self.assertIn("--insecure", result.stdout)

    def test_deploy_requires_complete_client_certificates(self):
        result = self.run_script(DEPLOY, env=clean_transport_env())
        self.assertEqual(result.returncode, 2)
        self.assertIn("requires CA, client certificate and key", result.stderr)

    def test_deploy_rejects_insecure_certificate_conflict(self):
        env = clean_transport_env()
        env["FL_CA_CERT"] = "/etc/fedpdm/ca.pem"
        result = self.run_script(DEPLOY, "--insecure", env=env)
        self.assertEqual(result.returncode, 2)
        self.assertIn("conflicts with TLS paths", result.stderr)

    def test_deploy_uses_tailscale_targets_and_identical_security_exclusions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            rsync_log = temp_path / "rsync.log"
            mock_rsync = temp_path / "rsync"
            mock_rsync.write_text(
                "#!/bin/sh\n"
                "printf '%s\\n' \"$*\" >> \"$RSYNC_LOG\"\n"
            )
            mock_rsync.chmod(0o755)

            env = clean_transport_env()
            env.update(
                {
                    "PATH": f"{temp_dir}{os.pathsep}{env['PATH']}",
                    "RSYNC_LOG": str(rsync_log),
                    "RPI1_HOST": "edge-one@100.81.53.84",
                    "RPI2_HOST": "edge-two@100.117.114.55",
                    "PCUBUNTU_HOST": "trainer@100.90.243.105",
                    "SERVER_REMOTE_DIR": "/srv/fedpdm/",
                }
            )
            result = self.run_script(
                DEPLOY, "--insecure", "--include-server", env=env
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            calls = rsync_log.read_text().splitlines()
            self.assertEqual(len(calls), 3)
            self.assertIn("edge-one@100.81.53.84:~/fedpdm_client/", calls[0])
            self.assertIn("edge-two@100.117.114.55:~/fedpdm_client/", calls[1])
            self.assertIn("trainer@100.90.243.105:/srv/fedpdm/", calls[2])

            exclusions = (
                ".git",
                ".agent-office",
                ".agents",
                ".codex",
                ".aws",
                "results",
                "venv",
                ".venv",
                "__pycache__",
                "*.pem",
                "*.key",
                "*.crt",
                "*.p12",
                "*.pfx",
            )
            for call in calls:
                self.assertIn("--no-links", call)
                for exclusion in exclusions:
                    self.assertIn(f"--exclude {exclusion}", call)

    def test_runner_requires_explicit_transport_mode(self):
        result = self.run_script(RUN_FEDERATED, env=clean_transport_env())
        self.assertEqual(result.returncode, 2)
        self.assertIn("Choose one Federated Learning transport mode", result.stderr)
        self.assertIn("INSECURE=1", result.stderr)


if __name__ == "__main__":
    unittest.main()
