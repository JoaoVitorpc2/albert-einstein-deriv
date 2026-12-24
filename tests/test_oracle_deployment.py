from __future__ import annotations
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class OracleEntrypointTests(unittest.TestCase):
    def test_entrypoint_loads_private_secrets_and_execs_command(self) -> None:
        from cryptography.fernet import Fernet
        payload = {
            "DATABASE_URL": "postgresql://app:secret@db:5432/app",
            "RUNNER_ENCRYPTION_KEY": Fernet.generate_key().decode("ascii"),
            "RUNNER_INTERNAL_SECRET": "x" * 48,
        }
        with tempfile.TemporaryDirectory() as directory:
            secret_file = Path(directory) / "secrets.json"
            secret_file.write_text(json.dumps(payload), encoding="utf-8")
            env = os.environ.copy()
            env["EINSTEIN_SECRETS_FILE"] = str(secret_file)
            proc = subprocess.run(
                [sys.executable, str(ROOT / "deploy" / "entrypoint.py"),
                 sys.executable, "-c",
                 "import os; assert os.environ['RUNNER_WORKER_ENABLED']=='true'; print('entrypoint-ok')"],
                env=env, check=True, capture_output=True, text=True,
            )
            self.assertIn("entrypoint-ok", proc.stdout)

    def test_entrypoint_rejects_missing_secrets(self) -> None:
        env = os.environ.copy()
        env["EINSTEIN_SECRETS_FILE"] = "/missing/oracle-runtime-secrets.json"
        proc = subprocess.run(
            [sys.executable, str(ROOT / "deploy" / "entrypoint.py"),
             sys.executable, "-c", "pass"],
            env=env, capture_output=True, text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Arquivo de segredos", proc.stderr)

    def test_compose_defines_database_web_worker_and_https(self) -> None:
        compose = (ROOT / "deploy" / "oracle-compose.yml").read_text(encoding="utf-8")
        self.assertIn("postgres:18-alpine", compose)
        self.assertIn("RUNNER_API_URL: http://web:8000", compose)
        self.assertIn('RUNNER_WORKER_ENABLED: "true"', compose)
        self.assertIn("condition: service_healthy", compose)
        self.assertIn('"443:443"', compose)
        self.assertIn("../runtime-secrets.json:/run/secrets/albert-einstein.json:ro", compose)
        self.assertIn("postgres-data:/var/lib/postgresql", compose)

    def test_installer_creates_backup_before_restore_and_checks_counts(self) -> None:
        installer = (ROOT / "scripts" / "oracle-install.sh").read_text(encoding="utf-8")
        self.assertLess(installer.index("pg_dump"), installer.index("pg_restore"))
        self.assertIn("verify_migration.py", installer)
        self.assertIn("RUNNER_ENCRYPTION_KEY original", installer)
        self.assertIn("backups/neon-before-oracle.dump", installer)
        self.assertNotIn("docker compose down -v", installer)

    def test_updater_keeps_volumes_and_secrets(self) -> None:
        updater = (ROOT / "scripts" / "oracle-update.sh").read_text(encoding="utf-8")
        self.assertIn("git pull --ff-only origin main", updater)
        self.assertNotIn("down -v", updater)
        self.assertIn("runtime-secrets.json", updater)

if __name__ == "__main__":
    unittest.main()
