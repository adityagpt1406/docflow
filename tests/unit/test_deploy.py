"""The Hugging Face Space deployment: bundle contents, upload calls, and the Space's settings."""

import importlib.util
import re
import shlex
from pathlib import Path

import pytest

from docflow.config import Settings

ROOT = Path(__file__).resolve().parents[2]
SPACE_DOCKERFILE = ROOT / "deploy" / "demo" / "Dockerfile"
spec = importlib.util.spec_from_file_location("hf_deploy", ROOT / "deploy" / "huggingface" / "deploy.py")
hf_deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hf_deploy)


def dockerfile_env(path: Path) -> dict[str, str]:
    """The runtime ENV block of a Dockerfile (the last ENV instruction), with line continuations joined."""
    text = re.sub(r"\\\n", " ", path.read_text())
    blocks = [line[4:] for line in text.splitlines() if line.startswith("ENV ")]
    return dict(item.split("=", 1) for item in shlex.split(blocks[-1]))


def test_space_settings_pass_the_public_demo_safety_checks(monkeypatch, tmp_path):
    env = dockerfile_env(SPACE_DOCKERFILE)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    settings = Settings(_env_file=None)
    settings.assert_production_safe()  # raises if the Space would refuse to start
    assert (settings.env, settings.demo_public_key) == ("demo", "demo-visitor")
    assert settings.api_key_table()["demo-visitor"][0] == "reviewer" and settings.max_documents > 0
    assert env["PORT"] == "8000" and "EXPOSE 8000" in SPACE_DOCKERFILE.read_text()


def test_render_blueprint_builds_the_demo_container_for_free():
    import yaml

    service = yaml.safe_load((ROOT / "render.yaml").read_text())["services"][0]
    assert (service["type"], service["runtime"], service["plan"]) == ("web", "docker", "free")
    assert (ROOT / service["dockerfilePath"]).resolve() == SPACE_DOCKERFILE and service["dockerContext"] == "."
    assert service["healthCheckPath"] == "/healthz"
    dockerfile = SPACE_DOCKERFILE.read_text()
    for src in re.findall(r"^COPY (?:--chown=\S+ )?(\S+)", dockerfile, re.M):
        if not src.startswith("--from"):  # copies from the UI build stage, not from the context
            assert (ROOT / src).exists(), src  # the repository root is the build context


def test_hugging_face_bundle_adjusts_port_and_framing(tmp_path):
    bundle = hf_deploy.build_bundle(tmp_path / "space")
    text = (bundle / "Dockerfile").read_text()
    assert "PORT=7860" in text and "EXPOSE 7860" in text and "DOCFLOW_FRAME_ANCESTORS=https://huggingface.co" in text


def test_space_card_config_matches_the_container():
    card = (ROOT / "deploy" / "huggingface" / "README.md").read_text()
    header = card.split("---")[1]
    assert "sdk: docker" in header and "app_port: 7860" in header
    description = re.search(r"short_description: (.+)", header).group(1)
    assert len(description) <= 60


def test_bundle_has_what_the_dockerfile_copies_and_nothing_stale(tmp_path):
    bundle = hf_deploy.build_bundle(tmp_path / "space", source_url="https://github.com/someone/docflow")
    for needed in ("Dockerfile", "README.md", "PROJECT_README.md", "pyproject.toml", "alembic.ini",
                   "docflow/api/app.py", "evals/datasets/invoices_v1/labels.jsonl", "migrations/env.py",
                   "frontend/package.json", "frontend/package-lock.json", "evals/reports/latest.json"):
        assert (bundle / needed).exists(), needed
    copies = re.findall(r"^COPY (?:--chown=\S+ )?(\S+)", (bundle / "Dockerfile").read_text(), re.M)
    for src in copies:
        for part in src.split():
            if not part.startswith("--from"):
                assert (bundle / part).exists(), part
    names = {p.name for p in bundle.rglob("*")}
    assert not names & {"__pycache__", "node_modules", "dist", "predictions.jsonl"}
    readme = (bundle / "README.md").read_text()
    assert "{source_link}" not in readme and "[GitHub](https://github.com/someone/docflow)" in readme


class FakeApi:
    def __init__(self):
        self.calls = []

    def whoami(self):
        return {"name": "aditya"}

    def create_repo(self, repo_id, **kw):
        self.calls.append(("create_repo", repo_id, kw))

    def add_space_secret(self, repo_id, key, value):
        self.calls.append(("add_space_secret", repo_id, key, value))

    def upload_folder(self, **kw):
        self.calls.append(("upload_folder", kw["repo_id"], kw))


def test_deploy_creates_a_docker_space_and_uploads(tmp_path):
    api = FakeApi()
    result = hf_deploy.deploy(None, tmp_path, private=False, with_admin=False, api=api)
    assert result == {"space": "https://huggingface.co/spaces/aditya/docflow", "app": "https://aditya-docflow.hf.space"}
    (_, repo, kw), (_, _, upload) = api.calls
    assert repo == "aditya/docflow" and kw["space_sdk"] == "docker" and kw["exist_ok"] is True
    assert upload["repo_type"] == "space" and upload["folder_path"] == str(tmp_path)


def test_admin_key_is_a_secret_and_keeps_the_demo_key(tmp_path):
    api = FakeApi()
    result = hf_deploy.deploy("aditya/DocFlow_Demo", tmp_path, private=True, with_admin=True, api=api)
    _, _, key, value = api.calls[1]
    assert key == "DOCFLOW_API_KEYS" and value == f"{result['admin_key']}:admin:Owner,demo-visitor:reviewer:Demo visitor"
    assert len(result["admin_key"]) >= 32 and result["app"] == "https://aditya-docflow-demo.hf.space"
    Settings(_env_file=None, env="demo", api_keys=value, demo_public_key="demo-visitor",
             mock_erp_enabled=False).assert_production_safe()


def test_dry_run_builds_without_uploading(tmp_path, capsys):
    assert hf_deploy.main(["--dry-run", "--out", str(tmp_path / "space")]) == 0
    assert "Built the Space folder" in capsys.readouterr().out and (tmp_path / "space" / "Dockerfile").exists()


@pytest.mark.parametrize("dockerfile", [ROOT / "Dockerfile", SPACE_DOCKERFILE])
def test_containers_run_as_uid_1000_on_the_configured_port(dockerfile):
    text = dockerfile.read_text()
    assert "--uid 1000" in text and "--port ${PORT}" in text and "USER app" in text
