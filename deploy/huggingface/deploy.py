"""Publish DocFlow's public demo to a Hugging Face Space (Docker SDK).

Note: since late 2026, Hugging Face requires a PRO subscription for Docker Spaces, including on
cpu-basic hardware. For a free host, use render.yaml (see the README).

    pip install huggingface_hub
    hf auth login                                   # paste a Hugging Face token with write access
    python deploy/huggingface/deploy.py             # creates YOUR_USERNAME/docflow and uploads
    python deploy/huggingface/deploy.py --dry-run   # only builds the Space folder, to inspect it

The Space builds the container itself (about 10 minutes the first time) and then serves the app.
Your token stays on your machine: this script uses the login saved by `hf auth login`.
Run it again after changing the code; it replaces the Space's files.
"""

from __future__ import annotations

import argparse
import secrets
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
COPY = ["pyproject.toml", "alembic.ini", "docflow", "evals", "migrations", "frontend", "docs/screenshots"]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "node_modules", "dist", ".pytest_cache", "predictions.jsonl")
DEMO_KEYS = "demo-visitor:reviewer:Demo visitor"


def build_bundle(out: Path, source_url: str | None = None) -> Path:
    """Assemble the Space repository: the app, a Space README with its config header, and the Space Dockerfile."""
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in COPY:
        src = ROOT / name
        if src.is_dir():
            shutil.copytree(src, out / name, ignore=SKIP)
        elif src.exists():
            shutil.copy2(src, out / name)
    dockerfile = (HERE.parent / "demo" / "Dockerfile").read_text()
    dockerfile = dockerfile.replace('DOCFLOW_FRAME_ANCESTORS=""', "DOCFLOW_FRAME_ANCESTORS=https://huggingface.co")
    dockerfile = dockerfile.replace("PORT=8000", "PORT=7860").replace("EXPOSE 8000", "EXPOSE 7860")
    (out / "Dockerfile").write_text(dockerfile)
    shutil.copy2(ROOT / "README.md", out / "PROJECT_README.md")
    link = f" The source code is on [GitHub]({source_url})." if source_url else ""
    readme = (HERE / "README.md").read_text().replace("{source_link}", link)
    (out / "README.md").write_text(readme)
    return out


def space_url(repo_id: str) -> str:
    """The app's own address: owner-name.hf.space, lower case, with dots and underscores as hyphens."""
    owner, name = repo_id.split("/", 1)
    subdomain = f"{owner}-{name}".lower().replace("_", "-").replace(".", "-")
    while "--" in subdomain:
        subdomain = subdomain.replace("--", "-")
    return f"https://{subdomain}.hf.space"


def deploy(repo_id: str | None, bundle: Path, private: bool, with_admin: bool, api=None) -> dict[str, str]:
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    user = api.whoami()["name"]  # fails clearly when not logged in
    repo_id = repo_id or f"{user}/docflow"
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", private=private, exist_ok=True)
    admin_key = None
    if with_admin:
        admin_key = secrets.token_urlsafe(24)
        api.add_space_secret(repo_id, "DOCFLOW_API_KEYS", f"{admin_key}:admin:Owner,{DEMO_KEYS}")
    api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=str(bundle),
                      commit_message="Deploy DocFlow demo",
                      delete_patterns=["docflow/**", "evals/**", "frontend/**", "migrations/**", "docs/**"])
    result = {"space": f"https://huggingface.co/spaces/{repo_id}", "app": space_url(repo_id)}
    if admin_key:
        result["admin_key"] = admin_key
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--space", help="owner/name of the Space (default: YOUR_USERNAME/docflow)")
    parser.add_argument("--source-url", help="link to the source code, shown on the Space page")
    parser.add_argument("--private", action="store_true", help="create the Space as private")
    parser.add_argument("--with-admin", action="store_true",
                        help="also create an admin key (stored as a Space secret, printed once)")
    parser.add_argument("--dry-run", action="store_true", help="build the Space folder and stop")
    parser.add_argument("--out", type=Path, help="where to build the Space folder (default: a temporary folder)")
    args = parser.parse_args(argv)

    out = args.out or Path(tempfile.mkdtemp(prefix="docflow-space-")) / "space"
    bundle = build_bundle(out, args.source_url)
    files = sum(1 for p in bundle.rglob("*") if p.is_file())
    print(f"Built the Space folder: {bundle} ({files} files)")
    if args.dry_run:
        return 0
    try:
        result = deploy(args.space, bundle, args.private, args.with_admin)
    except ImportError:
        print("Install the Hugging Face client first: pip install huggingface_hub", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 - explain the common refusal instead of a traceback
        if "402" in str(exc):
            print("Hugging Face refused: Docker Spaces need a PRO subscription. Use render.yaml instead "
                  "(see the README section on publishing a free public demo).", file=sys.stderr)
            return 1
        raise
    print("\nUploaded. Hugging Face is building the container now (about 10 minutes the first time).")
    print(f"  Space page: {result['space']}")
    print(f"  App:        {result['app']}")
    if "admin_key" in result:
        print(f"  Admin key:  {result['admin_key']}  (shown only now; also stored as a Space secret)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
