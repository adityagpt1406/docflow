"""Application configuration.

Everything is read from environment variables prefixed with ``DOCFLOW_`` (12-factor style),
optionally from a ``.env`` file. ``Settings.assert_production_safe`` refuses to boot a
``prod`` deployment that still uses development defaults.
"""

from __future__ import annotations

import re
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROLES = {"admin", "reviewer", "ingest"}
ORIGIN_RE = re.compile(r"https?://[A-Za-z0-9.-]+(:\d{1,5})?")


class InsecureConfigError(RuntimeError):
    """Raised when a production deployment is configured with unsafe defaults."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DOCFLOW_", env_file=".env", extra="ignore")

    # --- runtime -----------------------------------------------------------------------
    env: str = "dev"  # dev | test | prod
    database_url: str = "sqlite:///./data/docflow.db"
    data_dir: Path = Path("./data")
    auto_create_schema: bool = True  # prod: run `alembic upgrade head` instead
    embedded_worker: bool = True  # run a worker thread inside the API process (dev convenience)
    log_level: str = "INFO"
    log_json: bool = True

    # --- security ------------------------------------------------------------------------
    # Comma-separated "key:role:display name" entries. Roles: admin, reviewer, ingest.
    api_keys: SecretStr = SecretStr(
        "dev-admin-key:admin:Admin,dev-reviewer-key:reviewer:Reviewer,dev-ingest-key:ingest:Ingest bot"
    )
    cors_origins: str = "http://localhost:5173"
    upload_rate_per_minute: int = 120

    # --- ingest guardrails ---------------------------------------------------------------
    max_upload_mb: float = 20.0
    max_pages: int = 30

    # --- extraction ----------------------------------------------------------------------
    # Ordered provider chain. Each model entry runs the extraction agent (read, check, revise); "heuristic" is
    # the rule-based offline fallback. Examples:
    #   "openai:qwen2.5:7b,heuristic"      (a free open-source model on Ollama, rules only if it is down)
    #   "anthropic:claude-haiku-5-5,anthropic:claude-sonnet-5-5,heuristic"  (cascade + fallback)
    #   "heuristic"                        (no model: offline tests and CI only, not the product)
    extractor_chain: str = "heuristic"
    # A rule-based second opinion on model output. Off by default: rules miss unfamiliar layouts, so on a
    # generic invoice stream they mostly penalise correct model readings.
    cross_check_with_heuristic: bool = False
    agent_max_revisions: int = 2  # rounds of check-and-revise after the first read (0 = a single read)
    escalate_below_confidence: float = 0.85
    review_on_degraded: bool = True
    anthropic_api_key: SecretStr | None = None
    anthropic_base_url: str = "https://api.anthropic.com"
    anthropic_version: str = "2023-06-01"
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    llm_temperature: float | None = 0.0
    llm_timeout_s: float = 60.0
    llm_max_retries: int = 3
    llm_max_input_chars: int = 60_000
    llm_max_output_tokens: int = 2048
    llm_request_evidence: bool = False  # ask models for evidence quotes (DocFlow grounds values itself)
    openai_json_mode: bool = True  # send response_format=json_object; turn off for servers that reject it
    # Send page images to vision models (for example qwen2.5vl on Ollama, Claude, GPT-4o). Images can't be
    # PII-tokenised: bank details and e-mail addresses printed on the page reach the provider. Keep it off
    # for remote providers unless your agreement with them covers that data.
    llm_send_page_images: bool = False
    llm_image_dpi: int = 150
    llm_max_images: int = 3
    circuit_breaker_failures: int = 5
    circuit_breaker_cooldown_s: float = 60.0
    # USD per 1M tokens, "model=input/output;model2=input/output". Copy from your provider's price list.
    model_prices: str = ""

    # --- validation & routing ------------------------------------------------------------
    auto_approve_min_confidence: float = 0.90  # every required field must reach this
    optional_field_min_confidence: float = 0.80  # every other non-empty field must reach this
    approval_amount_limit: Decimal = Decimal("10000")
    shadow_mode: bool = False
    amount_tolerance: Decimal = Decimal("0.02")
    max_invoice_age_days: int = 365
    allowed_currencies: str = "USD,EUR,GBP,CAD,CHF,AUD,INR,JPY"
    vendor_match_threshold: float = 88.0
    po_overrun_tolerance_pct: Decimal = Decimal("5")
    # Your organisation's PO number format; any match the extractor did not capture forces review.
    po_number_pattern: str = r"\bPO-?\d{6,12}\b"
    own_vat_ids: str = ""  # your own (buyer) VAT IDs, comma-separated; never flagged as unaccounted

    # --- queue / worker ------------------------------------------------------------------
    worker_poll_interval_s: float = 1.0
    job_max_attempts: int = 5
    job_backoff_base_s: float = 2.0
    job_backoff_max_s: float = 300.0
    # A job's lease must outlast its slowest run: the agent's reads and revisions, each with retries and timeouts.
    job_lease_s: float = 900.0

    # --- export --------------------------------------------------------------------------
    export_connector: str = "file"  # file | webhook
    webhook_url: str = "http://localhost:8000/mock-erp/invoices"
    webhook_secret: SecretStr = SecretStr("dev-webhook-secret")
    webhook_timeout_s: float = 15.0
    mock_erp_enabled: bool = True

    # --- public demo (DOCFLOW_ENV=demo) --------------------------------------------------------
    # The demo key is shown to every visitor on the sign-in page, so it must have the reviewer role.
    demo_public_key: str = ""
    demo_seed_documents: int = 0  # at startup, load this many sample invoices into an empty database
    demo_dataset: Path = Path("./evals/datasets/invoices_v1")
    max_documents: int = 0  # 0 = no limit; a public demo caps uploads so nobody can fill the disk
    # Extra origins allowed to embed the UI in a frame (space- or comma-separated), e.g. https://huggingface.co
    frame_ancestors: str = ""

    # --- misc ----------------------------------------------------------------------------
    eval_report_path: Path = Path("./evals/reports/latest.json")
    frontend_dist: Path = Path("./frontend/dist")

    @property
    def files_dir(self) -> Path:
        return self.data_dir / "files"

    @property
    def export_dir(self) -> Path:
        return self.data_dir / "exports"

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)

    def api_key_table(self) -> dict[str, tuple[str, str]]:
        """Map API key -> (role, display name)."""
        table: dict[str, tuple[str, str]] = {}
        for raw in self.api_keys.get_secret_value().split(","):
            entry = raw.strip()
            if not entry:
                continue
            parts = entry.split(":", 2)
            if len(parts) != 3 or parts[1] not in ROLES or not parts[0]:
                raise ValueError("Malformed DOCFLOW_API_KEYS entry; expected 'key:role:name'")
            table[parts[0]] = (parts[1], parts[2])
        return table

    def currencies(self) -> set[str]:
        return {c.strip().upper() for c in self.allowed_currencies.split(",") if c.strip()}

    def own_vat_id_set(self) -> set[str]:
        return {v.strip() for v in self.own_vat_ids.split(",") if v.strip()}

    def uses_models(self) -> bool:
        return any(not spec.startswith("heuristic") for spec in self.chain())

    def chain(self) -> list[str]:
        # An empty value (for example a blank variable in a hosting dashboard) means the offline fallback only.
        return [p.strip() for p in self.extractor_chain.split(",") if p.strip()] or ["heuristic"]

    def price_table(self) -> dict[str, tuple[float, float]]:
        prices: dict[str, tuple[float, float]] = {}
        for raw in self.model_prices.split(";"):
            if "=" not in raw:
                continue
            model, _, pair = raw.partition("=")
            inp, _, out = pair.partition("/")
            prices[model.strip()] = (float(inp), float(out))
        return prices

    def frame_ancestor_list(self) -> list[str]:
        origins = [o for o in re.split(r"[\s,]+", self.frame_ancestors.strip()) if o]
        for origin in origins:
            if not ORIGIN_RE.fullmatch(origin):
                raise ValueError(f"DOCFLOW_FRAME_ANCESTORS entry {origin!r} is not an origin like https://example.com")
        return origins

    def assert_production_safe(self) -> None:
        self.frame_ancestor_list()
        if self.env == "demo":
            self._assert_demo_safe()
            return
        if self.env != "prod":
            return
        problems: list[str] = []
        if any(key.startswith("dev-") for key in self.api_key_table()):
            problems.append("development API keys are configured")
        if self.webhook_secret.get_secret_value().startswith("dev-"):
            problems.append("the webhook signing secret is the development default")
        if self.database_url.startswith("sqlite"):
            problems.append("SQLite is not supported in production; use PostgreSQL")
        if self.mock_erp_enabled:
            problems.append("the mock ERP endpoint is enabled")
        if problems:
            raise InsecureConfigError("Refusing to start in prod: " + "; ".join(problems))

    def _assert_demo_safe(self) -> None:
        """A public demo runs with SQLite and synthetic data, but anyone on the internet can use it."""
        problems: list[str] = []
        table = self.api_key_table()
        if any(key.startswith("dev-") for key in table):
            problems.append("development API keys are configured; set DOCFLOW_API_KEYS")
        if not self.demo_public_key:
            problems.append("DOCFLOW_DEMO_PUBLIC_KEY is not set")
        elif self.demo_public_key not in table:
            problems.append("DOCFLOW_DEMO_PUBLIC_KEY is not one of the keys in DOCFLOW_API_KEYS")
        elif table[self.demo_public_key][0] != "reviewer":
            problems.append("the public demo key must have the reviewer role, never admin or ingest")
        if self.mock_erp_enabled:
            problems.append("the mock ERP endpoint is enabled")
        if self.export_connector != "file":
            problems.append("a public demo must export to files, never to a real system")
        if problems:
            raise InsecureConfigError("Refusing to start the public demo: " + "; ".join(problems))


@lru_cache
def get_settings() -> Settings:
    return Settings()
