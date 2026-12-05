"""Health probes, Prometheus metrics and the bundled mock ERP receiver."""

from __future__ import annotations

from fastapi import APIRouter, Header, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import func, select

from docflow.connectors import verify_signature
from docflow.models import MockErpRecord

router = APIRouter(tags=["system"])


@router.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@router.get("/readyz")
def readyz(request: Request) -> Response:
    c = request.app.state.components
    checks = {}
    try:
        checks["database"] = c.db.ping()
    except Exception:  # noqa: BLE001
        checks["database"] = False
    probe = c.storage.root / ".ready"
    try:
        probe.write_text("ok")
        checks["storage"] = True
    except OSError:
        checks["storage"] = False
    ok = all(checks.values())
    return Response(content=f'{{"ready": {str(ok).lower()}, "checks": {str(checks).replace(chr(39), chr(34))}}}'
                    .replace("True", "true").replace("False", "false"),
                    media_type="application/json", status_code=200 if ok else 503)


@router.get("/api/demo")
def demo_info(request: Request) -> dict:
    """Public, unauthenticated: tells the sign-in page whether this is a public demo, and its visitor key."""
    s = request.app.state.settings
    if s.env != "demo" or not s.demo_public_key:
        return {"enabled": False}
    return {"enabled": True, "key": s.demo_public_key, "max_upload_mb": s.max_upload_mb,
            "max_documents": s.max_documents or None}


@router.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


mock_erp = APIRouter(prefix="/mock-erp", tags=["mock erp"])


@mock_erp.post("/invoices", status_code=201)
async def receive_invoice(request: Request, response: Response,
                          idempotency_key: str | None = Header(default=None),
                          x_docflow_timestamp: str | None = Header(default=None),
                          x_docflow_signature: str | None = Header(default=None)) -> dict:
    """Demo ERP endpoint: verifies the HMAC signature and honours Idempotency-Key."""
    settings = request.app.state.settings
    body = await request.body()
    if not verify_signature(settings.webhook_secret.get_secret_value(), x_docflow_timestamp, body,
                            x_docflow_signature):
        raise HTTPException(401, "Invalid or expired signature")
    if not idempotency_key:
        raise HTTPException(400, "Idempotency-Key header is required")
    import json

    db = request.app.state.components.db
    with db.session() as session:
        existing = session.get(MockErpRecord, idempotency_key)
        if existing is not None:
            response.status_code = 200
            return {"id": existing.external_id, "replayed": True}
        count = session.scalar(select(func.count()).select_from(MockErpRecord)) or 0
        record = MockErpRecord(idempotency_key=idempotency_key, external_id=f"ERP-{count + 1:06d}",
                               payload=json.loads(body))
        session.add(record)
        return {"id": record.external_id, "replayed": False}
