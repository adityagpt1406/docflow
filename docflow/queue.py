"""Durable job queue stored in the primary database.

Why not Kafka/SQS from day one? Keeping jobs next to documents makes "approve + enqueue export"
a single ACID transaction (transactional outbox): no lost exports, no double exports, no
distributed transactions. The claim protocol is portable:

* PostgreSQL: ``SELECT ... FOR UPDATE SKIP LOCKED`` so many workers never block each other.
* Everywhere: an optimistic ``UPDATE ... WHERE status='queued'`` that only one worker can win.

Failed jobs are retried with exponential backoff + jitter; after ``max_attempts`` they move to
the dead-letter state, visible in the UI and retryable by an admin. Jobs held by a crashed
worker are recovered when their lease expires. Swap this module for SQS/Kafka/Temporal when
throughput demands it; the interface is the same four calls.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from datetime import datetime, timedelta

from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from docflow.config import Settings
from docflow.models import Job, utcnow

QUEUED, RUNNING, SUCCEEDED, DEAD = "queued", "running", "succeeded", "dead"


class JobQueue:
    def __init__(self, settings: Settings, clock: Callable[[], datetime] = utcnow):
        self.settings = settings
        self.clock = clock

    def enqueue(self, session: Session, kind: str, document_id: str | None, idempotency_key: str | None = None,
                delay_s: float = 0.0) -> Job:
        if idempotency_key:
            existing = session.scalar(select(Job).where(Job.idempotency_key == idempotency_key))
            if existing is not None:
                return existing
        job = Job(kind=kind, document_id=document_id, idempotency_key=idempotency_key,
                  max_attempts=self.settings.job_max_attempts,
                  run_after=self.clock() + timedelta(seconds=delay_s))
        session.add(job)
        session.flush()
        return job

    def _recover_expired_leases(self, session: Session, now: datetime) -> None:
        cutoff = now - timedelta(seconds=self.settings.job_lease_s)
        expired = (Job.status == RUNNING) & (Job.locked_at < cutoff)
        session.execute(update(Job).where(expired, Job.attempts >= Job.max_attempts).values(
            status=DEAD, locked_by=None, locked_at=None, finished_at=now,
            last_error="lease expired on final attempt (worker crashed or job hung)"))
        session.execute(update(Job).where(expired).values(
            status=QUEUED, locked_by=None, locked_at=None, last_error="lease expired; requeued"))

    def claim(self, session: Session, worker_id: str, kinds: list[str] | None = None) -> Job | None:
        """Claim the next runnable job. Commits the claim so other workers see it immediately."""
        now = self.clock()
        self._recover_expired_leases(session, now)
        stmt = select(Job.id).where(Job.status == QUEUED, Job.run_after <= now)
        if kinds:
            stmt = stmt.where(Job.kind.in_(kinds))
        stmt = stmt.order_by(Job.run_after, Job.created_at).limit(10)
        if session.get_bind().dialect.name == "postgresql":
            stmt = stmt.with_for_update(skip_locked=True)
        for job_id in session.scalars(stmt).all():
            won = session.execute(
                update(Job).where(Job.id == job_id, Job.status == QUEUED).values(
                    status=RUNNING, locked_by=worker_id, locked_at=now, attempts=Job.attempts + 1)
            ).rowcount
            if won == 1:
                session.commit()
                return session.get(Job, job_id)
        session.commit()
        return None

    def complete(self, session: Session, job: Job) -> None:
        job.status = SUCCEEDED
        job.finished_at = self.clock()
        job.locked_by = job.locked_at = None

    def fail(self, session: Session, job: Job, error: str, retryable: bool = True) -> str:
        job.last_error = error[:4000]
        job.locked_by = job.locked_at = None
        if retryable and job.attempts < job.max_attempts:
            base = self.settings.job_backoff_base_s * 2 ** max(job.attempts - 1, 0)
            delay = min(self.settings.job_backoff_max_s, base) * random.uniform(0.8, 1.2)  # noqa: S311
            job.status = QUEUED
            job.run_after = self.clock() + timedelta(seconds=delay)
            return "retry"
        job.status = DEAD
        job.finished_at = self.clock()
        return "dead"

    def retry_dead(self, session: Session, job: Job) -> Job:
        job.status = QUEUED
        job.attempts = 0
        job.run_after = self.clock()
        job.finished_at = None
        return job

    def stats(self, session: Session) -> dict[str, int]:
        rows = session.execute(select(Job.status, func.count()).group_by(Job.status)).all()
        counts = {QUEUED: 0, RUNNING: 0, SUCCEEDED: 0, DEAD: 0}
        counts.update({status: int(n) for status, n in rows})
        return counts
