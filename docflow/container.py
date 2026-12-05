"""Composition root: builds and wires every component from settings (used by API, worker, evals)."""

from __future__ import annotations

from dataclasses import dataclass

from docflow.config import Settings
from docflow.connectors import Connector, build_connector
from docflow.db import Database
from docflow.extraction.router import ExtractorRouter, build_router
from docflow.pipeline import Pipeline
from docflow.queue import JobQueue
from docflow.storage import LocalStorage


@dataclass
class Components:
    settings: Settings
    db: Database
    storage: LocalStorage
    queue: JobQueue
    router: ExtractorRouter
    pipeline: Pipeline
    connector: Connector


def build_components(settings: Settings, router: ExtractorRouter | None = None,
                     connector: Connector | None = None) -> Components:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    db = Database(settings.database_url)
    storage = LocalStorage(settings.files_dir)
    queue = JobQueue(settings)
    router = router or build_router(settings)
    pipeline = Pipeline(settings, router, storage, queue)
    return Components(settings, db, storage, queue, router, pipeline, connector or build_connector(settings))
