"""Centralized domain exception handlers and Protected Node approval-required response helper."""

from __future__ import annotations

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from panelpress.adapters.cloud_image import MaskValidationError, RenderCancelledError
from panelpress.adapters.tiiny import TiinyBusyError
from panelpress.approval_gate import (
    AgentBoundaryError,
    ApprovalRequiredError,
    HeadroomIneligibleError,
)
from panelpress.chapter_runner import ChapterJobConflictError, GreenlightRequiredError
from panelpress.config import ConfigWriteError
from panelpress.json_utils import validation_error_detail
from panelpress.project_store import (
    ActionPlanNotFoundError,
    ActionPlanStateError,
    AmbiguousSlotError,
    ChatThreadNotFoundError,
    PendingPlansConflictError,
    ProjectExistsError,
    ProjectNotFoundError,
    SlotNotFoundError,
)
from panelpress.qa_service import QaImageValidationError
from panelpress.render_service import (
    EmptySlotPromptError,
    SlotLockedError,
    UnknownEngineError,
)
from panelpress.script_lint import ScriptLintError
from panelpress.showrunner import EmptyPromptError

# Exported exception tuples so route-local `except ValueError` /
# `except (RuntimeError, OSError)` blocks re-raise domain exceptions
# before broad fallback catches swallow them.
CENTRALIZED_VALUE_EXCEPTIONS: tuple[type[BaseException], ...] = (
    ValidationError,
    MaskValidationError,
    QaImageValidationError,
    EmptySlotPromptError,
    EmptyPromptError,
    ScriptLintError,
    GreenlightRequiredError,
    AmbiguousSlotError,
)

CENTRALIZED_RUNTIME_OS_EXCEPTIONS_NO_PERM: tuple[type[BaseException], ...] = (
    ApprovalRequiredError,
    HeadroomIneligibleError,
    TiinyBusyError,
    RenderCancelledError,
    SlotLockedError,
    ActionPlanStateError,
    ChapterJobConflictError,
    PendingPlansConflictError,
    AgentBoundaryError,
    ConfigWriteError,
    ProjectExistsError,
    ProjectNotFoundError,
    FileNotFoundError,
)

CENTRALIZED_RUNTIME_OS_EXCEPTIONS: tuple[type[BaseException], ...] = (
    *CENTRALIZED_RUNTIME_OS_EXCEPTIONS_NO_PERM,
    PermissionError,
)

CENTRALIZED_ALL_SUBCLASSES: tuple[type[BaseException], ...] = (
    *CENTRALIZED_VALUE_EXCEPTIONS,
    *CENTRALIZED_RUNTIME_OS_EXCEPTIONS,
)


def approval_required_response(exc: ApprovalRequiredError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_202_ACCEPTED,
        content={
            "ok": False,
            "status": "approval_needed",
            "approval_needed": True,
            "engine_id": exc.engine_id,
            "panel_id": exc.panel_id,
            "job_id": exc.job_id,
            "scope": exc.scope,
            "error": exc.reason,
            "headroom": exc.headroom.model_dump(mode="json") if exc.headroom else None,
            "approval": exc.approval.model_dump(mode="json") if exc.approval else None,
        },
    )


def _json_error(status_code: int, exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": str(exc)})


def register_exception_handlers(app: FastAPI) -> None:
    """Register centralized domain and validation exception-to-HTTP mappings on `app`."""

    @app.exception_handler(RequestValidationError)
    @app.exception_handler(ValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError | ValidationError
    ) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"detail": validation_error_detail(exc)},
        )

    @app.exception_handler(ApprovalRequiredError)
    async def approval_required_handler(
        request: Request, exc: ApprovalRequiredError
    ) -> JSONResponse:
        del request
        return approval_required_response(exc)

    @app.exception_handler(AgentBoundaryError)
    async def agent_boundary_handler(
        request: Request, exc: AgentBoundaryError
    ) -> JSONResponse:
        del request
        return _json_error(status.HTTP_403_FORBIDDEN, exc)

    @app.exception_handler(MaskValidationError)
    @app.exception_handler(QaImageValidationError)
    @app.exception_handler(EmptySlotPromptError)
    @app.exception_handler(EmptyPromptError)
    async def unprocessable_domain_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        del request
        return _json_error(status.HTTP_422_UNPROCESSABLE_CONTENT, exc)

    @app.exception_handler(ScriptLintError)
    async def script_lint_handler(
        request: Request, exc: ScriptLintError
    ) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={
                "detail": {
                    "message": str(exc),
                    "lint_report": (
                        exc.report.model_dump(mode="json")
                        if exc.report is not None
                        else None
                    ),
                }
            },
        )

    @app.exception_handler(PendingPlansConflictError)
    async def pending_plans_conflict_handler(
        request: Request, exc: PendingPlansConflictError
    ) -> JSONResponse:
        del request
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={
                "detail": str(exc),
                "pending_plan_ids": list(exc.pending_plan_ids),
            },
        )

    @app.exception_handler(SlotLockedError)
    @app.exception_handler(HeadroomIneligibleError)
    @app.exception_handler(TiinyBusyError)
    @app.exception_handler(RenderCancelledError)
    @app.exception_handler(ActionPlanStateError)
    @app.exception_handler(ChapterJobConflictError)
    @app.exception_handler(GreenlightRequiredError)
    @app.exception_handler(ProjectExistsError)
    @app.exception_handler(ConfigWriteError)
    async def conflict_domain_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        del request
        return _json_error(status.HTTP_409_CONFLICT, exc)

    @app.exception_handler(ProjectNotFoundError)
    @app.exception_handler(SlotNotFoundError)
    @app.exception_handler(UnknownEngineError)
    @app.exception_handler(ActionPlanNotFoundError)
    @app.exception_handler(ChatThreadNotFoundError)
    @app.exception_handler(FileNotFoundError)
    @app.exception_handler(KeyError)
    async def not_found_domain_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        del request
        return _json_error(status.HTTP_404_NOT_FOUND, exc)

    @app.exception_handler(AmbiguousSlotError)
    @app.exception_handler(NotImplementedError)
    async def bad_request_domain_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        del request
        return _json_error(status.HTTP_400_BAD_REQUEST, exc)

    @app.exception_handler(PermissionError)
    async def permission_error_handler(
        request: Request, exc: PermissionError
    ) -> JSONResponse:
        del request
        return _json_error(status.HTTP_403_FORBIDDEN, exc)
