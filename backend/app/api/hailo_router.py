"""
Hailo API Router.

Exposes REST endpoints for Hailo-8 NPU hardware status, installed HEF models,
and official examples discovery without interfering with active RTSP pipelines.
"""

from fastapi import APIRouter, Query, HTTPException
from typing import Optional

from app.ai.hailo_examples import (
    get_hailo_hardware_status,
    list_installed_hef_models,
    list_official_examples,
    inspect_hef_model,
)

router = APIRouter(prefix="/api/v1/hailo", tags=["hailo"])


@router.get("/status")
def hailo_status():
    """Return Hailo-8 hardware link status, firmware, and compute metrics."""
    return get_hailo_hardware_status()


@router.get("/models")
def hailo_models():
    """Return list of all compiled Hailo HEF models available on system."""
    return list_installed_hef_models()


@router.get("/examples")
def hailo_examples():
    """Return catalog of official Hailo Raspberry Pi 5 examples with technical specs."""
    return list_official_examples()


@router.get("/inspect")
def hailo_inspect(model: str = Query(..., description="HEF model filename or identifier")):
    """Safely inspect tensor input/output topology of an installed HEF model."""
    result = inspect_hef_model(model)
    if not result.get("success"):
        raise HTTPException(status_code=404, detail=result.get("error", "Model not found"))
    return result
