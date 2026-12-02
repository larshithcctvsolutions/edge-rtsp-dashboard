"""
AI Inference Engine Factory.

Returns a MultiModelRunner that loads all models specified in settings.active_models.
Falls back gracefully if individual models fail to load.
"""

from app.core.config import settings
from app.ai.multi_runner import MultiModelRunner


def create_inference_engine() -> MultiModelRunner:
    """
    Create and start the multi-model inference engine.
    All models listed in settings.active_models will be loaded.
    """
    print(f"[AI Factory] Creating MultiModelRunner with models: {settings.active_models}")
    runner = MultiModelRunner()
    runner.start()
    return runner
