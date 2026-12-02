import os
import sys

# Add backend to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../backend')))

from app.ai.model_registry import MODEL_REGISTRY, list_available_models
from app.core.config import settings

def main():
    print("─── ACTIVE MODELS IN CONFIG ───")
    print(settings.active_models)
    print("\n─── REGISTRY MODELS ───")
    for mid, info in MODEL_REGISTRY.items():
        is_active = mid in settings.active_models
        print(f"[{'X' if is_active else ' '}] {mid:<20} | {info['name']}")

if __name__ == '__main__':
    main()
