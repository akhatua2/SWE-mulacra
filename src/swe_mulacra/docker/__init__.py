"""Workspace Docker assets for the eval dataset."""
from swe_mulacra.docker.render import (
    BASE_DOCKERFILE,
    INSTALL_DEPS_SCRIPT,
    detect_languages,
    render_task_dockerfile,
)

__all__ = [
    "BASE_DOCKERFILE",
    "INSTALL_DEPS_SCRIPT",
    "detect_languages",
    "render_task_dockerfile",
]
