from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import Callable

from fastapi import Header

from core.config import Settings


@dataclass(frozen=True)
class Principal:
    subject: str | None
    roles: frozenset[str]


class APIAuthError(Exception):
    def __init__(self, status_code: int, code: str, message: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class APIAuthenticator:
    def __init__(self, settings: Settings):
        self.mode = settings.api_auth_mode
        self._token_registry = settings.api_auth_token_registry

    def authenticate(self, authorization: str | None) -> Principal:
        if self.mode == "disabled":
            return Principal(subject=None, roles=frozenset({"chat", "debug", "ops"}))
        if not self._token_registry:
            raise APIAuthError(503, "auth_not_configured", "认证服务暂未配置，请稍后再试。")
        if not authorization or not authorization.startswith("Bearer "):
            raise APIAuthError(401, "authentication_required", "需要有效的认证凭证。")
        token = authorization.removeprefix("Bearer ").strip()
        if not token:
            raise APIAuthError(401, "authentication_required", "需要有效的认证凭证。")

        matched: dict[str, object] | None = None
        for configured_token, principal in self._token_registry.items():
            if hmac.compare_digest(configured_token, token):
                matched = principal
        if matched is None:
            raise APIAuthError(401, "authentication_required", "需要有效的认证凭证。")
        return Principal(
            subject=str(matched["subject"]),
            roles=frozenset(str(role) for role in matched["roles"]),
        )

    def require(self, role: str) -> Callable[..., Principal]:
        def dependency(authorization: str | None = Header(default=None, alias="Authorization")) -> Principal:
            principal = self.authenticate(authorization)
            if role not in principal.roles:
                raise APIAuthError(403, "permission_denied", "当前身份没有访问该资源的权限。")
            return principal

        return dependency
