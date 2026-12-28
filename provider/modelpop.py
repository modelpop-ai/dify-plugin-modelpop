from typing import Any

from dify_plugin import ToolProvider
from dify_plugin.errors.tool import ToolProviderCredentialValidationError

from tools._client import ModelPopClient, ModelPopError


class ModelPopProvider(ToolProvider):
    def _validate_credentials(self, credentials: dict[str, Any]) -> None:
        raw_val = (credentials.get("api_key") or "").strip()
        if not raw_val:
            raise ToolProviderCredentialValidationError("A ModelPop AI key is required.")
        try:
            ModelPopClient(raw_val).verify_access()
        except ModelPopError as exc:
            raise ToolProviderCredentialValidationError(str(exc)) from None
