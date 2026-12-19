# Type stub for the module Kaggle preinstalls in its notebooks. It exists only there, so
# it cannot be installed locally or in CI; this declares the one call bugcrop uses.

class UserSecretsClient:
    def get_secret(self, label: str) -> str: ...
