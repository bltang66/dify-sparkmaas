from dify_plugin import ModelProvider
from dify_plugin.entities.model import ModelType


class SparkMaaSProvider(ModelProvider):
    def validate_provider_credentials(self, credentials: dict) -> None:
        self.get_model_instance(ModelType.LLM).validate_credentials(
            "spark-x2.6-4b", credentials
        )
