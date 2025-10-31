from pydantic import BaseModel, SecretStr

from ..api import DBCaseConfig, DBConfig, IndexType, MetricType

class MarkLogicConfig(DBConfig):
    uri: SecretStr = "http://localhost:8000"
    user: str = "admin"
    password: SecretStr = "admin"
    database: str = "Documents"

    def to_dict(self) -> dict:
        return {
            "uri": self.uri.get_secret_value(),
            "user": self.user,
            "password": self.password.get_secret_value(),
            "database": self.database
        }
    
class MarkLogicIndexConfig(BaseModel, DBCaseConfig):
    index: IndexType = IndexType.AUTOINDEX
    metric_type: MetricType = MetricType.COSINE
    search_factor: float = 1.0

    def parse_metric(self) -> str:
        return "cosine" #Only support cosine similarity
    
    def index_param(self) -> dict:
        return {
            "metric_type": self.parse_metric(),
            "index_type": self.index.value,
            "params": {}
        }
    
    def search_param(self) -> dict:
        return {
            "searchFactor": self.search_factor
        }