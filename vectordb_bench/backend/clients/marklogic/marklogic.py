import logging
import time
import json

import numpy as np

from collections.abc import Iterable
from contextlib import contextmanager

from marklogic import Client
from marklogic.documents import Document
from marklogic.vectors import base64_encode

from vectordb_bench.backend.filter import Filter, FilterOp

from ..api import VectorDB
from .config import MarkLogicIndexConfig

log = logging.getLogger(__name__)

class MarkLogic(VectorDB):
    def __init__(
            self,
            dim: int,
            db_config: dict,
            db_case_config: MarkLogicIndexConfig,
            collection_name: str = "VDBBench",
            drop_old: bool = False,
            **kwargs
    ):
        self.dim = dim
        self.db_config = db_config
        self.case_config = db_case_config
        self.collection_name = collection_name
        self.drop_old = drop_old

        client = Client(
            base_url=self.db_config["uri"],
            digest=(self.db_config["user"], self.db_config["password"])
        )

        # delete old documents if required
        if drop_old:
            log.info(f"MarkLogic database {self.db_config["database"]} drop_old collection: {self.collection_name}")
            res = client.eval(
                javascript=f"declareUpdate(); xdmp.collectionDelete('{self.collection_name}');",
                params={"database": self.db_config["database"]}
            )

            if res is not None:
                log.info(res)
                log.info(res.text)

            self.create_index(client)

    def create_index(self, client):
        # load TDE declaring the view

        log.info(f"Creating TDE with schema name '{self.collection_name}' and view name '{self.collection_name}'")

        tde = {
            "template": {
                "context": "/",
                "collections": [self.collection_name],
                "rows": [
                    {
                        "schemaName": self.collection_name,
                        "viewName": self.collection_name,
                        "columns": [
                            {
                                "name": "metadata",
                                "scalarType": "int",
                                "val": "metadata"
                            },
                            {
                                "name": "embedding",
                                "scalarType": "vector",
                                "val": "vec:vector(embedding)",
                                "dimension": str(self.dim)
                            }
                        ]
                    }
                ]
            }
        }

        res = client.eval(
            javascript=f"declareUpdate(); const tde = require('/MarkLogic/tde.xqy'); tde.templateInsert('VDBBench.json', {json.dumps(tde)});",
            params={"database": self.db_config["database"]}
        )

        if res is not None:
            log.info(res)
            log.info(res.text)
    
    @contextmanager
    def init(self):
        """We need to create new connections to avoid thread pickling issues"""
        self.client = Client(
            base_url=self.db_config["uri"],
            digest=(self.db_config["user"], self.db_config["password"])
        )

        yield

    def optimize(self, data_size: int | None = None) -> None:
        """MarkLogic indexes are optimized on data load"""

    def ready_to_load(self) -> None:
        """MarkLogic is always ready to load"""

    def need_normalize_cosine(self) -> bool:
        return True
    
    def insert_embeddings(
            self,
            embeddings: Iterable[list[float]],
            metadata: list[int],
            labels_data: list[str] | None = None,
            **kwargs
    ) -> tuple[int, Exception]:
        """Insert embeddings into MarkLogic"""
        
        assert len(embeddings) == len(metadata)

        # Insert batch
        try:
            documents = [
                Document(f"/{metadata}.json",
                    {
                        "metadata": metadata,
                        "embedding": embedding
                    },
                    collections=[self.collection_name]
                )
                for metadata, embedding in zip(metadata, embeddings, strict=True)
            ]
            self.client.documents.write(documents)
        except Exception as e:
            log.info(f"Failed to insert data: {e}")
            return 0, e
        return len(embeddings), None
    
    
    def search_embedding(
            self,
            query: list[float],
            k: int = 100,
            filters: dict | None = None,
            timeout: int | None = None
    ) -> list[int]:
        """Perform a search on a query embedding and return results."""

        # Not implemented (yet)
        assert filters is None

        # Optic based solution requires ML to accept base-64 encoded vectors as param
        #optic = f"op.fromView('{self.collection_name}', '{self.collection_name}', null).annTopK({k}, op.col('embedding'), vec.vector(vec.base64Decode(op.param('v'))), op.col('distance'), ['searchFactor={self.case_config.search_factor}']).select(['uri'])"
        #res = self.client.rows.query(optic, params={"database": self.db_config["database"], "bind:v": base64_encode(query), "optimize": 1})

        js = f"""
const op = require("/MarkLogic/optic");
const v = vec.base64Decode("{base64_encode(query)}");
op.fromView('{self.collection_name}', '{self.collection_name}', '')
  .annTopK({k}, op.col('embedding'), op.param('v'), op.col('distance'), ['searchFactor={self.case_config.search_factor}', 'onlyIndex'])
  .select(['metadata'])
  .result(null, {{v: v}}, ["optimize=1"]);
"""
        res = self.client.eval(
                javascript=js,
                params={"database": self.db_config["database"]}
            )

        if res is not None and hasattr(res, 'text'):
            log.info(res)
            log.info(res.text)

        #log.info("Input vector:")
        #log.info(query)
        #log.info("First reseult:")
        #log.info(res[0])

        return [result["metadata"] for result in res]