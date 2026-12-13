import os
import re
import logging
import math
from typing import Optional
from dataclasses import dataclass, field
from collections import defaultdict

log = logging.getLogger(__name__)

QDRANT_URL     = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")

COLLECTION_CHUNKS = "chunks"
COLLECTION_HEADS  = "cluster_heads"

RRF_K = 60


@dataclass
class VectorResult:
    chunk_id     : str
    ticker       : str
    filing_id    : str
    filing_type  : str
    filing_date  : str
    section_id   : str
    section_name : str
    text         : str
    dense_score  : float = 0.0
    sparse_score : float = 0.0
    hybrid_score : float = 0.0
    cluster_id   : int   = -1
    metadata     : dict  = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id"    : self.chunk_id,
            "ticker"      : self.ticker,
            "filing_id"   : self.filing_id,
            "filing_type" : self.filing_type,
            "filing_date" : self.filing_date,
            "section_id"  : self.section_id,
            "section_name": self.section_name,
            "text"        : self.text,
            "dense_score" : self.dense_score,
            "sparse_score": self.sparse_score,
            "hybrid_score": self.hybrid_score,
            "cluster_id"  : self.cluster_id,
            "metadata"    : self.metadata,
        }


class VectorRetriever:
    def __init__(self):
        self._qdrant = None
        self._model  = None

    def _get_qdrant(self):
        if self._qdrant is None:
            from qdrant_client import QdrantClient
            self._qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
        return self._qdrant

    def _get_model(self):
        # FastEmbed runs the same BAAI/bge-base-en-v1.5 (768-dim, CLS pooling,
        # L2-normalised) through ONNX Runtime, so the API needs no torch.
        # Run scripts/check_embedding_match.py once to confirm its vectors
        # line up with the ones already stored in Qdrant.
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(model_name="BAAI/bge-base-en-v1.5")
        return self._model

    def _embed(self, text: str) -> list:
        return next(iter(self._get_model().embed([text]))).tolist()

    def _tokenize(self, text: str) -> list:
        text   = text.lower()
        tokens = re.findall(r"\b[a-z][a-z0-9]{2,}\b", text)
        stops  = {
            "the","and","for","are","but","not","you","all","can","her",
            "was","one","our","out","day","get","has","him","his","how",
            "its","may","now","she","was","will","with","this","that","they",
            "have","from","been","were","said","each","which","their","time",
            "than","then","them","into","your","some","could","would","other",
        }
        return [t for t in tokens if t not in stops]

    def _bm25_score(
        self,
        query_tokens : list,
        doc_text     : str,
        avg_doc_len  : float = 200.0,
        k1           : float = 1.5,
        b            : float = 0.75,
    ) -> float:
        doc_tokens  = self._tokenize(doc_text)
        doc_len     = len(doc_tokens)
        if doc_len == 0:
            return 0.0

        freq_map = defaultdict(int)
        for t in doc_tokens:
            freq_map[t] += 1

        score = 0.0
        N = 15000
        for token in query_tokens:
            tf  = freq_map.get(token, 0)
            if tf == 0:
                continue
            tf_norm = (tf * (k1 + 1)) / (
                tf + k1 * (1 - b + b * doc_len / avg_doc_len)
            )
            idf = math.log((N - 0.5) / (N * 0.05 + 0.5) + 1)
            score += idf * tf_norm

        return score

    def _rrf_fuse(
        self,
        dense_ranked  : list,
        sparse_ranked : list,
        k             : int = RRF_K,
    ) -> dict:
        rrf_scores = defaultdict(float)

        for rank, (cid, _) in enumerate(dense_ranked):
            rrf_scores[cid] += 1.0 / (k + rank + 1)

        for rank, (cid, _) in enumerate(sparse_ranked):
            rrf_scores[cid] += 1.0 / (k + rank + 1)

        return dict(rrf_scores)

    def _get_relevant_cluster_ids(
        self,
        query_embedding : list,
        n_clusters      : int = 5,
    ) -> list:
        try:
            qdrant = self._get_qdrant()
            count = qdrant.count(collection_name=COLLECTION_HEADS).count
            if count == 0:
                return []

            results = qdrant.query_points(
                collection_name=COLLECTION_HEADS,
                query=query_embedding,
                limit=min(n_clusters, count),
                with_payload=True,
            ).points

            cluster_ids = []
            for point in results:
                cid = point.payload.get("cluster_id")
                if cid is not None and cid != -1:
                    cluster_ids.append(int(cid))
            return cluster_ids
        except Exception as e:
            log.debug(f"Cluster head search failed: {e}")
            return []

    def retrieve(
        self,
        query        : str,
        tickers      : Optional[list] = None,
        sections     : Optional[list] = None,
        filing_types : Optional[list] = None,
        date_from    : Optional[str]  = None,
        date_to      : Optional[str]  = None,
        top_k        : int = 10,
        use_clusters : bool = True,
        alpha        : float = 0.6,
    ) -> list[VectorResult]:
        qdrant = self._get_qdrant()
        total  = qdrant.count(collection_name=COLLECTION_CHUNKS).count
        if total == 0:
            log.warning("Qdrant chunks collection is empty")
            return []

        query_embedding = self._embed(query)
        query_tokens    = self._tokenize(query)

        qdrant_filter = self._build_filter(tickers, sections, filing_types)

        if use_clusters:
            cluster_ids = self._get_relevant_cluster_ids(query_embedding)
            if cluster_ids:
                qdrant_filter = self._add_cluster_filter(qdrant_filter, cluster_ids)

        n_dense = min(top_k * 5, total)

        try:
            dense_results = qdrant.query_points(
                collection_name=COLLECTION_CHUNKS,
                query=query_embedding,
                query_filter=qdrant_filter,
                limit=n_dense,
                with_payload=True,
            ).points
        except Exception as e:
            log.error(f"Dense retrieval error: {e}")
            return []

        if not dense_results:
            return []

        ids       = [p.payload.get("chunk_id") for p in dense_results]
        docs      = [p.payload.get("document", "") for p in dense_results]
        metas     = [p.payload for p in dense_results]
        dense_scores = [max(0.0, p.score) for p in dense_results]

        sparse_scores_map = {}
        for chunk_id, doc in zip(ids, docs):
            sparse_scores_map[chunk_id] = self._bm25_score(query_tokens, doc)

        max_dense  = max(dense_scores, default=1.0) or 1.0
        max_sparse = max(sparse_scores_map.values(), default=1.0) or 1.0
        dense_norm  = [(ids[i], s / max_dense) for i, s in enumerate(dense_scores)]
        sparse_norm = sorted(
            [(cid, s / max_sparse) for cid, s in sparse_scores_map.items()],
            key=lambda x: -x[1],
        )

        rrf_scores = self._rrf_fuse(dense_norm, sparse_norm)

        chunk_map = {ids[i]: (docs[i], metas[i], dense_scores[i])
                     for i in range(len(ids))}

        results = []
        for chunk_id, rrf_score in sorted(rrf_scores.items(),
                                           key=lambda x: -x[1]):
            if chunk_id not in chunk_map:
                continue
            doc, meta, d_score = chunk_map[chunk_id]
            s_score = sparse_scores_map.get(chunk_id, 0.0)

            results.append(VectorResult(
                chunk_id     = chunk_id,
                ticker       = meta.get("ticker", ""),
                filing_id    = meta.get("filing_id", ""),
                filing_type  = meta.get("filing_type", ""),
                filing_date  = meta.get("filing_date", ""),
                section_id   = meta.get("section_id", ""),
                section_name = meta.get("section_name", ""),
                text         = doc,
                dense_score  = round(d_score, 4),
                sparse_score = round(
                    sparse_scores_map.get(chunk_id, 0) / max_sparse, 4
                ),
                hybrid_score = round(rrf_score, 6),
                cluster_id   = int(meta.get("cluster_id", -1)),
                metadata     = {
                    "word_count"        : meta.get("word_count"),
                    "topic_shift_score" : meta.get("topic_shift_score"),
                    "chunk_index"       : meta.get("chunk_index"),
                    "total_chunks"      : meta.get("total_chunks"),
                    "overlap_previous"  : meta.get("overlap_previous", ""),
                    "overlap_next"      : meta.get("overlap_next", ""),
                },
            ))

        if date_from or date_to:
            results = self._filter_by_date(results, date_from, date_to)

        return results[:top_k]

    @staticmethod
    def _filter_by_date(
        results: list,
        date_from: Optional[str],
        date_to: Optional[str],
    ) -> list:
        filtered = []
        for r in results:
            fd = getattr(r, "filing_date", None)
            if not fd:
                filtered.append(r)
                continue
            if date_from and fd < date_from:
                continue
            if date_to and fd > date_to:
                continue
            filtered.append(r)
        return filtered

    def _build_filter(
        self,
        tickers      : Optional[list],
        sections     : Optional[list],
        filing_types : Optional[list],
    ):
        from qdrant_client.models import Filter, FieldCondition, MatchValue, MatchAny

        conditions = []

        if tickers:
            if len(tickers) == 1:
                conditions.append(FieldCondition(key="ticker", match=MatchValue(value=tickers[0].upper())))
            else:
                conditions.append(FieldCondition(key="ticker", match=MatchAny(any=[t.upper() for t in tickers])))

        if sections:
            if len(sections) == 1:
                conditions.append(FieldCondition(key="section_id", match=MatchValue(value=sections[0])))
            else:
                conditions.append(FieldCondition(key="section_id", match=MatchAny(any=sections)))

        if filing_types:
            if len(filing_types) == 1:
                conditions.append(FieldCondition(key="filing_type", match=MatchValue(value=filing_types[0])))
            else:
                conditions.append(FieldCondition(key="filing_type", match=MatchAny(any=filing_types)))

        if not conditions:
            return None
        return Filter(must=conditions)

    def _add_cluster_filter(self, existing_filter, cluster_ids: list):
        from qdrant_client.models import Filter, FieldCondition, MatchAny

        cluster_condition = FieldCondition(key="cluster_id", match=MatchAny(any=cluster_ids))

        if existing_filter is None:
            return Filter(must=[cluster_condition])

        must = list(existing_filter.must) if existing_filter.must else []
        must.append(cluster_condition)
        return Filter(must=must)

    def retrieve_by_ticker(
        self,
        ticker  : str,
        query   : str,
        sections: Optional[list] = None,
        top_k   : int = 10,
    ) -> list[VectorResult]:
        return self.retrieve(
            query    = query,
            tickers  = [ticker],
            sections = sections,
            top_k    = top_k,
        )

    def retrieve_cross_company(
        self,
        query   : str,
        section : str = "1A",
        top_k   : int = 20,
    ) -> list[VectorResult]:
        return self.retrieve(
            query    = query,
            sections = [section],
            top_k    = top_k,
        )