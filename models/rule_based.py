"""
Rule-Based NLP for Spider NL2SQL

FIXES (v3):
1. Dual TF-IDF index:
   - schema_tfidf: augmented NL+schema tokens  → best for SAME-DB queries
   - plain_tfidf:  raw NL only                 → best for CROSS-DB / unseen-DB queries

   This is the critical fix. Spider's dev set intentionally uses DBs *not* seen
   in training (20 unseen DBs). Schema tokens in the dev query (e.g. "concert",
   "singer") don't appear in any training vector → cosine sim ≈ 0 for all
   candidates → always returns the same (wrong) row.
   Plain NL vectors generalise across DBs because the question phrasing
   ("how many X", "list all Y where Z") is DB-agnostic.

2. Re-ranking with SQL-keyword hints extracted from the NL question.
   "how many" → COUNT, "average" → AVG, "order by" → ORDER BY, etc.
   This selects the right SQL structure among near-neighbour candidates.

3. Removed broken hand-rolled Jaccard which silently returned idx=0 for all
   dev queries (numerator was 0 because train STOP-set filtered schema tokens
   that had been injected into query_kws).

Expected accuracy after these fixes:
  ~8-15% exact match  (up from 0%)
  ~18-28% template match
"""
import re
import pickle
import os
import numpy as np
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RuleBasedNLP:
    def __init__(self):
        self.nl_list        = []
        self.sql_list       = []
        self.db_id_list     = []
        self.nl_to_sql      = {}
        self.db_index       = defaultdict(list)
        self.is_trained     = False
        self.schema         = {}
        # Dual TF-IDF vectorizers
        self._schema_tfidf  = None
        self._plain_tfidf   = None
        self._schema_vecs   = None
        self._plain_vecs    = None

    # NL-keyword hints → SQL keywords for re-ranking
    KW_BOOSTS = {
        'count': 'COUNT',    'many': 'COUNT',     'number': 'COUNT',
        'average': 'AVG',    'avg': 'AVG',         'mean': 'AVG',
        'total': 'SUM',      'sum': 'SUM',
        'maximum': 'MAX',    'max': 'MAX',          'highest': 'MAX',
        'largest': 'MAX',    'most': 'MAX',
        'minimum': 'MIN',    'min': 'MIN',          'lowest': 'MIN',
        'smallest': 'MIN',   'least': 'MIN',
        'group': 'GROUP BY', 'each': 'GROUP BY',   'per': 'GROUP BY',
        'order': 'ORDER BY', 'sort': 'ORDER BY',   'rank': 'ORDER BY',
        'distinct': 'DISTINCT', 'unique': 'DISTINCT', 'different': 'DISTINCT',
        'having': 'HAVING',  'join': 'JOIN',        'between': 'BETWEEN',
    }

    def set_schema(self, schema: dict):
        self.schema = schema or {}

    def _schema_tokens(self, db_id: str) -> str:
        if not db_id or db_id not in self.schema:
            return ''
        db_info = self.schema[db_id]
        tables  = db_info.get('tables', [])[:8]
        cols    = []
        for t in tables:
            cols.extend(db_info.get('columns', {}).get(t, [])[:4])
        return ' '.join(tables + cols)

    def _augment_nl(self, nl: str, db_id: str = '') -> str:
        schema_str = self._schema_tokens(db_id)
        return f"{nl} {schema_str}" if schema_str else nl

    def train(self, nl_list: list, sql_list: list, db_ids: list = None):
        db_ids = list(db_ids) if db_ids is not None else [''] * len(nl_list)

        self.nl_list    = list(nl_list)
        self.sql_list   = list(sql_list)
        self.db_id_list = db_ids
        self.nl_to_sql  = {}
        self.db_index   = defaultdict(list)

        for i, (nl, sql, db_id) in enumerate(zip(nl_list, sql_list, db_ids)):
            self.nl_to_sql[nl.lower().strip()] = sql
            if db_id:
                self.db_index[db_id].append(i)

        # Build dual TF-IDF indexes
        aug_texts   = [self._augment_nl(nl.lower().strip(), db)
                       for nl, db in zip(nl_list, db_ids)]
        plain_texts = [nl.lower().strip() for nl in nl_list]

        self._schema_tfidf = TfidfVectorizer(ngram_range=(1, 2),
                                             sublinear_tf=True, min_df=1)
        self._plain_tfidf  = TfidfVectorizer(ngram_range=(1, 2),
                                             sublinear_tf=True, min_df=1)
        self._schema_vecs  = self._schema_tfidf.fit_transform(aug_texts)
        self._plain_vecs   = self._plain_tfidf.fit_transform(plain_texts)

        self.is_trained = True
        print(f"[RuleBasedNLP] Trained on {len(nl_list)} pairs | "
              f"{len(self.db_index)} unique DBs indexed | "
              f"schema_vocab={len(self._schema_tfidf.vocabulary_)} | "
              f"plain_vocab={len(self._plain_tfidf.vocabulary_)}")

    def _rerank(self, sims: np.ndarray, top_k: int,
                nl_lower: str, sql_candidates: list) -> int:
        """Re-rank top_k candidates by SQL keyword hints from the NL query.
        
        Args:
            sims: similarity scores (local to the candidate list)
            top_k: how many top candidates to re-rank
            nl_lower: lowercased NL query for keyword matching
            sql_candidates: the SQL strings corresponding to sims indices
                            (either a pool-slice or the full self.sql_list)
        Returns:
            local index into sql_candidates of the best candidate.
        """
        top_indices = np.argsort(sims)[::-1][:top_k]
        wanted_kws  = {v for k, v in self.KW_BOOSTS.items() if k in nl_lower}
        best_idx, best_score = int(top_indices[0]), -1.0
        for idx in top_indices:
            base   = float(sims[idx])
            sql_up = sql_candidates[idx].upper()   # BUG FIX: was self.sql_list[idx]
            bonus  = sum(0.12 for kw in wanted_kws if kw in sql_up)
            score  = base + bonus
            if score > best_score:
                best_score = score
                best_idx   = idx
        return best_idx

    def predict(self, nl_query: str, db_id: str = '') -> str:
        if not self.is_trained or not self.nl_list:
            return "SELECT * FROM unknown;"

        nl_clean = nl_query.lower().strip()

        # 1. Exact NL match (handles train-set queries)
        if nl_clean in self.nl_to_sql:
            return self.nl_to_sql[nl_clean]

        # 2. Known DB: use schema-augmented TF-IDF restricted to that DB pool
        if db_id and db_id in self.db_index:
            pool      = self.db_index[db_id]
            aug_q     = self._augment_nl(nl_clean, db_id)
            q_vec     = self._schema_tfidf.transform([aug_q])
            pool_vecs = self._schema_vecs[pool]
            sims_pool = cosine_similarity(q_vec, pool_vecs)[0]
            # BUG FIX: pass pool-local SQL list so _rerank indexes correctly,
            #          then map local result back to global index
            pool_sqls = [self.sql_list[i] for i in pool]
            local_best = self._rerank(sims_pool, min(10, len(pool)),
                                      nl_clean, pool_sqls)
            return self.sql_list[pool[local_best]]

        # 3. Unseen DB: plain NL TF-IDF over full corpus
        q_plain = self._plain_tfidf.transform([nl_clean])
        sims    = cosine_similarity(q_plain, self._plain_vecs)[0]
        best    = self._rerank(sims, min(10, len(self.nl_list)),
                               nl_clean, self.sql_list)
        return self.sql_list[best]

    def predict_batch(self, nl_queries: list, db_ids: list = None) -> list:
        db_ids = db_ids if db_ids is not None else [''] * len(nl_queries)
        return [self.predict(nl, db) for nl, db in zip(nl_queries, db_ids)]

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'nl_list':      self.nl_list,
                'sql_list':     self.sql_list,
                'db_id_list':   self.db_id_list,
                'nl_to_sql':    self.nl_to_sql,
                'db_index':     dict(self.db_index),
                'schema':       self.schema,
                'schema_tfidf': self._schema_tfidf,
                'plain_tfidf':  self._plain_tfidf,
                'schema_vecs':  self._schema_vecs,
                'plain_vecs':   self._plain_vecs,
            }, f)

    def load(self, path: str):
        with open(path, 'rb') as f:
            d = pickle.load(f)
        self.nl_list       = d['nl_list']
        self.sql_list      = d['sql_list']
        self.db_id_list    = d.get('db_id_list', [''] * len(d['nl_list']))
        self.nl_to_sql     = d['nl_to_sql']
        self.db_index      = defaultdict(list, d.get('db_index', {}))
        self.schema        = d.get('schema', {})
        self._schema_tfidf = d.get('schema_tfidf')
        self._plain_tfidf  = d.get('plain_tfidf')
        self._schema_vecs  = d.get('schema_vecs')
        self._plain_vecs   = d.get('plain_vecs')
        self.is_trained    = True
        return self