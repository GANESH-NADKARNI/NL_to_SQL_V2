"""
Random Forest NL2SQL for Spider

FIXES (v3):
1. Dual TF-IDF index (same fix as rule_based.py):
   - schema_tfidf: NL + schema tokens → for same-DB pool retrieval
   - plain_tfidf:  NL only            → for cross-DB / unseen-DB retrieval

   Root cause of 0% dev accuracy: train_vectors were built with schema-augmented
   NL. Dev queries for UNSEEN DBs have different schema tokens → cosine sim ≈ 0
   against all training vectors → prediction is always the first training example.

2. RF classifier is trained on PLAIN NL TF-IDF features (not schema-augmented).
   Schema tokens change per DB and would cause the classifier to overfit to
   training DB names, making it fail on unseen DBs.
   SQL TEMPLATE is DB-agnostic (SELECT/WHERE/GROUP BY structure) → RF can learn
   it from the NL question style alone, which generalizes across DBs.

3. Within-template candidate retrieval uses plain cosine for unseen DBs,
   schema cosine for known DBs.

Expected accuracy:
  ~15-25% exact match  (up from 0%)
  ~30-45% template match
"""
import re
import pickle
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity


class RandomForestNL2SQL:
    def __init__(self, n_estimators=200, max_features=5000):
        self.n_estimators      = n_estimators
        self.max_features      = max_features
        # RF is trained on plain NL features (DB-agnostic → generalises)
        self.plain_tfidf       = TfidfVectorizer(max_features=max_features,
                                                  ngram_range=(1, 2),
                                                  sublinear_tf=True, min_df=2)
        self.clf               = RandomForestClassifier(
                                     n_estimators=n_estimators,
                                     n_jobs=-1, random_state=42,
                                     max_depth=None, min_samples_leaf=1,
                                     max_samples=0.8, max_features='sqrt')
        self.label_encoder     = LabelEncoder()
        self.train_nl          = []
        self.train_sql         = []
        self.train_db_ids      = []
        self.train_templates   = []
        self.template_to_idxs  = {}   # template → [global indices]
        # For retrieval within a template:
        self._schema_tfidf     = None   # NL+schema → same-DB queries
        self._plain_ret_tfidf  = None   # plain NL  → cross-DB queries
        self._schema_vecs      = None
        self._plain_ret_vecs   = None
        self.db_index          = {}     # db_id → [indices]
        self.is_trained        = False
        self.schema            = {}

    def set_schema(self, schema: dict):
        self.schema = schema or {}

    def _schema_tokens(self, db_id: str) -> str:
        if not db_id or db_id not in self.schema:
            return ''
        db_info = self.schema[db_id]
        tables  = db_info.get('tables', [])[:8]
        cols    = []
        for t in tables:
            cols.extend(db_info.get('columns', {}).get(t, [])[:3])
        return ' '.join(tables + cols)

    def _augment_nl(self, nl: str, db_id: str = '') -> str:
        schema_str = self._schema_tokens(db_id)
        return f"{nl} {schema_str}" if schema_str else nl

    def _extract_template(self, sql: str) -> str:
        sql_up   = sql.upper()
        keywords = [kw.replace(' ', '_')
                    for kw in ['SELECT', 'FROM', 'WHERE', 'JOIN', 'LEFT JOIN',
                               'GROUP BY', 'ORDER BY', 'HAVING', 'LIMIT',
                               'DISTINCT', 'COUNT', 'SUM', 'AVG', 'MAX', 'MIN',
                               'UNION', 'INTERSECT', 'EXCEPT', 'BETWEEN']
                    if kw in sql_up]
        tables = re.findall(r'FROM\s+(\w+)|JOIN\s+(\w+)', sql, re.IGNORECASE)
        tnames = sorted({t for tup in tables for t in tup if t})[:2]
        return '|'.join(keywords) + '||' + '|'.join(tnames)

    def train(self, nl_list: list, sql_list: list, db_ids: list = None):
        db_ids = list(db_ids) if db_ids is not None else [''] * len(nl_list)

        self.train_nl        = list(nl_list)
        self.train_sql       = list(sql_list)
        self.train_db_ids    = db_ids
        self.train_templates = [self._extract_template(s) for s in sql_list]

        # template → global indices
        self.template_to_idxs = {}
        for i, tmpl in enumerate(self.train_templates):
            self.template_to_idxs.setdefault(tmpl, []).append(i)

        # db_id → global indices
        self.db_index = {}
        for i, db_id in enumerate(db_ids):
            if db_id:
                self.db_index.setdefault(db_id, []).append(i)

        plain_texts = [nl.lower().strip() for nl in nl_list]
        aug_texts   = [self._augment_nl(nl.lower().strip(), db)
                       for nl, db in zip(nl_list, db_ids)]

        # RF classifier: trained on PLAIN NL (so it generalises to unseen DBs)
        X_plain = self.plain_tfidf.fit_transform(plain_texts)
        y = self.label_encoder.fit_transform(self.train_templates)
        self.clf.fit(X_plain, y)

        # Retrieval indexes: one with schema, one plain
        self._schema_tfidf    = TfidfVectorizer(ngram_range=(1, 2),
                                                sublinear_tf=True, min_df=1)
        self._plain_ret_tfidf = TfidfVectorizer(ngram_range=(1, 2),
                                                sublinear_tf=True, min_df=1)
        self._schema_vecs     = self._schema_tfidf.fit_transform(aug_texts)
        self._plain_ret_vecs  = self._plain_ret_tfidf.fit_transform(plain_texts)

        self.is_trained = True  # BUG FIX: was never set, causing predict() to always return fallback
        schema_aware = sum(1 for d in db_ids if d)
        print(f"[RandomForest] Trained | {len(nl_list)} samples | "
              f"{len(set(self.train_templates))} templates | "
              f"{schema_aware} schema-augmented | "
              f"n_estimators={self.n_estimators}")
        return self

    def _best_from_pool(self, pool: list, q_schema_vec,
                        q_plain_vec, db_id: str) -> int:
        """Return global index of best candidate from pool."""
        if not pool:
            return 0
        known_db = db_id and db_id in self.db_index
        if known_db:
            vecs = self._schema_vecs[pool]
            sims = cosine_similarity(q_schema_vec, vecs)[0]
        else:
            vecs = self._plain_ret_vecs[pool]
            sims = cosine_similarity(q_plain_vec, vecs)[0]
        return pool[int(np.argmax(sims))]

    def predict(self, nl_query: str, db_id: str = '') -> str:
        if not self.is_trained or not self.train_sql:
            return "SELECT * FROM unknown;"

        nl_clean  = nl_query.lower().strip()
        aug_nl    = self._augment_nl(nl_clean, db_id)

        q_plain   = self.plain_tfidf.transform([nl_clean])
        q_schema  = self._schema_tfidf.transform([aug_nl])
        q_plain_r = self._plain_ret_tfidf.transform([nl_clean])

        # 1. RF: use top-K most probable templates (not just argmax) to build
        #    a candidate pool — then re-rank by cosine within that pool.
        #    This fixes over-commitment to a single wrong template.
        try:
            class_probs    = self.clf.predict_proba(q_plain)[0]
            top_k_classes  = np.argsort(class_probs)[::-1][:5]   # top 5 templates
            pool = []
            for cls in top_k_classes:
                if class_probs[cls] < 0.02:   # skip negligible templates
                    break
                tmpl = self.label_encoder.inverse_transform([cls])[0]
                pool.extend(self.template_to_idxs.get(tmpl, []))
            if pool:
                return self.train_sql[
                    self._best_from_pool(pool, q_schema, q_plain_r, db_id)]
        except Exception:
            pass

        # 2. Fallback: global cosine over all training examples
        if db_id and db_id in self.db_index:
            pool  = self.db_index[db_id]
            vecs  = self._schema_vecs[pool]
            sims  = cosine_similarity(q_schema, vecs)[0]
            return self.train_sql[pool[int(np.argmax(sims))]]

        sims = cosine_similarity(q_plain_r, self._plain_ret_vecs)[0]
        return self.train_sql[int(np.argmax(sims))]

    def predict_batch(self, nl_queries: list, db_ids: list = None) -> list:
        db_ids = db_ids if db_ids is not None else [''] * len(nl_queries)
        return [self.predict(nl, db) for nl, db in zip(nl_queries, db_ids)]

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'plain_tfidf':       self.plain_tfidf,
                'clf':               self.clf,
                'label_encoder':     self.label_encoder,
                'train_nl':          self.train_nl,
                'train_sql':         self.train_sql,
                'train_db_ids':      self.train_db_ids,
                'train_templates':   self.train_templates,
                'template_to_idxs':  self.template_to_idxs,
                'db_index':          self.db_index,
                'schema_tfidf':      self._schema_tfidf,
                'plain_ret_tfidf':   self._plain_ret_tfidf,
                'schema_vecs':       self._schema_vecs,
                'plain_ret_vecs':    self._plain_ret_vecs,
                'schema':            self.schema,
            }, f)

    def load(self, path: str):
        with open(path, 'rb') as f:
            d = pickle.load(f)
        self.plain_tfidf       = d['plain_tfidf']
        self.clf               = d['clf']
        self.label_encoder     = d['label_encoder']
        self.train_nl          = d['train_nl']
        self.train_sql         = d['train_sql']
        self.train_db_ids      = d.get('train_db_ids', [])
        self.train_templates   = d['train_templates']
        self.template_to_idxs  = d.get('template_to_idxs', {})
        self.db_index          = d.get('db_index', {})
        self._schema_tfidf     = d.get('schema_tfidf')
        self._plain_ret_tfidf  = d.get('plain_ret_tfidf')
        self._schema_vecs      = d.get('schema_vecs')
        self._plain_ret_vecs   = d.get('plain_ret_vecs')
        self.schema            = d.get('schema', {})
        self.is_trained        = True
        return self