"""
Evaluation utilities for Spider NL2SQL.

Key addition: in_domain vs out_of_domain split.
Spider dev set is entirely out-of-domain (unseen DBs).
Retrieval models fail on out-of-domain without schema substitution.
"""
import re


def normalize_sql(sql: str) -> str:
    sql = sql.upper().strip().rstrip(';')
    sql = re.sub(r'\s+', ' ', sql)
    sql = re.sub(r"'[^']*'", "'<STR>'", sql)
    sql = re.sub(r'\b\d+(\.\d+)?\b', '<NUM>', sql)
    return sql


def extract_template(sql: str) -> str:
    """SQL keyword structure only — ignores table/column names."""
    sql_up = sql.upper()
    kws = [kw for kw in ['SELECT', 'FROM', 'WHERE', 'JOIN', 'LEFT JOIN',
                          'GROUP BY', 'ORDER BY', 'HAVING', 'LIMIT',
                          'DISTINCT', 'COUNT', 'SUM', 'AVG', 'MAX', 'MIN',
                          'UNION', 'INTERSECT', 'EXCEPT', 'BETWEEN',
                          'NOT IN', 'NOT EXISTS']
           if kw in sql_up]
    return '|'.join(kws)


def exact_match(pred: str, true: str) -> bool:
    return normalize_sql(pred) == normalize_sql(true)


def template_match(pred: str, true: str) -> bool:
    return extract_template(pred) == extract_template(true)


def compute_metrics(predictions: list, ground_truths: list,
                    db_ids: list = None, train_db_ids: set = None) -> dict:
    """
    Compute metrics with optional in-domain / out-of-domain split.

    Spider dev set is entirely out-of-domain (unseen DBs).
    train_db_ids: set of DB IDs seen during training.
    """
    n = len(predictions)
    em, tm = 0, 0
    per_q  = []
    in_em, in_tm, in_n   = 0, 0, 0
    out_em, out_tm, out_n = 0, 0, 0

    for i, (pred, true) in enumerate(zip(predictions, ground_truths)):
        e = exact_match(pred, true)
        t = template_match(pred, true)
        em += int(e)
        tm += int(t)

        db_id  = db_ids[i] if db_ids else ''
        in_dom = (train_db_ids is not None and db_id in train_db_ids)
        if in_dom:
            in_em += int(e); in_tm += int(t); in_n += 1
        else:
            out_em += int(e); out_tm += int(t); out_n += 1

        per_q.append({'predicted': pred, 'expected': true,
                      'exact_match': e, 'template_match': t,
                      'db_id': db_id, 'in_domain': in_dom})

    result = {
        'exact_match_accuracy':    em / n if n else 0.0,
        'template_match_accuracy': tm / n if n else 0.0,
        'total': n, 'exact_correct': em, 'template_correct': tm,
        'per_query': per_q,
    }
    if train_db_ids is not None:
        result['in_domain']     = {'exact': in_em/in_n  if in_n  else 0.0,
                                   'template': in_tm/in_n  if in_n  else 0.0, 'n': in_n}
        result['out_of_domain'] = {'exact': out_em/out_n if out_n else 0.0,
                                   'template': out_tm/out_n if out_n else 0.0, 'n': out_n}
    return result