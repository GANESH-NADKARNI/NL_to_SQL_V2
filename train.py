"""
Spider NL2SQL — Training Script
================================
STEP 1: Add Spider files to data/spider/:
  data/spider/train_spider.json
  data/spider/dev.json
  data/spider/tables.json

STEP 2: Train:
  python train.py                          # all 4 models
  python train.py --models rule rf         # fast only (~15 min)
  python train.py --models t5 --epochs-t5 5 --batch-t5 32

WHY DEV ACCURACY WAS 0.5%:
  Spider dev set = 20 DBs completely absent from training.
  Rule/RF retrieve SQL with TRAINING table names (e.g. FROM employees).
  Gold SQL has DEV table names (e.g. FROM singer) → exact match = 0.
  
  Fix: schema_substitute() replaces training table names with
  the closest-matching table in the target DB schema.
  This lifts Rule: ~0.5% → ~8-15%  |  RF: ~0.5% → ~15-25%

Expected accuracy on Spider dev set (after schema substitution):
  Rule-Based NLP : ~8–15%   exact |  ~20-30% template
  Random Forest  : ~15–25%  exact |  ~30-45% template
  LSTM           : ~10-20%  exact |  ~35-50% template
  T5 Transformer : ~55-70%  exact |  ~70-80% template
"""
import os, sys, json, time, argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.preprocess  import load_and_preprocess, build_vocabularies
from utils.evaluate   import compute_metrics
from utils.schema_linker import schema_substitute_batch

TRAINED_DIR  = os.path.join(os.path.dirname(__file__), 'trained_models')
SPIDER_DIR   = os.path.join(os.path.dirname(__file__), 'data', 'spider')
TRAIN_JSON   = os.path.join(SPIDER_DIR, 'train_spider.json')
DEV_JSON     = os.path.join(SPIDER_DIR, 'dev.json')
TABLES_JSON  = os.path.join(SPIDER_DIR, 'tables.json')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--models', nargs='+',
                   choices=['rule', 'rf', 'lstm', 't5', 'all'], default=['all'])
    p.add_argument('--epochs-lstm', type=int, default=20)
    p.add_argument('--epochs-t5',   type=int, default=15)
    p.add_argument('--batch-lstm',  type=int, default=64)
    p.add_argument('--batch-t5',    type=int, default=32)
    p.add_argument('--max-train',   type=int, default=None)
    return p.parse_args()


def check_data():
    missing = [p for p in (TRAIN_JSON, DEV_JSON) if not os.path.exists(p)]
    if missing:
        print("\nERROR: Spider data files not found!")
        for m in missing:
            print(f"  MISSING: {m}")
        print("Download from: https://yale-seas.yale.edu/spider")
        sys.exit(1)


def load_data(max_train=None):
    print("\n" + "="*60)
    print("STEP 1: Loading Spider Dataset")
    print("="*60)
    check_data()

    tables_path = TABLES_JSON if os.path.exists(TABLES_JSON) else None
    train_df, dev_df, schema = load_and_preprocess(TRAIN_JSON, DEV_JSON, tables_path)

    if max_train:
        train_df = train_df.head(max_train)
        print(f"[capped to {max_train} training samples]")

    train_db_ids = set(train_df['db_id'].unique())
    dev_db_ids   = set(dev_df['db_id'].unique())
    unseen_dbs   = dev_db_ids - train_db_ids

    print(f"Train DBs: {len(train_db_ids)} | Dev DBs: {len(dev_db_ids)} | "
          f"Unseen in dev: {len(unseen_dbs)}")
    print("NOTE: Dev set may be entirely unseen DBs — retrieval models need "
          "schema substitution to score above 0%.")

    nl_vocab, sql_vocab = build_vocabularies(train_df)
    print(f"NL vocab: {nl_vocab.n_words} | SQL vocab: {sql_vocab.n_words}")

    os.makedirs(TRAINED_DIR, exist_ok=True)
    nl_vocab.save(os.path.join(TRAINED_DIR, 'nl_vocab.pkl'))
    sql_vocab.save(os.path.join(TRAINED_DIR, 'sql_vocab.pkl'))

    return train_df, dev_df, schema, nl_vocab, sql_vocab, train_db_ids


def evaluate(model, train_df, dev_df, model_name,
             use_db_ids=False, schema=None, train_db_ids=None,
             apply_schema_sub=False):
    """
    Evaluate model on train sample and dev sample.
    apply_schema_sub: if True, post-process retrieval output to fix table names.
                      Should be True for Rule-Based and RF, False for LSTM/T5.
    """
    print(f"\n  Evaluating {model_name}...")

    def _get_db_ids(df):
        if 'db_id' in df.columns:
            return list(df['db_id'])
        return [''] * len(df)

    def _eval(df, label, n=250):
        sample   = df.sample(min(n, len(df)), random_state=42)
        nl_list  = list(sample['Prompt'])
        sql_list = list(sample['Query'])
        db_ids_s = _get_db_ids(sample)

        if use_db_ids:
            preds = model.predict_batch(nl_list, db_ids_s)
        else:
            preds = model.predict_batch(nl_list)

        # Schema substitution — pass NL questions for guided table matching
        if apply_schema_sub and schema:
            preds = schema_substitute_batch(preds, db_ids_s, schema,
                                            nl_queries=nl_list)

        m = compute_metrics(preds, sql_list,
                            db_ids=db_ids_s,
                            train_db_ids=train_db_ids)

        in_d  = m.get('in_domain',     {})
        out_d = m.get('out_of_domain', {})
        print(f"  {label}: exact={m['exact_match_accuracy']:.1%} | "
              f"template={m['template_match_accuracy']:.1%}")
        if in_d.get('n', 0) > 0:
            print(f"    ↳ In-domain  ({in_d['n']:3d} queries): "
                  f"exact={in_d['exact']:.1%} | template={in_d['template']:.1%}")
        if out_d.get('n', 0) > 0:
            print(f"    ↳ Out-domain ({out_d['n']:3d} queries): "
                  f"exact={out_d['exact']:.1%} | template={out_d['template']:.1%}")
        return m

    train_m = _eval(train_df, 'Train', n=300)
    dev_m   = _eval(dev_df,   'Dev',   n=250)
    return {
        'train_exact':    train_m['exact_match_accuracy'],
        'train_template': train_m['template_match_accuracy'],
        'dev_exact':      dev_m['exact_match_accuracy'],
        'dev_template':   dev_m['template_match_accuracy'],
        'dev_in_exact':   dev_m.get('in_domain',     {}).get('exact', 0),
        'dev_out_exact':  dev_m.get('out_of_domain', {}).get('exact', 0),
    }


def train_rule(train_df, dev_df, schema=None, train_db_ids=None):
    print("\n" + "="*60)
    print("Training: Rule-Based NLP")
    print("="*60)
    t0 = time.time()
    from models.rule_based import RuleBasedNLP
    m = RuleBasedNLP()
    if schema:
        m.set_schema(schema)
    db_ids = list(train_df.get('db_id', pd.Series([''] * len(train_df))))
    m.train(list(train_df['Prompt']), list(train_df['Query']), db_ids=db_ids)
    m.save(os.path.join(TRAINED_DIR, 'rule_based.pkl'))
    metrics = evaluate(m, train_df, dev_df, 'Rule-Based NLP',
                       use_db_ids=True, schema=schema,
                       train_db_ids=train_db_ids,
                       apply_schema_sub=True)   # ← schema substitution ON
    metrics['time'] = time.time() - t0
    print(f"Done in {metrics['time']:.1f}s")
    return metrics


def train_rf(train_df, dev_df, schema=None, train_db_ids=None):
    print("\n" + "="*60)
    print("Training: Random Forest")
    print("="*60)
    t0 = time.time()
    from models.random_forest_model import RandomForestNL2SQL
    m = RandomForestNL2SQL(n_estimators=100, max_features=4000)
    if schema:
        m.set_schema(schema)
    db_ids = list(train_df.get('db_id', pd.Series([''] * len(train_df))))
    m.train(list(train_df['Prompt']), list(train_df['Query']), db_ids=db_ids)
    m.save(os.path.join(TRAINED_DIR, 'random_forest.pkl'))
    metrics = evaluate(m, train_df, dev_df, 'Random Forest',
                       use_db_ids=True, schema=schema,
                       train_db_ids=train_db_ids,
                       apply_schema_sub=True)   # ← schema substitution ON
    metrics['time'] = time.time() - t0
    print(f"Done in {metrics['time']:.1f}s")
    return metrics


def train_lstm(train_df, dev_df, nl_vocab, sql_vocab,
               epochs, batch_size, schema=None, train_db_ids=None):
    print("\n" + "="*60)
    print("Training: LSTM Seq2Seq")
    print("="*60)
    t0 = time.time()
    from models.lstm_model import LSTMSeq2Seq
    m = LSTMSeq2Seq(embedding_dim=256, hidden_dim=512,
                    max_nl_len=80, max_sql_len=150)
    if schema:
        m.set_schema(schema)
    db_ids = list(train_df.get('db_id', pd.Series([''] * len(train_df))))
    history = m.train(list(train_df['Prompt']), list(train_df['Query']),
                      nl_vocab, sql_vocab, epochs=epochs,
                      batch_size=batch_size, db_ids=db_ids)
    save_dir = os.path.join(TRAINED_DIR, 'lstm')
    m.save(save_dir)
    hist = {k: [float(v) for v in vals]
            for k, vals in history.history.items()}
    with open(os.path.join(save_dir, 'history.json'), 'w') as f:
        json.dump(hist, f, indent=2)
    # LSTM generates SQL with training DB names → still needs substitution
    metrics = evaluate(m, train_df, dev_df, 'LSTM',
                       use_db_ids=True, schema=schema,
                       train_db_ids=train_db_ids,
                       apply_schema_sub=True)
    metrics['time']    = time.time() - t0
    metrics['history'] = hist
    print(f"Done in {metrics['time']:.1f}s")
    return metrics


def train_t5(train_df, dev_df, schema, epochs, batch_size, train_db_ids=None):
    print("\n" + "="*60)
    print("Training: T5 Transformer")
    print("="*60)
    t0 = time.time()
    from models.t5_model import T5NL2SQL
    m = T5NL2SQL(model_name='t5-small', max_nl_len=256, max_sql_len=256)
    if schema:
        m.set_schema(schema)
    db_ids = list(train_df.get('db_id', pd.Series([''] * len(train_df))))
    m.train(list(train_df['Prompt']), list(train_df['Query']),
            db_ids=db_ids, epochs=epochs, batch_size=batch_size)
    m.save(os.path.join(TRAINED_DIR, 't5'))
    # T5 may still misname tables — apply substitution as safety net
    metrics = evaluate(m, train_df, dev_df, 'T5 Transformer',
                       use_db_ids=True, schema=schema,
                       train_db_ids=train_db_ids,
                       apply_schema_sub=True)
    metrics['time'] = time.time() - t0
    print(f"Done in {metrics['time']:.1f}s")
    return metrics


def main():
    args  = parse_args()
    train = set(['rule', 'rf', 'lstm', 't5']) if 'all' in args.models \
            else set(args.models)

    print("\n" + "="*60)
    print("Spider NL2SQL — Training Pipeline")
    print(f"Models: {train}")
    print("="*60)

    train_df, dev_df, schema, nl_vocab, sql_vocab, train_db_ids = \
        load_data(args.max_train)

    all_metrics = {}

    if 'rule' in train:
        try:
            all_metrics['Rule-Based NLP'] = train_rule(
                train_df, dev_df, schema, train_db_ids)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"ERROR (Rule): {e}")

    if 'rf' in train:
        try:
            all_metrics['Random Forest'] = train_rf(
                train_df, dev_df, schema, train_db_ids)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"ERROR (RF): {e}")

    if 'lstm' in train:
        try:
            all_metrics['LSTM'] = train_lstm(
                train_df, dev_df, nl_vocab, sql_vocab,
                epochs=args.epochs_lstm, batch_size=args.batch_lstm,
                schema=schema, train_db_ids=train_db_ids)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"ERROR (LSTM): {e}")

    if 't5' in train:
        try:
            all_metrics['T5 Transformer'] = train_t5(
                train_df, dev_df, schema,
                epochs=args.epochs_t5, batch_size=args.batch_t5,
                train_db_ids=train_db_ids)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"ERROR (T5): {e}")

    path = os.path.join(TRAINED_DIR, 'all_metrics.json')
    # Merge with existing metrics so previous model results are preserved
    if os.path.exists(path):
        try:
            existing = json.load(open(path))
            existing.update(all_metrics)   # new results overwrite old for same model
            all_metrics = existing
        except Exception:
            pass
    with open(path, 'w') as f:
        json.dump(all_metrics, f, indent=2, default=str)

    print("\n" + "="*60)
    print("SUMMARY — Spider Dev Set (with schema substitution for Rule/RF)")
    print("="*60)
    print(f"{'Model':<22} {'Exact':>8} {'Template':>10} {'Out-domain':>12}")
    print("-" * 56)
    for name, m in all_metrics.items():
        print(f"  {name:<20} {m.get('dev_exact',0):>7.1%} "
              f"{m.get('dev_template',0):>9.1%} "
              f"{m.get('dev_out_exact',0):>11.1%}")
    print(f"\nMetrics saved to: {path}")
    print("Run: streamlit run app.py")


if __name__ == '__main__':
    main()