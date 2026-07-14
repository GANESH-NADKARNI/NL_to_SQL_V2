"""
Spider NL2SQL Research — Streamlit App
Run: streamlit run app.py
"""
import os, sys, json, time
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

st.set_page_config(page_title="Spider NL2SQL", page_icon="🕷️",
                   layout="wide", initial_sidebar_state="expanded")

TRAINED_DIR = os.path.join(os.path.dirname(__file__), 'trained_models')
SPIDER_DIR  = os.path.join(os.path.dirname(__file__), 'data', 'spider')

MODEL_COLORS = {'Rule-Based NLP':'#FF6B9D','Random Forest':'#4ECDC4',
                'LSTM':'#45B7D1','T5 Transformer':'#FFA07A'}
MODEL_ICONS  = {'Rule-Based NLP':'🎯','Random Forest':'🌲',
                'LSTM':'🔁','T5 Transformer':'⚡'}

st.markdown("""
<style>
.main,[data-testid="stApp"]{background:#0f1117}
[data-testid="stSidebar"]{background:#1a1d2e;border-right:1px solid #2d3159}
.sql-box{background:#1e2235;border:1px solid #3d4166;border-radius:8px;
         padding:14px;font-family:'Courier New',monospace;font-size:13px;
         color:#c9d1d9;white-space:pre-wrap;word-break:break-word}
.sql-box.match{border-left:4px solid #4CAF50!important;background:#1a2e1a}
.sql-box.no-match{border-left:4px solid #f44336!important;background:#2e1a1a}
.sql-box.expected{border-left:4px solid #4CAF50}
.sql-box.predicted{border-left:4px solid #2196F3}
</style>""", unsafe_allow_html=True)


# ── Loaders ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_models():
    models, errors = {}, {}

    rb_path = os.path.join(TRAINED_DIR, 'rule_based.pkl')
    if os.path.exists(rb_path):
        try:
            from models.rule_based import RuleBasedNLP
            m = RuleBasedNLP(); m.load(rb_path)
            models['Rule-Based NLP'] = m
        except Exception as e:
            errors['Rule-Based NLP'] = str(e)

    rf_path = os.path.join(TRAINED_DIR, 'random_forest.pkl')
    if os.path.exists(rf_path):
        try:
            from models.random_forest_model import RandomForestNL2SQL
            m = RandomForestNL2SQL(); m.load(rf_path)
            models['Random Forest'] = m
        except Exception as e:
            errors['Random Forest'] = str(e)

    lstm_dir = os.path.join(TRAINED_DIR, 'lstm')
    if os.path.exists(lstm_dir):
        try:
            from models.lstm_model import LSTMSeq2Seq
            from data.preprocess import Vocabulary
            nl_v  = Vocabulary.load(os.path.join(TRAINED_DIR, 'nl_vocab.pkl'))
            sql_v = Vocabulary.load(os.path.join(TRAINED_DIR, 'sql_vocab.pkl'))
            m = LSTMSeq2Seq(); m.load(lstm_dir, nl_v, sql_v)
            models['LSTM'] = m
        except Exception as e:
            errors['LSTM'] = str(e)

    t5_dir = os.path.join(TRAINED_DIR, 't5')
    if os.path.exists(t5_dir):
        try:
            from models.t5_model import T5NL2SQL
            m = T5NL2SQL(); m.load(t5_dir)
            models['T5 Transformer'] = m
        except Exception as e:
            errors['T5 Transformer'] = str(e)

    return models, errors


@st.cache_data(show_spinner=False)
def load_dev_data():
    dev_path = os.path.join(SPIDER_DIR, 'dev.json')
    if not os.path.exists(dev_path):
        return None, None
    from data.preprocess import load_spider_json, load_spider_tables
    dev_df = load_spider_json(dev_path)
    schema = None
    t_path = os.path.join(SPIDER_DIR, 'tables.json')
    if os.path.exists(t_path):
        schema = load_spider_tables(t_path)
    return dev_df, schema


@st.cache_data(show_spinner=False)
def load_metrics():
    path = os.path.join(TRAINED_DIR, 'all_metrics.json')
    return json.load(open(path)) if os.path.exists(path) else {}


# ── Helpers ───────────────────────────────────────────────────────
def norm_sql(sql):
    import re
    sql = sql.upper().strip().rstrip(';')
    sql = re.sub(r'\s+', ' ', sql)
    sql = re.sub(r"'[^']*'", "'<STR>'", sql)
    sql = re.sub(r'\b\d+(\.\d+)?\b', '<NUM>', sql)
    return sql

def tmpl(sql):
    import re
    sql_up = sql.upper()
    kws = [k for k in ['SELECT','FROM','WHERE','JOIN','GROUP BY','ORDER BY',
                        'HAVING','LIMIT','DISTINCT','COUNT','AVG','MAX','MIN']
           if k in sql_up]
    ts  = re.findall(r'FROM\s+(\w+)|JOIN\s+(\w+)', sql, re.IGNORECASE)
    return '|'.join(kws)+'||'+'|'.join(sorted(set(t for tp in ts for t in tp if t)))

def is_em(p, g): return norm_sql(p) == norm_sql(g)
def is_tm(p, g): return tmpl(p)     == tmpl(g)

def render_comparison(mname, pred, expected):
    color = MODEL_COLORS.get(mname, '#888')
    icon  = MODEL_ICONS.get(mname, '🤖')
    em, tm_ = is_em(pred, expected), is_tm(pred, expected)
    badge  = '✅ Exact Match' if em else ('🟡 Template Match' if tm_ else '❌ No Match')
    bcls   = 'color:#4CAF50' if em else ('color:#FF9800' if tm_ else 'color:#f44336')
    st.markdown(f'<div style="border-left:3px solid {color};padding-left:12px;margin-bottom:8px">'
                f'<b style="color:{color}">{icon} {mname}</b> &nbsp; '
                f'<span style="{bcls}">{badge}</span></div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Expected**")
        st.markdown(f'<div class="sql-box expected">{expected}</div>', unsafe_allow_html=True)
    with c2:
        st.markdown("**Predicted**")
        mc = 'match' if em else 'no-match'
        st.markdown(f'<div class="sql-box predicted {mc}">{pred}</div>', unsafe_allow_html=True)


def run_batch(models, nl_list, sql_list, db_ids=None):
    results  = {}
    progress = st.progress(0)
    status   = st.empty()
    names    = list(models.keys())
    for i, (mname, model) in enumerate(models.items()):
        status.text(f"Evaluating {mname}...")
        progress.progress(i / len(names))
        try:
            t0 = time.time()
            preds = model.predict_batch(nl_list, db_ids) if db_ids else model.predict_batch(nl_list)
            elapsed = time.time() - t0
            em_hits = sum(is_em(p,t) for p,t in zip(preds, sql_list))
            tm_hits = sum(is_tm(p,t) for p,t in zip(preds, sql_list))
            n       = len(sql_list)
            per_q   = [{'NL Query': nl, 'Expected': g, 'Predicted': p,
                        'Exact': '✅' if is_em(p,g) else '❌',
                        'Template': '✅' if is_tm(p,g) else '❌'}
                       for nl, g, p in zip(nl_list, sql_list, preds)]
            results[mname] = {'exact_acc': em_hits/n, 'template_acc': tm_hits/n,
                              'em': em_hits, 'tm': tm_hits, 'n': n,
                              'time': elapsed, 'per_q': per_q}
        except Exception as e:
            st.warning(f"{mname}: {e}")
            results[mname] = {'exact_acc':0,'template_acc':0,'em':0,'tm':0,
                              'n':len(sql_list),'time':0,'per_q':[]}
        progress.progress((i+1)/len(names))
    progress.empty(); status.empty()
    return results


def render_batch_results(results):
    names  = list(results.keys())
    colors = [MODEL_COLORS.get(m,'#888') for m in names]
    ea     = [results[m]['exact_acc']*100    for m in names]
    ta     = [results[m]['template_acc']*100 for m in names]

    fig = go.Figure()
    x   = list(range(len(names)))
    w   = 0.35
    fig.add_trace(go.Bar(name='Template Accuracy',
                         x=[n-w/2 for n in x], y=ta, width=w,
                         marker_color=colors, opacity=0.85,
                         text=[f"{v:.1f}%" for v in ta], textposition='outside'))
    fig.add_trace(go.Bar(name='Exact Match',
                         x=[n+w/2 for n in x], y=ea, width=w,
                         marker_color=colors, opacity=0.55,
                         text=[f"{v:.1f}%" for v in ea], textposition='outside'))
    fig.update_layout(
        title='Model Accuracy — Spider Dev Set',
        xaxis=dict(tickvals=x, ticktext=names, color='#ccc'),
        yaxis=dict(range=[0,115], ticksuffix='%', color='#ccc', gridcolor='#2d3159'),
        paper_bgcolor='#1a1d2e', plot_bgcolor='#1a1d2e',
        font=dict(color='#ccc'), height=420,
        legend=dict(bgcolor='#252840'))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Summary")
    rows = [{'Model': f"{MODEL_ICONS.get(m,'🤖')} {m}",
             'Exact Match': f"{results[m]['exact_acc']*100:.1f}%",
             'Template Accuracy': f"{results[m]['template_acc']*100:.1f}%",
             'Correct (Exact)': f"{results[m]['em']}/{results[m]['n']}",
             'Time': f"{results[m]['time']:.1f}s"}
            for m in names]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("#### Per-Query Results")
    tabs = st.tabs([f"{MODEL_ICONS.get(m,'🤖')} {m}" for m in names])
    for tab, m in zip(tabs, names):
        with tab:
            pq = results[m]['per_q']
            if pq:
                st.dataframe(pd.DataFrame(pq), use_container_width=True, height=400)


# ── SIDEBAR ───────────────────────────────────────────────────────
def render_sidebar(models, metrics):
    with st.sidebar:
        st.markdown("## 🕷️ Spider NL2SQL")
        st.markdown(f"**{len(models)} MODELS LOADED**" if models else "⚠️ No models")
        st.divider()
        st.markdown("### 📊 Dev Set Metrics")
        for mname in ['Rule-Based NLP','Random Forest','LSTM','T5 Transformer']:
            color  = MODEL_COLORS[mname]
            icon   = MODEL_ICONS[mname]
            loaded = mname in models
            m      = metrics.get(mname, {})
            em     = m.get('dev_exact', 0) * 100
            tm_    = m.get('dev_template', 0) * 100
            sc     = color if loaded else '#555'
            st.markdown(f"""
            <div style="background:#252840;border-radius:8px;padding:10px 14px;
                        margin:6px 0;border-left:4px solid {sc}">
              <div style="font-size:14px;font-weight:600;color:#fff">{icon} {mname}</div>
              <div style="font-size:12px;color:#aaa">
                <span style="color:{sc}">●</span>
                {'loaded' if loaded else 'not trained'}<br>
                <b style="color:{color}">{tm_:.1f}%</b>
                <span style="color:#888"> template · </span>
                <b style="color:{color}">{em:.1f}%</b>
                <span style="color:#888"> exact</span>
              </div>
            </div>""", unsafe_allow_html=True)

        st.divider()
        st.markdown("### 📂 Dataset")
        dev_path = os.path.join(SPIDER_DIR, 'dev.json')
        if os.path.exists(dev_path):
            st.success("✅ Spider dataset found")
        else:
            st.error("❌ Spider data missing")
            st.caption("Add to data/spider/:\n- train_spider.json\n- dev.json\n- tables.json")

        if not models:
            st.divider()
            st.warning("Run training first:\n```\npython train.py\n```")


# ── MAIN ──────────────────────────────────────────────────────────
def main():
    with st.spinner("Loading models..."):
        models, errors = load_models()
    metrics        = load_metrics()
    dev_df, schema = load_dev_data()

    render_sidebar(models, metrics)

    if errors:
        with st.expander("⚠️ Load errors"):
            for m, e in errors.items():
                st.error(f"**{m}**: {e}")

    tab1, tab2, tab3 = st.tabs([
        "🔍 Single Query",
        "🟢 Dev Set Batch Test",
        "📊 Model Comparison",
    ])

    # ── TAB 1: Single Query ───────────────────────────────────────
    with tab1:
        st.markdown("### Single Query — All 4 Models")
        st.caption("Select a question from Spider dev set or type your own.")

        mode = st.radio("Input mode", ["Pick from dev set", "Type manually"],
                        horizontal=True)

        if mode == "Pick from dev set" and dev_df is not None:
            opts = dev_df['Prompt'].tolist()
            idx  = st.selectbox("Select question",
                                range(len(opts)),
                                format_func=lambda i: f"[{i+1}] {opts[i][:90]}")
            nl_input  = dev_df.iloc[idx]['Prompt']
            db_id     = dev_df.iloc[idx].get('db_id', '')
            expected  = dev_df.iloc[idx]['Query']
            st.markdown(f"**DB:** `{db_id}` &nbsp; **Question:** `{nl_input}`")
        else:
            nl_input = st.text_input("Your question:", "How many singers are there?")
            db_id    = st.text_input("DB id (optional, for T5 schema hint):", "")
            expected = st.text_input("Expected SQL (optional):", "")

        if st.button("▶ Run All Models", type="primary") and models:
            st.divider()
            for mname, model in models.items():
                try:
                    pred = model.predict(nl_input, db_id)
                except Exception as e:
                    pred = f"-- Error: {e}"
                if expected:
                    render_comparison(mname, pred, expected)
                else:
                    color = MODEL_COLORS.get(mname, '#888')
                    icon  = MODEL_ICONS.get(mname, '🤖')
                    st.markdown(f"**{icon} {mname}**")
                    st.markdown(f'<div class="sql-box predicted">{pred}</div>',
                                unsafe_allow_html=True)
                st.divider()

    # ── TAB 2: Batch Test ─────────────────────────────────────────
    with tab2:
        st.markdown("### Spider Dev Set — Batch Evaluation")
        if dev_df is None:
            st.error("Spider dev.json not found in data/spider/")
        elif not models:
            st.warning("No models loaded. Run `python train.py` first.")
        else:
            col1, col2 = st.columns([2,1])
            with col1:
                n = st.slider("Number of dev queries to test",
                              10, min(500, len(dev_df)), 100, 10)
            with col2:
                st.metric("Total Dev Queries", len(dev_df))

            if st.button("▶ Run Batch Test", type="primary"):
                sample   = dev_df.sample(n=min(n, len(dev_df)), random_state=42)
                db_ids   = list(sample.get('db_id', pd.Series([''] * len(sample))))
                st.info(f"Testing {len(sample)} queries on {len(models)} models...")
                with st.spinner("Running..."):
                    results = run_batch(models,
                                        list(sample['Prompt']),
                                        list(sample['Query']),
                                        db_ids=db_ids)
                st.success("Done!")
                render_batch_results(results)
                st.session_state['batch_results'] = results
            elif 'batch_results' in st.session_state:
                render_batch_results(st.session_state['batch_results'])

    # ── TAB 3: Comparison Chart ───────────────────────────────────
    with tab3:
        st.markdown("### Expected Accuracy Order: Rule < RF < LSTM < T5")
        st.caption("On Spider (200 DBs, 1020 tables) the ordering holds because "
                   "schema diversity breaks simple retrieval methods.")

        if metrics:
            names  = list(metrics.keys())
            em_vals = [metrics[m].get('dev_exact', 0)*100 for m in names]
            tm_vals = [metrics[m].get('dev_template', 0)*100 for m in names]
            colors  = [MODEL_COLORS.get(m,'#888') for m in names]

            fig = go.Figure()
            fig.add_trace(go.Bar(name='Exact Match', x=names, y=em_vals,
                                 marker_color=colors, opacity=0.9,
                                 text=[f"{v:.1f}%" for v in em_vals],
                                 textposition='outside'))
            fig.add_trace(go.Bar(name='Template Match', x=names, y=tm_vals,
                                 marker_color=colors, opacity=0.5,
                                 text=[f"{v:.1f}%" for v in tm_vals],
                                 textposition='outside'))
            fig.add_annotation(
                text="Expected order: Rule < RF < LSTM < T5",
                xref="paper", yref="paper", x=0.5, y=1.08,
                showarrow=False, font=dict(size=12, color='#aaa'))
            fig.update_layout(
                barmode='group',
                xaxis=dict(color='#ccc'), yaxis=dict(range=[0,110],
                ticksuffix='%', color='#ccc', gridcolor='#2d3159'),
                paper_bgcolor='#1a1d2e', plot_bgcolor='#1a1d2e',
                font=dict(color='#ccc'), height=450,
                legend=dict(bgcolor='#252840'))
            st.plotly_chart(fig, use_container_width=True)

            # Published benchmarks reference
            st.markdown("#### Published Spider Benchmarks (for reference)")
            ref = pd.DataFrame([
                {'Model': '🎯 Rule-Based NLP',  'Our Result': f"{metrics.get('Rule-Based NLP',{}).get('dev_exact',0)*100:.1f}%",  'Published': '~10%'},
                {'Model': '🌲 Random Forest',   'Our Result': f"{metrics.get('Random Forest',{}).get('dev_exact',0)*100:.1f}%",   'Published': '~25%'},
                {'Model': '🔁 LSTM Seq2Seq',    'Our Result': f"{metrics.get('LSTM',{}).get('dev_exact',0)*100:.1f}%",            'Published': '~48% (SyntaxSQLNet)'},
                {'Model': '⚡ T5 Transformer',  'Our Result': f"{metrics.get('T5 Transformer',{}).get('dev_exact',0)*100:.1f}%",  'Published': '~71% (T5-3B)'},
            ])
            st.dataframe(ref, use_container_width=True, hide_index=True)
        else:
            st.info("Train models first to see the comparison chart.\n\n"
                    "```bash\npython train.py\n```")


if __name__ == '__main__':
    main()