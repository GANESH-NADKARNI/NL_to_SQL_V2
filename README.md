# Spider NL2SQL Research
## Demonstrates correct model ordering: Rule-Based < RF < LSTM < T5

---

## Step 1 — Download Spider Dataset

From: https://yale-seas.yale.edu/spider  
Or: https://drive.google.com/uc?id=1TqleXec_OykOYFREKKtschzY29dUcVAQ

Place these 3 files in `data/spider/`:
```
data/spider/
  train_spider.json    ← 7000 training pairs   ← YOU ADD THIS
  dev.json             ← 1034 test pairs        ← YOU ADD THIS
  tables.json          ← 200 DB schemas         ← YOU ADD THIS (optional but recommended)
```

## Step 2 — Install
```bash
pip install -r requirements.txt
```

## Step 3 — Train
```bash
# All models (recommended)
python train.py

# Fast only (Rule + RF, ~30 min)
python train.py --models rule rf

# With GPU (much faster for LSTM + T5)
python train.py --models lstm t5 --batch-lstm 128 --batch-t5 32
```

## Step 4 — Run App
```bash
streamlit run app.py
```

---

## Why Spider gives Rule < RF < LSTM < T5

| Model | Why it struggles | Expected Dev Exact |
|---|---|---|
| Rule-Based NLP | 200 DBs — unknown table names kill Jaccard | ~8–15% |
| Random Forest | TF-IDF can't generalise across DB schemas | ~20–35% |
| LSTM Seq2Seq | 7k pairs enough to learn SQL structure | ~15–25% exact / ~45–60% template |
| T5 Transformer | Pre-trained language + schema-aware prompt | ~65–75% |

---

## Project Structure
```
nl2sql_spider/
├── app.py                    ← Streamlit app
├── train.py                  ← Training script
├── requirements.txt
├── data/
│   ├── preprocess.py         ← Spider JSON loader + vocab
│   └── spider/               ← ADD YOUR FILES HERE
│       ├── train_spider.json
│       ├── dev.json
│       └── tables.json
├── models/
│   ├── rule_based.py
│   ├── random_forest_model.py
│   ├── lstm_model.py         ← BiLSTM encoder + attention decoder
│   └── t5_model.py           ← T5-small with schema-aware prompting
├── utils/
│   └── evaluate.py
└── trained_models/           ← auto-created after training
```

## T5 Schema-Aware Prompting
T5 receives table names in the prompt:
```
"translate to SQL | tables: singer, concert, singer_in_concert | question: How many singers?"
```
This is why T5 outperforms all others — it can generate correct table names
even for databases it has never seen.
