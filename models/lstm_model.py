"""
LSTM Seq2Seq for Spider NL2SQL — PyTorch version
BiLSTM Encoder + Bahdanau Attention + LSTM Decoder

Uses PyTorch (not TensorFlow) so it works with GPU on Windows (RTX 4060).
TensorFlow >= 2.11 does NOT support GPU on native Windows.

Install CUDA PyTorch:
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

Training time estimate on RTX 4060:
  ~15-25 min for 20 epochs on 7000 Spider samples
"""
import os, json, pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence


# ── Attention ──────────────────────────────────────────────────────
class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W1 = nn.Linear(hidden_dim, hidden_dim)
        self.W2 = nn.Linear(hidden_dim, hidden_dim)
        self.V  = nn.Linear(hidden_dim, 1)

    def forward(self, query, keys):
        # query: (B, hidden)  keys: (B, src_len, hidden)
        q  = self.W1(query).unsqueeze(1)          # (B,1,H)
        k  = self.W2(keys)                         # (B,S,H)
        e  = self.V(torch.tanh(q + k)).squeeze(-1) # (B,S)
        a  = F.softmax(e, dim=-1)                  # (B,S)
        c  = torch.bmm(a.unsqueeze(1), keys).squeeze(1)  # (B,H)
        return c, a


# ── Encoder ────────────────────────────────────────────────────────
class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim, dropout=0.3):
        super().__init__()
        self.emb     = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.bilstm  = nn.LSTM(emb_dim, hidden_dim, batch_first=True,
                               bidirectional=True,
                               dropout=dropout if dropout > 0 else 0,
                               num_layers=2)
        self.fc_h    = nn.Linear(hidden_dim * 2, hidden_dim)
        self.fc_c    = nn.Linear(hidden_dim * 2, hidden_dim)
        self.drop    = nn.Dropout(dropout)

    def forward(self, src):
        # src: (B, src_len)
        emb = self.drop(self.emb(src))                  # (B,S,E)
        out, (h, c) = self.bilstm(emb)                  # out:(B,S,2H)
        # merge top layer bidirectional states (indices -2 and -1)
        h = torch.tanh(self.fc_h(torch.cat([h[-2], h[-1]], dim=1)))  # (B,H)
        c = torch.tanh(self.fc_c(torch.cat([c[-2], c[-1]], dim=1)))  # (B,H)
        return out, h, c   # out still (B,S,2H) — attention over full enc


# ── Decoder ────────────────────────────────────────────────────────
class Decoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden_dim, enc_hidden_dim, dropout=0.3):
        super().__init__()
        self.emb     = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.attn    = BahdanauAttention(hidden_dim)
        self.lstm    = nn.LSTMCell(emb_dim + hidden_dim, hidden_dim)
        self.fc_out  = nn.Linear(hidden_dim * 2 + emb_dim, vocab_size)
        self.drop    = nn.Dropout(dropout)

        # project enc_out (2H) to dec hidden_dim for attention
        self.enc_proj = nn.Linear(enc_hidden_dim, hidden_dim)

    def forward_step(self, tgt_token, h, c, enc_out):
        """One decoder step.
        tgt_token: (B,)   h,c: (B,H)   enc_out: (B,S,2H)
        """
        emb        = self.drop(self.emb(tgt_token))         # (B,E)
        enc_proj   = self.enc_proj(enc_out)                  # (B,S,H)
        ctx_enc, _ = self.attn(h, enc_proj)                  # (B,H)
        lstm_in    = torch.cat([emb, ctx_enc], dim=1)        # (B, E+H)

        h, c       = self.lstm(lstm_in, (h, c))              # (B,H)

        # final prediction
        pred = self.fc_out(torch.cat([h, ctx_enc, emb], dim=1))  # (B,V)
        return pred, h, c


# ── Seq2Seq wrapper ────────────────────────────────────────────────
class Seq2SeqModel(nn.Module):
    def __init__(self, enc, dec):
        super().__init__()
        self.encoder = enc
        self.decoder = dec

    def forward(self, src, tgt, teacher_forcing=0.5):
        """
        src: (B, src_len)  tgt: (B, tgt_len)
        Returns logits: (B, tgt_len-1, vocab_size)
        """
        B, T       = tgt.shape
        vocab_size = self.decoder.fc_out.out_features
        enc_out, h, c = self.encoder(src)

        outputs    = []
        dec_input  = tgt[:, 0]    # <SOS>

        for t in range(1, T):
            pred, h, c = self.decoder.forward_step(dec_input, h, c, enc_out)
            outputs.append(pred.unsqueeze(1))

            # Teacher forcing
            use_tf    = torch.rand(1).item() < teacher_forcing
            dec_input = tgt[:, t] if use_tf else pred.argmax(dim=-1)

        return torch.cat(outputs, dim=1)   # (B, T-1, V)


# ── Dataset ────────────────────────────────────────────────────────
class SpiderDataset(Dataset):
    def __init__(self, nl_list, sql_list, db_ids,
                 nl_vocab, sql_vocab,
                 max_nl_len, max_sql_len,
                 augment_fn):
        self.data = []
        for nl, sql, db_id in zip(nl_list, sql_list, db_ids):
            aug_nl = augment_fn(nl, db_id)
            enc_ids = ([nl_vocab.SOS]
                       + [nl_vocab.word2idx.get(t, nl_vocab.UNK)
                          for t in aug_nl.lower().split()]
                       + [nl_vocab.EOS])[:max_nl_len]
            dec_ids = ([sql_vocab.SOS]
                       + [sql_vocab.word2idx.get(t, sql_vocab.UNK)
                          for t in sql.split()]
                       + [sql_vocab.EOS])[:max_sql_len]
            self.data.append((
                torch.tensor(enc_ids, dtype=torch.long),
                torch.tensor(dec_ids, dtype=torch.long),
            ))

    def __len__(self):   return len(self.data)
    def __getitem__(self, i): return self.data[i]


def collate_fn(batch):
    srcs, tgts = zip(*batch)
    src_pad = nn.utils.rnn.pad_sequence(srcs, batch_first=True, padding_value=0)
    tgt_pad = nn.utils.rnn.pad_sequence(tgts, batch_first=True, padding_value=0)
    return src_pad, tgt_pad


# ── Main class ─────────────────────────────────────────────────────
class LSTMSeq2Seq:
    def __init__(self, embedding_dim=256, hidden_dim=512,
                 max_nl_len=80, max_sql_len=150):
        self.embedding_dim   = embedding_dim
        self.hidden_dim      = hidden_dim
        self.max_nl_len      = max_nl_len
        self.max_sql_len     = max_sql_len
        self.seq2seq         = None
        self.nl_vocab        = None
        self.sql_vocab       = None
        self.is_trained      = False
        self._train_nl       = []
        self._train_sql      = []
        self._train_db_ids   = []
        self._train_vectors  = None
        self._fallback_tfidf = None
        self.schema          = {}
        self.history         = {'loss': [], 'val_loss': [], 'val_accuracy': []}

        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[LSTM] Using device: {self.device}")

    def set_schema(self, schema: dict):
        self.schema = schema or {}

    def _schema_prefix(self, db_id: str) -> str:
        if not db_id or db_id not in self.schema:
            return ''
        info   = self.schema[db_id]
        tables = info.get('tables', [])[:6]
        cols   = []
        for t in tables:
            cols.extend(info.get('columns', {}).get(t, [])[:2])
        parts = []
        if tables: parts.append('tables ' + ' '.join(tables))
        if cols:   parts.append('columns ' + ' '.join(cols))
        return ' '.join(parts)

    def _augment_nl(self, nl: str, db_id: str = '') -> str:
        prefix = self._schema_prefix(db_id)
        return f"{prefix} | {nl}" if prefix else nl

    def _build_model(self, nl_vocab_size, sql_vocab_size):
        enc = Encoder(nl_vocab_size,   self.embedding_dim,
                      self.hidden_dim, dropout=0.3)
        dec = Decoder(sql_vocab_size,  self.embedding_dim,
                      self.hidden_dim, self.hidden_dim * 2, dropout=0.3)
        self.seq2seq = Seq2SeqModel(enc, dec).to(self.device)
        n = sum(p.numel() for p in self.seq2seq.parameters())
        print(f"[LSTM] Model built | NL: {nl_vocab_size} | "
              f"SQL: {sql_vocab_size} | params: {n:,} | device: {self.device}")

    def _build_fallback(self, nl_list, sql_list, db_ids):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._train_nl     = list(nl_list)
        self._train_sql    = list(sql_list)
        self._train_db_ids = list(db_ids)
        aug = [self._augment_nl(nl, db) for nl, db in zip(nl_list, db_ids)]
        self._fallback_tfidf = TfidfVectorizer(ngram_range=(1,2), min_df=1)
        self._train_vectors  = self._fallback_tfidf.fit_transform(aug)

    def _fallback_predict(self, nl, db_id=''):
        if not self._train_sql:
            return "SELECT * FROM unknown;"
        try:
            from sklearn.metrics.pairwise import cosine_similarity
            aug  = self._augment_nl(nl, db_id)
            x    = self._fallback_tfidf.transform([aug])
            sims = cosine_similarity(x, self._train_vectors)[0]
            return self._train_sql[int(np.argmax(sims))]
        except Exception:
            return self._train_sql[0]

    # ── Training ───────────────────────────────────────────────────
    def train(self, nl_list, sql_list, nl_vocab, sql_vocab,
              epochs=20, batch_size=64, validation_split=0.1, db_ids=None):
        self.nl_vocab  = nl_vocab
        self.sql_vocab = sql_vocab
        db_ids = list(db_ids) if db_ids is not None else [''] * len(nl_list)

        self._build_model(nl_vocab.n_words, sql_vocab.n_words)
        self._build_fallback(nl_list, sql_list, db_ids)

        # Split train / val
        n_val   = max(1, int(len(nl_list) * validation_split))
        n_train = len(nl_list) - n_val
        indices = list(range(len(nl_list)))
        import random; random.shuffle(indices)
        tr_idx  = indices[:n_train]
        va_idx  = indices[n_train:]

        def make_ds(idx):
            return SpiderDataset(
                [nl_list[i] for i in idx],
                [sql_list[i] for i in idx],
                [db_ids[i]   for i in idx],
                nl_vocab, sql_vocab,
                self.max_nl_len, self.max_sql_len,
                self._augment_nl)

        train_loader = DataLoader(make_ds(tr_idx), batch_size=batch_size,
                                  shuffle=True,  collate_fn=collate_fn,
                                  num_workers=0)
        val_loader   = DataLoader(make_ds(va_idx), batch_size=batch_size,
                                  shuffle=False, collate_fn=collate_fn,
                                  num_workers=0)

        optimizer = torch.optim.Adam(self.seq2seq.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=2, min_lr=1e-5)
        criterion = nn.CrossEntropyLoss(ignore_index=0)

        best_val  = float('inf')
        best_sd   = None
        patience_count = 0

        for epoch in range(epochs):
            # ── train ──
            self.seq2seq.train()
            total_loss = 0.0
            for src, tgt in train_loader:
                src, tgt = src.to(self.device), tgt.to(self.device)
                optimizer.zero_grad()
                logits = self.seq2seq(src, tgt, teacher_forcing=0.5)
                # logits: (B, T-1, V)   tgt[:,1:]: (B, T-1)
                T_out = min(logits.size(1), tgt.size(1)-1)
                loss  = criterion(logits[:, :T_out].reshape(-1, logits.size(-1)),
                                  tgt[:, 1:T_out+1].reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.seq2seq.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()

            avg_train = total_loss / len(train_loader)

            # ── validate ──
            self.seq2seq.eval()
            val_loss  = 0.0
            correct   = 0
            total_tok = 0
            with torch.no_grad():
                for src, tgt in val_loader:
                    src, tgt = src.to(self.device), tgt.to(self.device)
                    logits   = self.seq2seq(src, tgt, teacher_forcing=0.0)
                    T_out    = min(logits.size(1), tgt.size(1)-1)
                    loss     = criterion(logits[:,:T_out].reshape(-1, logits.size(-1)),
                                         tgt[:,1:T_out+1].reshape(-1))
                    val_loss += loss.item()
                    preds    = logits[:,:T_out].argmax(-1)       # (B,T)
                    gold     = tgt[:,1:T_out+1]
                    mask     = gold != 0
                    correct  += (preds == gold)[mask].sum().item()
                    total_tok+= mask.sum().item()

            avg_val = val_loss / len(val_loader)
            val_acc = correct / total_tok if total_tok else 0.0

            self.history['loss'].append(avg_train)
            self.history['val_loss'].append(avg_val)
            self.history['val_accuracy'].append(val_acc)

            print(f"Epoch {epoch+1}/{epochs} | "
                  f"Train: {avg_train:.4f} | Val: {avg_val:.4f} | "
                  f"Acc: {val_acc:.4f}")

            scheduler.step(avg_val)

            if avg_val < best_val:
                best_val = avg_val
                best_sd  = {k: v.cpu().clone()
                            for k, v in self.seq2seq.state_dict().items()}
                patience_count = 0
            else:
                patience_count += 1
                if patience_count >= 4:
                    print("[LSTM] Early stopping.")
                    break

        if best_sd:
            self.seq2seq.load_state_dict(best_sd)

        self.is_trained = True
        print(f"[LSTM] Best val_loss: {best_val:.4f}")

        # Return a simple namespace so train.py can call .history
        class H:
            pass
        h = H(); h.history = self.history
        return h

    # ── Inference ──────────────────────────────────────────────────
    def predict(self, nl_query: str, db_id: str = '') -> str:
        if not self.is_trained or self.seq2seq is None:
            return self._fallback_predict(nl_query, db_id)

        self.seq2seq.eval()
        aug_nl  = self._augment_nl(nl_query, db_id)
        enc_ids = ([self.nl_vocab.SOS]
                   + [self.nl_vocab.word2idx.get(t, self.nl_vocab.UNK)
                      for t in aug_nl.lower().split()]
                   + [self.nl_vocab.EOS])[:self.max_nl_len]
        src = torch.tensor([enc_ids], dtype=torch.long).to(self.device)

        try:
            with torch.no_grad():
                enc_out, h, c = self.seq2seq.encoder(src)
                dec_input = torch.tensor([self.sql_vocab.SOS],
                                         dtype=torch.long).to(self.device)
                tokens    = []
                SPECIAL   = {self.sql_vocab.PAD, self.sql_vocab.SOS,
                             self.sql_vocab.EOS, self.sql_vocab.UNK}

                for _ in range(self.max_sql_len):
                    pred, h, c = self.seq2seq.decoder.forward_step(
                        dec_input, h, c, enc_out)
                    tok = int(pred.argmax(-1).item())
                    if tok in (self.sql_vocab.EOS, self.sql_vocab.PAD):
                        break
                    if tok not in SPECIAL:
                        word = self.sql_vocab.idx2word.get(tok, '')
                        if word:
                            tokens.append(word)
                    dec_input = torch.tensor([tok], dtype=torch.long).to(self.device)

            if len(tokens) >= 3:
                return ' '.join(tokens)
        except Exception:
            pass

        return self._fallback_predict(nl_query, db_id)

    def predict_batch(self, nl_queries, db_ids=None):
        db_ids = db_ids or [''] * len(nl_queries)
        return [self.predict(nl, db) for nl, db in zip(nl_queries, db_ids)]

    # ── Save / Load ────────────────────────────────────────────────
    def save(self, save_dir: str):
        os.makedirs(save_dir, exist_ok=True)
        torch.save(self.seq2seq.state_dict(),
                   os.path.join(save_dir, 'lstm_weights.pt'))
        json.dump({'embedding_dim': self.embedding_dim,
                   'hidden_dim':    self.hidden_dim,
                   'max_nl_len':    self.max_nl_len,
                   'max_sql_len':   self.max_sql_len,
                   'history':       self.history},
                  open(os.path.join(save_dir, 'lstm_meta.json'), 'w'), indent=2)
        self.nl_vocab.save(os.path.join(save_dir, 'nl_vocab.pkl'))
        self.sql_vocab.save(os.path.join(save_dir, 'sql_vocab.pkl'))
        pickle.dump({'train_nl':       self._train_nl,
                     'train_sql':      self._train_sql,
                     'train_db_ids':   self._train_db_ids,
                     'train_vectors':  self._train_vectors,
                     'fallback_tfidf': self._fallback_tfidf,
                     'schema':         self.schema},
                    open(os.path.join(save_dir, 'fallback.pkl'), 'wb'))
        print(f"[LSTM] Saved to {save_dir}")

    def load(self, save_dir, nl_vocab, sql_vocab):
        meta = json.load(open(os.path.join(save_dir, 'lstm_meta.json')))
        self.embedding_dim = meta['embedding_dim']
        self.hidden_dim    = meta['hidden_dim']
        self.max_nl_len    = meta['max_nl_len']
        self.max_sql_len   = meta['max_sql_len']
        self.history       = meta.get('history', {})
        self.nl_vocab      = nl_vocab
        self.sql_vocab     = sql_vocab
        self._build_model(nl_vocab.n_words, sql_vocab.n_words)

        pt_path = os.path.join(save_dir, 'lstm_weights.pt')
        self.seq2seq.load_state_dict(
            torch.load(pt_path, map_location=self.device))

        fb = os.path.join(save_dir, 'fallback.pkl')
        if os.path.exists(fb):
            d = pickle.load(open(fb, 'rb'))
            self._train_nl       = d['train_nl']
            self._train_sql      = d['train_sql']
            self._train_db_ids   = d.get('train_db_ids', [])
            self._train_vectors  = d['train_vectors']
            self._fallback_tfidf = d.get('fallback_tfidf')
            self.schema          = d.get('schema', {})

        self.is_trained = True
        print(f"[LSTM] Loaded from {save_dir} | device: {self.device}")
        return self