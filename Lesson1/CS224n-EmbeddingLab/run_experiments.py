"""CS224N Week 1 embedding comparison experiments.

Runs three experiments that put classic word vectors side by side with modern
contextual and dense-retrieval embeddings:

  1. Static word vectors: one-hot, raw/log co-occurrence + TruncatedSVD,
     Word2Vec skip-gram with negative sampling, and pretrained GloVe, compared
     by nearest neighbours and pairwise cosine similarity on IMDb reviews.
  2. Polysemy: does the word "bank" (finance vs. river) keep one vector under
     a static lookup, while BERT gives it sense-dependent vectors?
  3. Passage retrieval: TF-IDF, mean-pooled static vectors, BGE-small and
     Qwen3-Embedding-0.6B ranked on 20 queries against 60 labelled passages.

Usage:
    python run_experiments.py [--output-dir DIR]

Writes three PNG figures into <output-dir>/figures and a full report into
<output-dir>/results.json. Model weights and the IMDb split are downloaded
and cached under .cache/assets on first run.
"""

import argparse
import gc
import json
import os
import re
import zlib
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from gensim import downloader as gensim_data
from gensim.models import KeyedVectors, Word2Vec
from huggingface_hub import hf_hub_download
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from transformers import AutoModel, AutoTokenizer


SEED = 224
DIMENSIONS = 200
WINDOW = 4
REVIEW_COUNT = 4000
MIN_COUNT = 5
UNKNOWN = '<unk>'
PROJECT_DIR = Path(__file__).resolve().parent
# Pin exact model revisions so the results are reproducible across machines.
MODELS = {
    'BERT': ('google-bert/bert-base-uncased', '86b5e0934494bd15c9632b12f734a8a67f723594'),
    'BGE': ('BAAI/bge-small-en-v1.5', '5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'),
    'Qwen3': ('Qwen/Qwen3-Embedding-0.6B', '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3'),
}
IMDB_REVISION = 'e6281661ce1c48d982bc483cf8a173c1bbeb5d31'
WORD_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")
HTML_BREAK = re.compile(r'<br\s*/?>', re.IGNORECASE)


def tokenize(text):
    """Lowercase text and split it into alphabetic word tokens (contractions kept)."""
    return WORD_PATTERN.findall(HTML_BREAK.sub(' ', text).lower())


def save_figure(fig, path):
    FigureCanvasAgg(fig)
    fig.savefig(path, dpi=160, bbox_inches='tight', facecolor='white')


def load_corpus(assets):
    """Sample IMDb reviews, build a min-count vocabulary, and tokenize them.

    Returns (vocab, word_to_id, corpus); out-of-vocabulary tokens become
    the shared <unk> symbol.
    """
    train_file = assets / 'imdb' / 'train-00000-of-00001.parquet'
    if not train_file.is_file():
        train_file = hf_hub_download(
            'stanfordnlp/imdb', 'plain_text/train-00000-of-00001.parquet',
            repo_type='dataset', revision=IMDB_REVISION,
        )
    reviews = pq.read_table(train_file, columns=['text'])['text'].to_pylist()
    sample_indices = np.sort(np.random.default_rng(SEED).choice(len(reviews), REVIEW_COUNT, replace=False))
    tokenized = [tokenize(reviews[i]) for i in sample_indices]
    frequencies = Counter(word for review in tokenized for word in review)
    vocab = sorted(word for word, count in frequencies.items() if count >= MIN_COUNT) + [UNKNOWN]
    word_to_id = {word: i for i, word in enumerate(vocab)}
    corpus = [[word if word in word_to_id else UNKNOWN for word in review] for review in tokenized]
    print(f'{len(corpus):,} reviews, {sum(map(len, corpus)):,} tokens, {len(vocab):,} vocabulary entries')
    return vocab, word_to_id, corpus


def svd_vectors(matrix):
    """Reduce a square co-occurrence matrix to DIMENSIONS columns with TruncatedSVD."""
    return TruncatedSVD(n_components=DIMENSIONS, n_iter=10, random_state=SEED).fit_transform(matrix)


def train_static_vectors(vocab, word_to_id, corpus):
    """Fit the four static baselines shared by the other experiments.

    Counts a symmetric windowed co-occurrence matrix, fits raw and log1p SVD,
    trains skip-gram with negative sampling, and loads pretrained GloVe.
    Returns a dict mapping model name -> (word index, matrix) plus the GloVe model.
    """
    encoded = np.concatenate([
        np.fromiter((word_to_id[word] for word in review), dtype=np.int32)
        for review in corpus
    ])
    doc_ids = np.repeat(np.arange(len(corpus), dtype=np.int32), [len(review) for review in corpus])
    shape = (len(vocab), len(vocab))
    counts = csr_matrix(shape, dtype=np.float32)
    # Build the symmetric windowed counts without a Python loop over tokens:
    # for each distance d, align the token stream with itself, keep only pairs
    # inside the same review, and add both directions at once.
    for distance in range(1, WINDOW + 1):
        same_review = doc_ids[:-distance] == doc_ids[distance:]
        left = encoded[:-distance][same_review]
        right = encoded[distance:][same_review]
        forward = csr_matrix((np.ones(len(left), dtype=np.float32), (left, right)), shape=shape)
        counts = counts + forward + forward.T

    log_counts = counts.copy()
    np.log1p(log_counts.data, out=log_counts.data)

    print("  Fitting the two SVD models...", flush=True)
    with threadpool_limits(limits=4, user_api="blas"):
        raw_vectors = svd_vectors(counts)
        log_vectors = svd_vectors(log_counts)
    print("  Training Word2Vec SGNS...", flush=True)
    model = Word2Vec(
        sentences=corpus, vector_size=DIMENSIONS, window=WINDOW, min_count=1,
        sg=1, negative=5, ns_exponent=0.75, sample=0, shrink_windows=False,
        seed=SEED, workers=1, epochs=5, hashfxn=lambda word: zlib.crc32(word.encode('utf-8')),
    )
    sgns = model.wv
    print("  Loading pretrained GloVe...", flush=True)
    glove_file = Path(os.environ.get(
        'GLOVE_FILE', str(Path(gensim_data.BASE_DIR) / 'glove-wiki-gigaword-200' / 'glove-wiki-gigaword-200.gz'),
    ))
    glove = (KeyedVectors.load_word2vec_format(glove_file) if glove_file.is_file()
             else gensim_data.load('glove-wiki-gigaword-200'))
    static = {
        'Raw counts + SVD': (word_to_id, raw_vectors),
        'Log counts + SVD': (word_to_id, log_vectors),
        'Word2Vec SGNS': (sgns.key_to_index, sgns.vectors),
        'GloVe (pretrained)': (glove.key_to_index, glove.vectors),
    }
    return static, glove


def select_words(index, vectors, selection):
    """Return L2-normalised rows for the requested words."""
    return normalize(vectors[[index[word] for word in selection]])


def analyze_static_vectors(static, output):
    """Plot pairwise cosine heatmaps and report nearest neighbours and pair cosines."""
    words = ['good', 'great', 'bad', 'terrible', 'actor', 'actress', 'director', 'screenplay',
             'comedy', 'drama', 'movie', 'film']
    shared_words = sorted(set.intersection(*(set(index) for index, _ in static.values())) - {UNKNOWN})
    assert all(word in shared_words for word in words)

    fig = Figure(figsize=(14, 8.7), layout='constrained')
    axes = fig.subplots(2, 3)
    panels = {'One-hot': np.eye(len(words))}
    for label, (index, vectors) in static.items():
        unit = select_words(index, vectors, words)
        panels[label] = unit @ unit.T
    for ax, (label, matrix) in zip(axes.flat, panels.items()):
        image = ax.imshow(matrix, vmin=-1, vmax=1, cmap='RdBu_r')
        ax.set(title=label, xticks=range(len(words)), yticks=range(len(words)), yticklabels=words)
        ax.set_xticklabels(words, rotation=50, ha='right')
    axes.flat[-1].axis('off')
    fig.suptitle('Which word pairs are close?', fontsize=19, fontweight='bold')
    fig.colorbar(image, ax=list(axes.flat[:5]), label='Cosine similarity', shrink=0.7)
    save_figure(fig, output / '01-static-word-similarity.png')

    focus = ['good', 'actor', 'comedy']
    neighbors = {}
    for label, (index, vectors) in static.items():
        candidates = select_words(index, vectors, shared_words)
        neighbors[label] = {}
        for word in focus:
            scores = candidates @ vectors[index[word]] / np.linalg.norm(vectors[index[word]])
            order = np.argsort(-scores, kind='stable')
            neighbors[label][word] = [shared_words[i] for i in order if shared_words[i] != word][:5]

    print(f'  Top five neighbors among {len(shared_words):,} shared words:')
    for label, items in neighbors.items():
        print(f'  {label}')
        for word, nearby in items.items():
            print(f'    {word}: {", ".join(nearby)}')

    pairs = [('good', 'great'), ('good', 'bad'), ('actor', 'actress'), ('actor', 'screenplay')]
    pair_cosines = {
        label: {f'{a}/{b}': float(matrix[words.index(a), words.index(b)]) for a, b in pairs}
        for label, matrix in panels.items()
    }
    return pair_cosines, neighbors, len(shared_words)


def load_encoder(name, assets, device):
    """Load a pinned tokenizer and encoder, preferring a locally cached checkpoint."""
    repo, revision = MODELS[name]
    local = assets / repo.rsplit('/', 1)[-1]
    source = local if (local / 'model.safetensors').is_file() else repo
    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    encoder = AutoModel.from_pretrained(source, revision=revision, use_safetensors=True)
    return tokenizer, encoder.to(device).eval()


def analyze_bank(bank_examples, glove, assets, device, output):
    """Compare static vs. contextual vectors for the word "bank" across two senses."""
    bank_examples = sorted(bank_examples, key=lambda item: item['sense'])
    bank_text = [item['text'] for item in bank_examples]
    bank_senses = np.array([item['sense'] for item in bank_examples])
    tokenizer, encoder = load_encoder('BERT', assets, device)
    encoded = tokenizer(bank_text, padding=True, truncation=True, max_length=128,
                        return_offsets_mapping=True, return_tensors='pt')
    offsets = encoded.pop('offset_mapping').numpy()
    with torch.inference_mode():
        states = encoder(**encoded.to(device)).last_hidden_state.cpu().numpy()

    bert_bank = []
    for text, spans, row in zip(bank_text, offsets, states):
        matches = list(re.finditer(r'\bbank\b', text))
        assert len(matches) == 1
        start, end = matches[0].span()
        # Average the BERT sub-token states that overlap the word "bank".
        relevant_tokens = (spans[:, 1] > start) & (spans[:, 0] < end)
        assert relevant_tokens.any()
        bert_bank.append(row[relevant_tokens].mean(axis=0))
    bert_bank = normalize(np.stack(bert_bank))
    glove_bank = normalize(np.repeat(glove['bank'][None, :], len(bank_text), axis=0))
    bank_matrices = {'GloVe (static)': np.clip(glove_bank @ glove_bank.T, -1, 1),
                     'BERT (contextual)': np.clip(bert_bank @ bert_bank.T, -1, 1)}
    del encoder, states

    upper = np.triu(np.ones((len(bank_text), len(bank_text)), dtype=bool), k=1)
    same_sense = bank_senses[:, None] == bank_senses[None, :]
    finance_count = int(np.sum(bank_senses == 'finance'))
    sense_scores = {}
    fig = Figure(figsize=(11, 5.1), layout='constrained')
    axes = fig.subplots(1, 2)
    for ax, (label, matrix) in zip(axes, bank_matrices.items()):
        within = float(matrix[upper & same_sense].mean())
        across = float(matrix[upper & ~same_sense].mean())
        sense_scores[label] = {'same': within, 'cross': across, 'gap': within - across}
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap='magma')
        midpoints = [(finance_count - 1) / 2, (finance_count + len(bank_text) - 1) / 2]
        ax.set(title=f'{label}\nSame minus cross sense = {within - across:+.3f}',
               xticks=midpoints, yticks=midpoints, xticklabels=['Finance', 'River'],
               yticklabels=['Finance', 'River'])
        ax.axhline(finance_count - 0.5, color='white', linewidth=0.8)
        ax.axvline(finance_count - 0.5, color='white', linewidth=0.8)
    fig.suptitle('One word in sixteen sentences', fontsize=19, fontweight='bold')
    fig.colorbar(image, ax=axes, label='Cosine similarity', shrink=0.85, extend='min')
    save_figure(fig, output / '02-bank-in-context.png')
    for label, scores in sense_scores.items():
        print(f"{label}: same {scores['same']:.3f} / cross {scores['cross']:.3f} / gap {scores['gap']:+.3f}")
    return sense_scores


def mean_embeddings(texts, index, vectors):
    """Map each text to the mean of its covered word vectors, plus token coverage."""
    rows = []
    token_count = hit_count = 0
    for text in texts:
        tokens = tokenize(text)
        ids = [index[token] for token in tokens if token in index]
        rows.append(vectors[ids].mean(axis=0) if ids else np.zeros(vectors.shape[1], dtype=vectors.dtype))
        token_count += len(tokens)
        hit_count += len(ids)
    return normalize(np.stack(rows)), hit_count / token_count


def encode_texts(texts, tokenizer, encoder, pooling, device):
    """Encode texts in batches and return L2-normalised pooled vectors."""
    batches = []
    for start in range(0, len(texts), 8):
        batch = tokenizer(texts[start:start + 8], padding=True, truncation=True,
                          max_length=128, return_tensors='pt').to(device)
        with torch.inference_mode():
            hidden = encoder(**batch).last_hidden_state
            if pooling == 'cls':
                # CLS pooling: take the first token state.
                pooled = hidden[:, 0]
            else:
                # Last-token pooling: take the final real token, ignoring padding.
                positions = torch.arange(hidden.shape[1], device=hidden.device)
                last = (batch['attention_mask'] * positions).argmax(dim=1)
                pooled = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
            batches.append(torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().numpy())
    return np.concatenate(batches, axis=0)


def evaluate_retrieval(queries, passages, static, assets, device):
    """Score every retriever, rank the passages per query, and compute metrics."""
    query_text = [item['text'] for item in queries]
    passage_text = [item['text'] for item in passages]
    passage_ids = [item['id'] for item in passages]
    query_ids = [item['id'] for item in queries]
    assert len(set(passage_ids)) == len(passage_ids) == 60
    assert len(set(query_ids)) == len(query_ids) == 20
    assert all(len(set(item['relevant'])) == 2 and item['hard_negative'] not in item['relevant']
               and set(item['relevant'] + [item['hard_negative']]).issubset(passage_ids) for item in queries)

    lexical = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False)
    passage_tfidf = lexical.fit_transform(passage_text)
    query_tfidf = lexical.transform(query_text)
    retrieval = {'TF-IDF': (query_tfidf @ passage_tfidf.T).toarray()}
    coverage = {}

    for label, (index, vectors) in static.items():
        query_vectors, query_coverage = mean_embeddings(query_text, index, vectors)
        passage_vectors, passage_coverage = mean_embeddings(passage_text, index, vectors)
        retrieval[label] = query_vectors @ passage_vectors.T
        coverage[label] = {'query_tokens': query_coverage, 'passage_tokens': passage_coverage}

    prompts = {
        'BGE': ('Represent this sentence for searching relevant passages: ', 'cls'),
        'Qwen3': ('Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:',
                  'last'),
    }
    for name, (prefix, pooling) in prompts.items():
        print(f'  Loading {name}...', flush=True)
        tokenizer, encoder = load_encoder(name, assets, device)
        query_vectors = encode_texts([prefix + text for text in query_text], tokenizer, encoder, pooling, device)
        passage_vectors = encode_texts(passage_text, tokenizer, encoder, pooling, device)
        retrieval[name] = query_vectors @ passage_vectors.T
        del encoder
        gc.collect()
        print(f'{name}: encoded {len(query_text)} queries and {len(passage_text)} passages')

    rankings = {}
    metrics = {}
    for label, scores in retrieval.items():
        assert scores.shape == (len(queries), len(passages)) and np.isfinite(scores).all()
        # Stable descending sort by score; ties break by passage id via lexsort.
        ranked = np.array(passage_ids)[np.lexsort((np.broadcast_to(passage_ids, scores.shape), -scores), axis=1)]
        rankings[label] = ranked
        reciprocal_ranks, recalls, negative_wins = [], [], []
        for query, ranked_ids in zip(queries, ranked):
            positions = {pid: i for i, pid in enumerate(ranked_ids, start=1)}
            relevant_ranks = [positions[pid] for pid in query['relevant']]
            first = min(relevant_ranks)
            reciprocal_ranks.append(1 / first if first <= 5 else 0)
            recalls.append(np.mean(np.array(relevant_ranks) <= 5))
            negative_wins.append(positions[query['hard_negative']] < first)
        metrics[label] = [float(np.mean(values)) for values in (reciprocal_ranks, recalls, negative_wins)]
    return {
        label: {'mrr_at_5': mrr, 'recall_at_5': recall, 'hard_negative_wins': negative,
                'token_coverage': coverage.get(label),
                'ranking_by_query': dict(zip(query_ids, rankings[label].tolist()))}
        for label, (mrr, recall, negative) in metrics.items()
    }


def plot_retrieval(retrieval_report, output):
    """Draw bar charts for MRR@5 / Recall@5 and for hard-negative wins."""
    metrics = {
        label: [scores['mrr_at_5'], scores['recall_at_5'], scores['hard_negative_wins']]
        for label, scores in retrieval_report.items()
    }
    fig = Figure(figsize=(11.5, 5.1), layout='constrained')
    axes = fig.subplots(1, 2)
    labels = list(metrics)
    values = np.array(list(metrics.values()))
    y = np.arange(len(labels))
    left, right = axes
    left.barh(y - 0.17, values[:, 0], height=0.3, color='#23629a', label='MRR@5')
    left.barh(y + 0.17, values[:, 1], height=0.3, color='#8cb9b6', label='Recall@5')
    fig.legend(*left.get_legend_handles_labels(), loc='outside lower center', ncols=2, frameon=False)
    left.set(title='Relevant pages in the top five', xlim=(0, 1.05), yticks=y, yticklabels=labels)
    right.barh(y, values[:, 2], height=0.45, color='#b9503f')
    right.set(title='Hard negative outranks all relevant pages', xlim=(0, 1.05), yticks=y, yticklabels=[])
    right.xaxis.set_major_formatter(lambda value, tick: f'{value:.0%}')
    for ax in axes:
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis='x', alpha=0.2)
    fig.suptitle('A small search benchmark', fontsize=19, fontweight='bold')
    save_figure(fig, output / '03-search-rankings.png')


def print_retrieval(retrieval_report, queries, passages):
    """Print the metrics table and the top three results for the first query."""
    print(f'{"Model":<22} {"MRR@5":>7} {"Recall@5":>9} {"Hard negative wins":>20}')
    for label, scores in retrieval_report.items():
        print(f"{label:<22} {scores['mrr_at_5']:>7.3f} {scores['recall_at_5']:>9.3f} "
              f"{scores['hard_negative_wins']:>20.0%}")

    passage_by_id = {item['id']: item['text'] for item in passages}
    query = queries[0]
    print(f"\nTop three results for: {query['text']}")
    for label, scores in retrieval_report.items():
        print(f'  {label}')
        for rank, pid in enumerate(scores['ranking_by_query'][query['id']][:3], start=1):
            marker = '[relevant] ' if pid in query['relevant'] else ''
            if pid == query['hard_negative']:
                marker = '[hard negative] '
            print(f'    {rank}. {marker}{passage_by_id[pid]}')


def load_examples():
    """Read the hand-labelled queries, passages, and bank sentences from examples.json."""
    return json.loads((PROJECT_DIR / 'examples.json').read_text(encoding='utf-8'))


def run_experiments(output_dir=PROJECT_DIR):
    """Run the three experiments, write their figures and scores, and return the report."""
    output_dir = Path(output_dir).resolve()
    figures = output_dir / 'figures'
    figures.mkdir(parents=True, exist_ok=True)

    assets = Path(os.environ.get('EMBEDDING_ASSET_DIR', PROJECT_DIR / '.cache' / 'assets'))
    data = load_examples()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    print(f'Inference device: {device}', flush=True)
    print(', '.join(f'{package} {version(package)}' for package in (
        'numpy', 'scipy', 'scikit-learn', 'gensim', 'torch', 'transformers', 'pyarrow'
    )), flush=True)

    with rc_context({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False}):
        print('\n[1/3] Static word vectors', flush=True)
        vocab, word_to_id, corpus = load_corpus(assets)
        static, glove = train_static_vectors(vocab, word_to_id, corpus)
        del corpus
        word_pairs, neighbors, shared_count = analyze_static_vectors(static, figures)

        print('\n[2/3] Contextual bank vectors', flush=True)
        sense_scores = analyze_bank(data['bank_sentences'], glove, assets, device, figures)

        print('\n[3/3] Passage retrieval', flush=True)
        queries, passages = data['queries'], data['passages']
        retrieval_report = evaluate_retrieval(queries, passages, static, assets, device)
        plot_retrieval(retrieval_report, figures)
        print_retrieval(retrieval_report, queries, passages)

    report = {
        'imdb_sample': {'reviews': REVIEW_COUNT, 'seed': SEED, 'vocab_size': len(vocab),
                        'shared_evaluation_words': shared_count},
        'word_pair_cosines': word_pairs,
        'nearest_neighbors': neighbors,
        'bank_cosines': sense_scores,
        'retrieval': retrieval_report,
    }
    with (output_dir / 'results.json').open('w', encoding='utf-8', newline='\n') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print('\nSaved results.json and three PNGs in figures/.', flush=True)
    return report


def main():
    """CLI entry point: run the experiments and write outputs to --output-dir."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=PROJECT_DIR,
                        help='Directory for figures/ and results.json (default: project directory)')
    output_dir = parser.parse_args().output_dir.resolve()
    run_experiments(output_dir)
    print(f'Output directory: {output_dir}', flush=True)


if __name__ == '__main__':
    main()
