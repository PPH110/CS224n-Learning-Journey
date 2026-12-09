"""Jupyter display helpers for the embedding comparison experiments.

These functions render the figures and metric tables produced by
run_experiments.run_experiments inside embedding-experiments.ipynb.
"""

from pathlib import Path

from IPython.display import Image, Markdown, display

from run_experiments import PROJECT_DIR, load_examples, run_experiments


def show_static_results(report, output_dir=PROJECT_DIR):
    """Show the static-vector similarity heatmap and the nearest-neighbour table."""
    figure = Path(output_dir) / 'figures' / '01-static-word-similarity.png'
    display(Image(filename=str(figure), width=1100))
    words = ['good', 'actor', 'comedy']
    rows = ['| Model | `good` | `actor` | `comedy` |', '| --- | --- | --- | --- |']
    for model, neighbors in report['nearest_neighbors'].items():
        entries = [', '.join(neighbors[word]) for word in words]
        rows.append('| ' + ' | '.join([model, *entries]) + ' |')
    count = report['imdb_sample']['shared_evaluation_words']
    display(Markdown(f'**Top five neighbors** among {count:,} shared words.\n\n' + '\n'.join(rows)))


def show_bank_results(report, output_dir=PROJECT_DIR):
    """Show the bank sense heatmap and the within/cross-sense cosine table."""
    figure = Path(output_dir) / 'figures' / '02-bank-in-context.png'
    display(Image(filename=str(figure), width=1100))
    rows = ['| Model | Within sense | Across senses | Difference |', '| --- | ---: | ---: | ---: |']
    for model, scores in report['bank_cosines'].items():
        rows.append(f"| {model} | {scores['same']:.3f} | {scores['cross']:.3f} | {scores['gap']:+.3f} |")
    display(Markdown('\n'.join(rows)))


def show_retrieval_results(report, output_dir=PROJECT_DIR):
    """Show the search-ranking figure and the retrieval metrics table."""
    figure = Path(output_dir) / 'figures' / '03-search-rankings.png'
    display(Image(filename=str(figure), width=1100))
    rows = ['| Model | MRR@5 | Recall@5 | Hard negative wins | Static token coverage (query / passage) |',
            '| --- | ---: | ---: | ---: | ---: |']
    for model, scores in report['retrieval'].items():
        coverage = scores['token_coverage']
        seen = ('—' if coverage is None else
                f"{coverage['query_tokens']:.1%} / {coverage['passage_tokens']:.1%}")
        rows.append(f"| {model} | {scores['mrr_at_5']:.3f} | {scores['recall_at_5']:.3f} | "
                    f"{scores['hard_negative_wins']:.0%} | {seen} |")
    display(Markdown('\n'.join(rows)))


def show_query_examples(report):
    """Show the ranked top-3 passages for the first two queries."""
    examples = load_examples()
    passage_text = {item['id']: item['text'] for item in examples['passages']}
    for query in examples['queries'][:2]:
        rows = ['| Model | Rank 1 | Rank 2 | Rank 3 |', '| --- | --- | --- | --- |']
        for model, scores in report['retrieval'].items():
            entries = []
            for pid in scores['ranking_by_query'][query['id']][:3]:
                marker = '✓ ' if pid in query['relevant'] else ('⚠ ' if pid == query['hard_negative'] else '')
                entries.append(marker + passage_text[pid].replace('|', r'\|'))
            rows.append('| ' + ' | '.join([model, *entries]) + ' |')
        display(Markdown(f"**{query['text']}**\n\n" + '\n'.join(rows)))


if __name__ == '__main__':
    report = run_experiments()
    show_static_results(report)
    show_bank_results(report)
    show_retrieval_results(report)
    show_query_examples(report)
