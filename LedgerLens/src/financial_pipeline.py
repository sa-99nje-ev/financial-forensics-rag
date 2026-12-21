"""Rank passages before spending the model's context budget."""
from .hybrid import rank
from .financial_pot import answer_with_context, fail


def select(question, documents, chunks, encoder, store, reranker,
           depth=20, max_passages=8, max_chars=15000):
    candidates = rank(question, documents, encoder, store, depth=depth, kind='financial')
    scores = reranker.rank(question, candidates, chunks, depth=len(chunks), passage_level=True)
    by_id = {p['chunk_id']: p for p in chunks}
    selected, omitted = [], []
    for key, score in scores:
        p = by_id[key]
        if len(selected) >= max_passages or len(p['text']) > max_chars:
            omitted.append(key)
            continue
        selected.append(dict(p, score=score))
        max_chars -= len(p['text'])
    return selected, omitted


def context(parts):
    return [dict(passage_id=p['chunk_id'], text=p['text']) for p in parts]


def answer(question, documents, chunks, encoder, store, reranker, provider,
           depth=20, max_passages=8, max_chars=15000, diagnostics_path=None):
    if not question.strip():
        return fail('MISSING_QUESTION')
    parts, omitted = select(question, documents, chunks, encoder, store, reranker,
                            depth, max_passages, max_chars)
    result = answer_with_context(question, context(parts), provider, diagnostics_path)
    result.update(context_passage_ids=[p['chunk_id'] for p in parts], omitted_passage_ids=omitted)
    return result
