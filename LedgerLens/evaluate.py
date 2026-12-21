"""Deterministic held-out retrieval evaluation. Optional hosted inference is separate."""
import argparse
from contextlib import closing
import json
import math
import time
from pathlib import Path
from src.evidence import Evidence

def evaluate(engine,dataset,split='test',limit=8,max_questions=None):
    start=time.perf_counter(); rows=[]
    with closing(engine.connect()) as c:
        sql='SELECT id,scope,question,gold FROM questions WHERE dataset=? AND split=? AND eligible=1 ORDER BY id'
        for r in c.execute(sql,(dataset,split)):
            if max_questions is not None and len(rows)>=max_questions:break
            gold=set(json.loads(r['gold']))
            if not gold:continue
            ranking=[p['passage_id'] for p in engine.search(r['question'],dataset,r['scope'],limit)]
            hits=[int(k in gold) for k in ranking]
            dcg=sum(v/math.log2(i+2) for i,v in enumerate(hits))
            ideal=sum(1/math.log2(i+2) for i in range(min(limit,len(gold))))
            rows.append({'id':r['id'],'recall':sum(hits)/len(gold),'mrr':next((1/(i+1) for i,v in enumerate(hits) if v),0),'ndcg':dcg/ideal,'all_gold':sum(hits)==len(gold)})
    n=len(rows)
    return {'dataset':dataset,'split':split,'scope':'company or report supplied by benchmark','count':n,'k':limit,'retrieval':'hybrid' if engine.dense else 'sqlite_fts5_bm25','known_gold_recall':sum(r['recall'] for r in rows)/n,'mrr_known_gold':sum(r['mrr'] for r in rows)/n,'ndcg_known_gold':sum(r['ndcg'] for r in rows)/n,'all_gold_rate':sum(r['all_gold'] for r in rows)/n,'seconds':time.perf_counter()-start,'rows':rows}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',choices=['finrank','finqa','both'],default='both');p.add_argument('--split',default='test',choices=['test','dev','train']);p.add_argument('--limit',type=int,default=8);p.add_argument('--max-questions',type=int);p.add_argument('--hybrid',action='store_true');args=p.parse_args()
    if not 1<=args.limit<=20 or args.max_questions is not None and args.max_questions<1:p.error('Invalid limits')
    if args.hybrid:
        from src.dense import Dense
        from src.reranking import Reranker
        e=Evidence(dense=Dense(),reranker=Reranker())
    else:e=Evidence()
    reports=[evaluate(e,d,args.split,args.limit,args.max_questions) for d in (['finrank','finqa'] if args.dataset=='both' else [args.dataset])]
    path=Path('results');path.mkdir(exist_ok=True)
    dest=path/f'retrieval_{args.dataset}_{args.split}_{"hybrid" if args.hybrid else "lexical"}.json'
    dest.write_text(json.dumps(reports,indent=2))
    print(json.dumps([{k:v for k,v in r.items() if k!='rows'} for r in reports],indent=2))
