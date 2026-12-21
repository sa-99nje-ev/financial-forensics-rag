"""Paid/hosted evaluation against real FinQA test answers, with explicit request cap."""
import argparse
import json
import os
import re
from decimal import Decimal,InvalidOperation
from contextlib import closing
from pathlib import Path
from src.config import configure
from src.evidence import Evidence
from src.financial_pot import answer_with_context
from src.hosted_provider import provider

NUM=re.compile(r'^\s*([-+]?(?:\d[\d,]*)(?:\.\d+)?)\s*(%)?\s*$')
def parse_reference(text):
    m=NUM.fullmatch(str(text))
    if not m:return None
    return Decimal(m[1].replace(',','')),bool(m[2])

def checked_match(result,ref):
    if result.get('status')!='calculation_checked':return False
    actual=re.match(r'^([-+]?\d+(?:\.\d+)?)\s+(.+)$',result.get('answer',''))
    if not actual:return False
    expected,percent=ref
    unit=actual[2]; value=Decimal(actual[1])
    if percent and unit!='%':return False
    if not percent and unit=='%': return False
    return abs(value-expected)<=max(Decimal('0.01'),abs(expected)*Decimal('0.0001'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--max-requests',type=int,required=True);p.add_argument('--allow-external-data',action='store_true');args=p.parse_args()
    configure()
    if not args.allow_external_data or os.getenv('ALLOW_EXTERNAL_DATA')!='yes' or args.max_requests<1:p.error('Explicit consent and a positive request cap are required')
    e=Evidence(); model=provider(); rows=[]
    with closing(e.connect()) as c:
        for q in c.execute("SELECT * FROM questions WHERE dataset='finqa' AND split='test' AND eligible=1 ORDER BY id"):
            ref=parse_reference(q['answer'])
            if ref is None:continue
            parts=e.search(q['question'],'finqa',q['scope'])
            result=answer_with_context(q['question'],[{k:x[k] for k in ('passage_id','text')} for x in parts],model)
            gold=set(json.loads(q['gold']))
            cited={x['passage_id'] for x in result.get('citations',[])}
            rows.append({'id':q['id'],'reference':q['answer'],'answer':result.get('answer'),'status':result['status'],'reason':result.get('reason'),'numeric_match':checked_match(result,ref),'known_gold_citation_recall':len(gold&cited)/len(gold)})
            print(rows[-1],flush=True)
            if len(rows)>=args.max_requests:break
    report={'cases':len(rows),'numeric_match_rate':sum(r['numeric_match'] for r in rows)/len(rows) if rows else None,'checked_answer_rate':sum(r['status']=='calculation_checked' for r in rows)/len(rows) if rows else None,'note':'Subset of plain numeric/percent references; tolerance on displayed numeric value only, not official FinQA execution accuracy or semantic faithfulness. Abstentions and provider failures count as incorrect.','rows':rows}
    Path('results').mkdir(exist_ok=True)
    Path('results/hosted_finqa.json').write_text(json.dumps(report,indent=2))
