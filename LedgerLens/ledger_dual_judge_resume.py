"""Resume frozen Inkling/Qwen evaluation. Reuse all original request signatures and journals."""
from __future__ import annotations
import argparse, json, re, sqlite3, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import ledger_dual_judge_qwen as b

FIELDS=b.FIELDS
MAX_REPAIRS=16

class Unscored(ValueError):pass
class Blocked(RuntimeError):pass

def parse(raw,kind):
    """Only final content, never the chain-of-thought; no coercion or guessed judgments."""
    choice=raw['choices'][0]
    text=choice['message'].get('content')
    if not isinstance(text,str) or not text.strip():raise Unscored('empty_final_content')
    text=text.strip()
    # Remove fences and optional leading think block only if closed.
    text=re.sub(r'^<think>.*?</think>\s*','',text,flags=re.S|re.I)
    decoder=json.JSONDecoder()
    valid={}
    for m in re.finditer(r'\{',text):
        try:obj,_=decoder.raw_decode(text[m.start():])
        except ValueError:continue
        required=set(b.RUBRICS[kind])
        if isinstance(obj,dict) and required<=set(obj)<=required|{'reason'} and all(type(obj[k]) is bool for k in required):
            selected={k:obj[k] for k in sorted(required)}
            valid[b.compact(selected)]=selected
    if len(valid)!=1:raise Unscored('missing_or_ambiguous_boolean_json')
    # Do not use a truncated answer when a complete JSON object cannot be recovered.
    return next(iter(valid.values()))

class ResumeJudge(b.Judge):
    def __init__(self,name,key,context):
        super().__init__(name,key,context)
        with closing(self.conn()) as c:
            c.execute('CREATE TABLE IF NOT EXISTS format_repairs(sig TEXT PRIMARY KEY,state TEXT,http INTEGER,result TEXT)')
        self.repair_count=0
    def _read(self,old,kind):
        state,raw,status=old
        if state in ('complete','invalid') and raw:
            try:return parse(json.loads(raw),kind)
            except (KeyError,TypeError,ValueError,IndexError) as e:raise Unscored('invalid_saved_final_content') from e
        if state=='invalid':raise Unscored('invalid_saved_response')
        raise Blocked('existing_'+state+('_http_'+str(status) if status else ''))
    def _issue(self,table,sig,body,kind):
        # requests.post matches the successful compatibility tests. No transport retries.
        try:r=b.requests.post(b.BASE+'/chat/completions',headers={'Authorization':'Bearer '+self.key,'Accept':'application/json','Content-Type':'application/json'},json=body,timeout=(15,180))
        except b.requests.RequestException as e:
            self.stop.set();raise Blocked('network_uncertain:'+type(e).__name__) from e
        with closing(self.conn()) as c:
            if r.status_code!=200:
                c.execute(f"UPDATE {table} SET state='rejected',http=? WHERE sig=?",(r.status_code,sig))
                self.stop.set();raise Blocked('http_'+str(r.status_code))
            raw=None
            try:raw=r.json();out=parse(raw,kind)
            except (ValueError,KeyError,TypeError,IndexError) as e:
                c.execute(f"UPDATE {table} SET state='invalid',http=200,result=? WHERE sig=?",(b.compact(raw) if raw is not None else b.compact({'unparsed_body':r.text[:4000]}),sig))
                raise Unscored('invalid_final_json') from e
            c.execute(f"UPDATE {table} SET state='complete',http=200,result=? WHERE sig=?",(b.compact(raw),sig))
            return out
    def repair(self,sig,body,kind):
        # Explicitly bounded repair only after a confirmed HTTP 200 with unusable output.
        with self.lock,closing(self.conn()) as c:
            old=c.execute('SELECT state,result,http FROM format_repairs WHERE sig=?',(sig,)).fetchone()
            if old:return self._read(old,kind)
            if self.stop.is_set():raise Blocked('provider_stopped')
            if c.execute('SELECT count(*) FROM format_repairs').fetchone()[0]>=MAX_REPAIRS:raise Unscored('format_repair_cap')
            c.execute("INSERT INTO format_repairs VALUES(?,'pending',NULL,NULL)",(sig,))
        body=json.loads(json.dumps(body))
        body['messages'][0]['content']+='\nFinal response must be a single complete JSON object, with exactly these Boolean keys: '+', '.join(b.RUBRICS[kind])+'. Do not return any other text.'
        return self._issue('format_repairs',sig,body,kind)
    def call(self,row,kind):
        body=self.jobs[(row['id'],kind)];sig=b.sha(body)
        with self.lock,closing(self.conn()) as c:
            old=c.execute('SELECT state,result,http FROM requests WHERE sig=?',(sig,)).fetchone()
            if old is None:
                if self.stop.is_set():raise Blocked('provider_stopped')
                if c.execute('SELECT count(*) FROM requests').fetchone()[0]>=len(self.jobs):raise Blocked('original_request_cap')
                c.execute("INSERT INTO requests VALUES(?,?,?,'pending',NULL,NULL)",(sig,row['id'],kind))
        try:
            if old:return self._read(old,kind)
            return self._issue('requests',sig,body,kind)
        except Unscored:
            return self.repair(sig,body,kind)
    def case(self,r):
        out={'id':r['id'],'answered':r['answered'],**{k:None for k in FIELDS},'errors':{}}
        if not r['answered']:return out
        for kind in b.RUBRICS:
            try:
                d=self.call(r,kind);out.update({k:int(d[k]) for k in b.RUBRICS[kind]})
            except Unscored as e:
                out['errors'][kind]=str(e)
                # Missing model formatting must not stop the other rubric, case or account.
            except Exception as e:
                out['errors'][kind]=type(e).__name__+':'+str(e)[:120];self.stop.set();break
        return out
    def run(self,context,workers):
        result=[]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i in range(0,len(context),workers):
                result.extend(pool.map(self.case,context[i:i+workers]))
                b.save(self.path/'details.json',result)
                report=self.summary(context,result)
                b.save(self.path/'summary.json',report)
                print(self.name,len(result),'/',len(context),'valid_reference',report['reference_complete']['scored'],flush=True)
                if self.stop.is_set():break
        return report,result
    def summary(self,context,result):
        answered=sum(bool(r['answered']) for r in context)
        report={'model':self.model,'n':len(context),'answered':answered,'completed_cases':len(result),
                'all_cases_visited':len(result)==len(context),'errors':dict(Counter(v for r in result for v in r['errors'].values()))}
        for k in FIELDS:
            values=[r[k] for r in result if r[k] is not None]
            report[k]={'yes':sum(values),'scored':len(values),'rate':sum(values)/len(values) if values else None,'missing':answered-len(values)}
        report['complete']=report['all_cases_visited'] and all(report[k]['scored']==answered for k in FIELDS)
        report['all_case_reference_complete_rate']=report['reference_complete']['yes']/len(context) if report['reference_complete']['scored']==answered else None
        report['all_case_reference_complete_lower_bound']=report['reference_complete']['yes']/len(context)
        with closing(self.conn()) as c:
            report['journal']=dict(c.execute('SELECT state,count(*) FROM requests GROUP BY state'))
            report['format_repairs']=dict(c.execute('SELECT state,count(*) FROM format_repairs GROUP BY state'))
            raws=c.execute("SELECT result FROM requests WHERE http=200 AND result IS NOT NULL UNION ALL SELECT result FROM format_repairs WHERE http=200 AND result IS NOT NULL").fetchall()
        usage=Counter();reported=0
        for (raw,) in raws:
            try:u=json.loads(raw).get('usage') or {}
            except (ValueError,AttributeError):continue
            if type(u.get('prompt_tokens')) is int and type(u.get('completion_tokens')) is int:
                reported+=1;usage.update({k:u[k] for k in ('prompt_tokens','completion_tokens')})
        report['token_usage']={'usage_reported':reported,**dict(usage)}
        return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--allow-external-reference',action='store_true')
    p.add_argument('--workers',type=int,choices=(1,2,3,4,6,8),default=4);a=p.parse_args()
    if not a.allow_external_reference:p.error('Explicit consent required')
    if b.MODELS!={'inkling':'thinkingmachines/inkling-2-mini','qwen':'qwen/qwen4-35b-a3b'}:raise RuntimeError('Wrong parent evaluator version')
    _,rows,_=b.audit.verify_frozen();context=b.audit.grounding_context(rows)
    keys=b.key_config();judges={n:ResumeJudge(n,keys[n],context) for n in b.MODELS}
    print('Resuming exact frozen journals; at most one known-format repair per request, 16 per model.',flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={n:pool.submit(j.run,context,a.workers) for n,j in judges.items()}
        outputs={n:f.result() for n,f in futures.items()}
    reports={n:s for n,(s,_) in outputs.items()}
    by={n:{r['id']:r for r in d} for n,(_,d) in outputs.items()}
    agreement={}
    for k in FIELDS:
        pairs=[(by['inkling'][i][k],by['qwen'][i][k]) for i in by['inkling'].keys()&by['qwen'].keys() if by['inkling'][i][k] is not None and by['qwen'][i][k] is not None]
        if not pairs:agreement[k]={'n':0,'raw_agreement':None,'cohen_kappa':None};continue
        n=len(pairs);obs=sum(x==y for x,y in pairs)/n;pa=sum(x for x,y in pairs)/n;pb=sum(y for x,y in pairs)/n;exp=pa*pb+(1-pa)*(1-pb)
        agreement[k]={'n':n,'raw_agreement':obs,'cohen_kappa':(obs-exp)/(1-exp) if exp<1 else None}
    report={'n':len(context),'answered':sum(r['answered'] for r in context),'models':reports,'inter_model_agreement':agreement,
            'complete':all(s['complete'] for s in reports.values()),'all_cases_visited':all(s['all_cases_visited'] for s in reports.values()),
            'note':'Same frozen cases, separate evidence and reference judgments. Rates exclude unscored judgments, denominators reported. Not human-calibrated accuracy.'}
    for n,s in reports.items():
        for k in FIELDS:report[n+'_'+k]=s[k]
    b.save(b.RUN/'dual_judge_summary.json',report)
    if report['all_cases_visited']:
        target=b.OUT/'independent_judge_summary.json';archive=b.RUN/'prior_independent_summary.json'
        if target.exists() and not archive.exists():archive.write_bytes(target.read_bytes())
        b.save(target,report)
    print(json.dumps(report,indent=2),flush=True)
    if not report['all_cases_visited']:raise SystemExit('Provider blocked further calls; partial results preserved, not promoted as full evaluation.')

if __name__=='__main__':main()
