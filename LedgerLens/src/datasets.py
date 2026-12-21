"""Download immutable upstream releases and build a searchable source database."""
import hashlib
import json
import re
import sqlite3
import urllib.request
from pathlib import Path
from .finrank import load_finrank

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
DB = ROOT / 'data/evidence.sqlite'
RELEASES = {
    'finrank': ('datanxt/FinRank', '916dc27e77b90e294ea1b3a2cc5b0abcf07392d1',
                ['FinRank.jsonl', 'baselines/splits.json', 'LICENSE']),
    'finqa': ('czyssrs/FinQA', '0f16e2867befa6840783e58be38c9efb9229d742',
              ['dataset/train.json','dataset/dev.json','dataset/test.json','LICENSE'])
}


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def fetch(raw=RAW):
    for name,(repo,rev,files) in RELEASES.items():
        for f in files:
            target=raw/name/(Path(f).name if name=='finqa' else f)
            if target.is_file():
                continue
            target.parent.mkdir(parents=True,exist_ok=True)
            temp=target.with_suffix(target.suffix+'.partial')
            url=f'https://raw.githubusercontent.com/{repo}/{rev}/{f}'
            print('Downloading',url,flush=True)
            with urllib.request.urlopen(url,timeout=120) as response,temp.open('wb') as out:
                while block:=response.read(1024*1024):
                    out.write(block)
            temp.replace(target)


def build(raw=RAW, db=DB):
    db.parent.mkdir(parents=True,exist_ok=True)
    temp=db.with_suffix('.building')
    if temp.exists(): temp.unlink()
    records,passages,aliases,test,audit=load_finrank(raw/'finrank')
    splits=json.loads((raw/'finrank/baselines/splits.json').read_text())['random']
    split_by={rid:s for s,ids in splits.items() for rid in ids}
    filtered={r['id'] for r in test}
    with sqlite3.connect(temp) as c:
        c.executescript("""
        CREATE TABLE evidence(id TEXT PRIMARY KEY,dataset TEXT,scope TEXT,source TEXT,text TEXT,scope_key TEXT);
        CREATE INDEX evidence_scope ON evidence(dataset,scope);
        CREATE VIRTUAL TABLE search USING fts5(scope_key,text,content='evidence',content_rowid='rowid');
        CREATE TABLE questions(id TEXT PRIMARY KEY,dataset TEXT,scope TEXT,split TEXT,question TEXT,answer TEXT,gold TEXT,eligible INTEGER);
        CREATE INDEX question_scope ON questions(dataset,scope,split);
        """)
        def put(id,dataset,scope,source,text):
            if text.strip():
                c.execute('INSERT OR IGNORE INTO evidence VALUES(?,?,?,?,?,?)',(id,dataset,scope,json.dumps(source,ensure_ascii=False),text,digest(dataset+'\0'+scope)))
        def question(id,dataset,scope,split,q,a,gold,eligible=1):
            c.execute('INSERT INTO questions VALUES(?,?,?,?,?,?,?,?)',(id,dataset,scope,split,q,str(a),json.dumps(sorted(set(gold))),eligible))
        mapping={}
        for p in passages:
            groups={}
            for s in p['sources']:
                groups.setdefault(str(s.get('ticker') or 'UNKNOWN'),[]).append(s)
            for scope,sources in groups.items():
                key='fr:'+digest(scope+'\0'+p['text_hash'])
                put(key,'finrank',scope,sources,p['passage_text'])
                for s in sources: mapping[s['original_passage_id']]=key
        for r in records:
            split=split_by[r['id']]
            question('fr:'+r['id'],'finrank',r['ticker'],split,r['question'],r['answer'],
                     [mapping[p['passage_id']] for p in r['passages']],int(split!='test' or r['id'] in filtered))
        # FinQA scope is an exact report excerpt, never a question or gold evidence.
        for split in ('train','dev','test'):
            rows=json.loads((raw/'finqa'/f'{split}.json').read_text(encoding='utf-8'))
            for r in rows:
                pre,post,table=r['pre_text'],r['post_text'],r['table']
                name=r.get('filename') or r['id'].rsplit('-',1)[0]
                scope=name+'#'+digest(json.dumps([pre,table,post],ensure_ascii=False))[:16]
                ids={}
                def add(label,text):
                    key='fq:'+digest(scope+'\0'+label)
                    put(key,'finqa',scope,{'file':name,'location':label,'format':'source text or table rows'},text)
                    if text.strip(): ids[label]=key
                for i,t in enumerate(pre+post): add('text_'+str(i),t)
                if table:
                    header=' | '.join(str(x) for x in table[0])
                    for i,row in enumerate(table):
                        if i:
                            # Preserve labels and raw values. Each line names the associated cell.
                            lines=[' | '.join([str(row[0]),str(table[0][j]) if j<len(table[0]) else '',str(v)]) for j,v in enumerate(row) if j]
                            add('table_'+str(i),'\n'.join(lines) if lines else ' | '.join(map(str,row)))
                        else: add('table_'+str(i),header)
                qa=r['qa']
                gold=[ids[k] for k in qa.get('gold_inds',{}) if k in ids]
                question('fq:'+r['id'],'finqa',scope,split,qa['question'],qa.get('answer',''),gold,int(bool(gold) and len(gold)==len(qa.get('gold_inds',{}))))
        c.execute("INSERT INTO search(search) VALUES('rebuild')")
        c.execute("INSERT INTO search(search) VALUES('optimize')")
        manifest={
          'upstream':{k:{'repository':repo,'revision':rev} for k,(repo,rev,_) in RELEASES.items()},
          'evidence':dict(c.execute('SELECT dataset,count(*) FROM evidence GROUP BY dataset')),
          'scopes':dict(c.execute('SELECT dataset,count(DISTINCT scope) FROM evidence GROUP BY dataset')),
          'questions':[dict(zip(['dataset','split','count','eligible'],r)) for r in c.execute('SELECT dataset,split,count(*),sum(eligible) FROM questions GROUP BY dataset,split')],
          'finrank_audit':audit,
          'sha256':{str(p.relative_to(raw)):hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in raw.rglob('*') if p.is_file() and not p.name.endswith('.partial')}
        }
    temp.replace(db)
    db.with_suffix('.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    return manifest


if __name__=='__main__':
    fetch()
    print(json.dumps(build(),indent=2))
