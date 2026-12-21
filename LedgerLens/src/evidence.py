"""Scoped passage retrieval over real datasets. Optional dense integration uses Qdrant."""
import json
import re
import sqlite3
from contextlib import closing
from .datasets import DB,digest
from .retrieval import rrf

STOP={'what','was','were','is','are','the','of','in','a','an','to','for','and','by','how','did','does','from','on','with','as','at','between'}

class Evidence:
    def __init__(self, db=DB, dense=None, reranker=None):
        self.db=db
        self.dense=dense
        self.reranker=reranker
        if not db.is_file():
            raise RuntimeError('Run python -m src.datasets first')

    def connect(self):
        c=sqlite3.connect(self.db.resolve().as_uri()+'?mode=ro',uri=True)
        c.row_factory=sqlite3.Row
        return c

    def scopes(self,dataset,filter='',offset=0):
        with closing(self.connect()) as c:
            return [r[0] for r in c.execute('SELECT DISTINCT scope FROM evidence WHERE dataset=? AND instr(lower(scope),lower(?))>0 GROUP BY scope ORDER BY scope LIMIT 100 OFFSET ?',(dataset,filter,offset))]

    def questions(self,dataset,scope=None,split='test',offset=0):
        with closing(self.connect()) as c:
            return [dict(r) for r in c.execute('SELECT id,scope,question FROM questions WHERE dataset=? AND split=? AND (? IS NULL OR scope=?) AND eligible=1 ORDER BY id LIMIT 50 OFFSET ?',(dataset,split,scope,scope,offset))]

    def search(self,question,dataset,scope,limit=8):
        tokens=list(dict.fromkeys(t for t in re.findall(r'\w+',question.lower()) if t not in STOP))[:40]
        terms=' OR '.join('"'+t+'"' for t in tokens)
        query='scope_key:'+digest(dataset+'\0'+scope)+' AND text:('+terms+')' if terms else ''
        with closing(self.connect()) as c:
            if not c.execute('SELECT 1 FROM evidence WHERE dataset=? AND scope=? LIMIT 1',(dataset,scope)).fetchone():
                raise LookupError('Unknown source scope')
            rows=c.execute('''SELECT e.*,bm25(search,0,1) score FROM search JOIN evidence e ON search.rowid=e.rowid
                WHERE search MATCH ? AND e.dataset=? AND e.scope=? ORDER BY score,e.id LIMIT 30''',(query,dataset,scope)).fetchall() if query else []
            lookup={r['id']:dict(r) for r in rows}
            order=list(lookup)
            if self.dense:
                semantic=self.dense.search(question,dataset,scope)
                for key in semantic:
                    row=c.execute('SELECT * FROM evidence WHERE id=? AND dataset=? AND scope=?',(key,dataset,scope)).fetchone()
                    if row is not None: lookup[key]=dict(row)
                order=[k for k,_ in rrf([order,[k for k in semantic if k in lookup]])]
            if self.reranker and order:
                parts=[dict(chunk_id=k,document_id=k,text=lookup[k]['text']) for k in order[:30]]
                order=[k for k,_ in self.reranker.rank(question,[(k,0) for k in order[:30]],parts,depth=limit,passage_level=True)]
            result=[]; budget=22000
            for key in order:
                if len(result)>=limit: break
                row=lookup[key]
                if len(row['text'])>budget: continue
                budget-=len(row['text'])
                source=json.loads(row['source'])
                if isinstance(source,list): source=[{k:v for k,v in item.items() if k not in ('record_id','role')} for item in source]
                result.append(dict(passage_id=key,text=row['text'],source=source))
            return result
