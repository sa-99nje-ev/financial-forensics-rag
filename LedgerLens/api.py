"""Single-user API. Evidence search is local; answering requires affirmative consent."""
import os
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from threading import BoundedSemaphore
from typing import Literal
from fastapi import FastAPI, HTTPException, Query as Param
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware
from src.config import configure
from src.datasets import DB
from src.evidence import Evidence
from src.financial_pot import answer_with_context

ROOT=Path(__file__).resolve().parent
Dataset=Literal['finrank','finqa']

class Query(BaseModel):
    model_config=ConfigDict(extra='forbid',str_strip_whitespace=True,strict=True)
    question:str=Field(min_length=3,max_length=1000)
    dataset:Dataset
    scope:str=Field(min_length=1,max_length=500)
    limit:int=Field(default=8,ge=1,le=20)
    allow_external_data:bool=False

def create_app(engine=None,db=DB,activity=ROOT/'data/activity.sqlite'):
    configure()
    if engine is None:
        if os.getenv('FIN_RETRIEVAL','lexical')=='hybrid':
            from src.dense import Dense
            from src.reranking import Reranker
            engine=Evidence(db,Dense(db),Reranker())
        else: engine=Evidence(db)
    activity.parent.mkdir(parents=True,exist_ok=True)
    with closing(sqlite3.connect(activity)) as c:
        c.execute('CREATE TABLE IF NOT EXISTS activity(action TEXT,dataset TEXT,outcome TEXT,elapsed_ms REAL)')
    app=FastAPI(title='LedgerLens')
    app.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1','testserver'])
    slots=BoundedSemaphore(1)
    cached_provider=None

    @app.get('/')
    def home(): return FileResponse(ROOT/'index.html')

    @app.get('/health')
    def health():
        with closing(engine.connect()) as c:
            return {'retrieval':'hybrid' if engine.dense else 'lexical','passages':dict(c.execute('SELECT dataset,count(*) FROM evidence GROUP BY dataset')),'provider':os.getenv('FIN_PROVIDER','groq')}

    @app.get('/scopes')
    def scopes(dataset:Dataset,filter:str='',offset:int=Param(0,ge=0)): return engine.scopes(dataset,filter,offset)

    @app.get('/questions')
    def questions(dataset:Dataset,scope:str|None=None,split:Literal['train','dev','test']='test',offset:int=Param(0,ge=0)):
        return engine.questions(dataset,scope,split,offset)

    @app.get('/metrics')
    def metrics():
        with closing(sqlite3.connect(activity)) as c:
            c.row_factory=sqlite3.Row
            return [dict(r) for r in c.execute('SELECT action,dataset,outcome,count(*) requests,round(avg(elapsed_ms),2) mean_ms FROM activity GROUP BY action,dataset,outcome')]

    def run(q,action):
        nonlocal cached_provider
        if action=='ask' and (not q.allow_external_data or os.getenv('ALLOW_EXTERNAL_DATA')!='yes'):
            raise HTTPException(403,'Enable external processing in environment and confirm in UI')
        if not slots.acquire(False): raise HTTPException(429,'Busy; retry shortly')
        outcome='error';start=time.perf_counter()
        try:
            parts=engine.search(q.question,q.dataset,q.scope,q.limit)
            result={'status':'retrieved'}
            if action=='ask':
                if cached_provider is None:
                    from src.hosted_provider import provider
                    cached_provider=provider()
                # Source metadata remains local; only retrieved passages are transmitted.
                result=answer_with_context(q.question,[{'passage_id':p['passage_id'],'text':p['text']} for p in parts],cached_provider)
                result.pop('provider',None)
                if result.get('reason')=='PROVIDER_ERROR':
                    outcome='PROVIDER_ERROR'
                    raise HTTPException(502,'Model provider failed')
            outcome=result.get('reason') or result['status']
            return dict(passages=parts,**result)
        except LookupError as exc: raise HTTPException(404,'Unknown source scope') from exc
        except HTTPException: raise
        except Exception as exc: raise HTTPException(503,'Retrieval or provider unavailable; inspect configuration') from exc
        finally:
            slots.release()
            with closing(sqlite3.connect(activity)) as c,c:
                c.execute('INSERT INTO activity VALUES(?,?,?,?)',(action,q.dataset,outcome,(time.perf_counter()-start)*1000))
    @app.post('/search')
    def search(q:Query): return run(q,'search')
    @app.post('/ask')
    def ask(q:Query): return run(q,'ask')
    return app
