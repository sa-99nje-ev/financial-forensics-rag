"""OpenAI via LangChain, or the existing resilient Groq integration."""
import json
import os

class OpenAIPlanner:
    def __init__(self,model):
        from langchain_openai import ChatOpenAI
        self.chat=ChatOpenAI(model=model,timeout=60,max_retries=1)
    def request(self,question,context,*,max_attempts,schema_type,instruction):
        chain=self.chat.with_structured_output(schema_type,method='json_schema',strict=True)
        plan=chain.invoke([('system',instruction),('human',json.dumps({'question':question,'evidence':context},ensure_ascii=False))])
        plan=schema_type.model_validate(plan)
        return plan,plan.model_dump_json(),{'status':'ok'}

def provider():
    name=os.getenv('FIN_PROVIDER','groq')
    if name=='openai':
        return OpenAIPlanner(os.environ['OPENAI_MODEL'])
    if name=='groq':
        from .reliability_provider import ReliabilityProvider
        return ReliabilityProvider(os.getenv('GROQ_MODEL','openai/gpt-oss-20b'),os.environ['GROQ_API_KEY'])
    raise ValueError('FIN_PROVIDER must be groq or openai')
