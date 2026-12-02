"""Workflow réel n8n : déclencheur manuel, AI Agent, Ollama et MCP Streamable HTTP."""
import copy
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.core import ROOT,MODEL,save

def main():
    workflow={'id':'tp5McpAgent','name':'TP5 - Agent MCP local','active':False,'settings':{'executionOrder':'v1'},
        'nodes':[
            {'id':'trigger','name':'Déclencheur manuel','type':'n8n-nodes-base.manualTrigger','typeVersion':1,'position':[100,200],'parameters':{}},
            {'id':'question','name':'Question','type':'n8n-nodes-base.set','typeVersion':3.4,'position':[320,200],
                'parameters':{'assignments':{'assignments':[{'id':'chatInput','name':'chatInput','type':'string','value':'Donne le salaire et l\'ancienneté fictifs de EmployeDemo avec get_employee_infos.'}]},'options':{}}},
            {'id':'agent','name':'AI Agent','type':'@n8n/n8n-nodes-langchain.agent','typeVersion':3.1,'position':[560,200],
                'parameters':{'promptType':'define','text':'={{ $json.chatInput }}','options':{'systemMessage':'Assistant pédagogique local. Utilise obligatoirement les outils MCP pour les données employé et les recherches web. Les données employés sont fictives. Rapporte une erreur ou une clé absente sans inventer de résultat.','maxIterations':3,'returnIntermediateSteps':True,'enableStreaming':False}}},
            {'id':'model','name':'Ollama local','type':'@n8n/n8n-nodes-langchain.lmChatOllama','typeVersion':1,'position':[480,420],
                'parameters':{'model':MODEL,'options':{'temperature':0,'numPredict':260,'numCtx':4096}},
                'credentials':{'ollamaApi':{'id':'tp5OllamaLocal','name':'Ollama local TP5'}}},
            {'id':'mcp','name':'MCP Client Tool','type':'@n8n/n8n-nodes-langchain.mcpClientTool','typeVersion':1.4,'position':[720,420],
                'parameters':{'endpointUrl':'http://127.0.0.1:24000/mcp','serverTransport':'httpStreamable','authentication':'none','include':'all','options':{'timeout':30000}}}],
        'connections':{'Déclencheur manuel':{'main':[[{'node':'Question','type':'main','index':0}]]},
            'Question':{'main':[[{'node':'AI Agent','type':'main','index':0}]]},
            'Ollama local':{'ai_languageModel':[[{'node':'AI Agent','type':'ai_languageModel','index':0}]]},
            'MCP Client Tool':{'ai_tool':[[{'node':'AI Agent','type':'ai_tool','index':0}]]}},
        'pinData':{}}
    save(ROOT/'n8n/workflow_mcp_agent.json',workflow)
    web=copy.deepcopy(workflow);web['id']='tp5McpAgentWeb';web['name']='TP5 - recherche web MCP'
    web['nodes'][1]['parameters']['assignments']['assignments'][0]['value']='Recherche avec search la documentation officielle de LangGraph StateGraph et cite les résultats disponibles.'
    save(ROOT/'.cache/n8n_web_workflow.json',web)
    # Configuration locale non secrète, jamais exportée avec le workflow public.
    save(ROOT/'.cache/n8n_ollama_local.json',[{'id':'tp5OllamaLocal','name':'Ollama local TP5','type':'ollamaApi','data':{'baseUrl':'http://127.0.0.1:11434'}}])
    print('Workflow et variante de test créés ; aucun secret dans les exports.')

if __name__=='__main__':main()
