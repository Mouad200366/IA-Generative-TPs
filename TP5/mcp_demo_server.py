"""Adaptation de mohamedYoussfi/mcp-demo : deux outils, transport Streamable HTTP."""
import os
from mcp.server.fastmcp import FastMCP
from src.outils import get_employee_infos as employe,search as recherche
from src.core import receipt

mcp=FastMCP('TP5 démonstration fictive',host='127.0.0.1',port=int(os.getenv('TP5_MCP_DEMO_PORT','24000')),
            streamable_http_path='/mcp',json_response=True)

@mcp.tool()
def get_employee_infos(name:str)->dict:
    """Informations fictives d'un employé (nom, salaire MAD, ancienneté)."""
    receipt('demo','get_employee_infos',{'name':name})
    return employe.invoke({'name':name})

@mcp.tool()
def search(query:str)->dict:
    """Recherche web réelle Tavily ; renvoie un statut explicite si la clé ou le réseau manque."""
    receipt('demo','search',{'query':query})
    return recherche.invoke({'query':query})

if __name__=='__main__':mcp.run(transport='streamable-http')
