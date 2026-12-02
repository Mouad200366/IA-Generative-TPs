"""Service RAG multimodal distinct, réellement appelé par l'agent documentaire."""
import asyncio
import os
from mcp.server.fastmcp import FastMCP
from src.documentaire import rag_multimodal_local,resoudre_image
from src.core import receipt

mcp=FastMCP('TP5 RAG multimodal SAV fictif',host='127.0.0.1',port=int(os.getenv('TP5_MCP_RAG_PORT','24001')),
            streamable_http_path='/mcp',json_response=True)

@mcp.tool()
async def rag_multimodal(question:str,image_ref:str|None=None)->dict:
    """Interroge réellement l'agent RAG sur les manuels fictifs, avec une référence d'image du registre autorisé. Retourne réponse sourcée, pages, figures et statut."""
    receipt('rag','rag_multimodal',{'question':question,'image_ref':image_ref})
    if image_ref:
        try:resoudre_image(image_ref)
        except ValueError:
            return {'texte':'La référence d\'image est inconnue ou non autorisée. Sélectionnez une image du registre ou importez-la dans l\'interface.',
                    'sources':[],'pages':[],'figures':[],'statut':'image_invalide','traces':[]}
    return await asyncio.wait_for(asyncio.to_thread(rag_multimodal_local,question,image_ref),timeout=170)

if __name__=='__main__':mcp.run(transport='streamable-http')
