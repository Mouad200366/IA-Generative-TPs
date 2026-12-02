"""Découverte dynamique MCP Streamable HTTP, sans substitut local."""
import os
from datetime import timedelta
from urllib.parse import urlparse

from langchain_mcp_adapters.client import MultiServerMCPClient

def client(kind='demo',url=None):
    url=url or os.getenv('TP5_MCP_'+kind.upper()+'_URL',f'http://127.0.0.1:{24000 if kind=="demo" else 24001}/mcp')
    if urlparse(url).hostname not in {'localhost','127.0.0.1','::1'}:
        raise ValueError('Serveur MCP local requis.')
    return MultiServerMCPClient({kind:{'transport':'streamable_http','url':url,
        'timeout':timedelta(seconds=12),'sse_read_timeout':timedelta(seconds=180)}})

async def outils_distants(kind='demo',url=None):
    return await client(kind,url).get_tools()
