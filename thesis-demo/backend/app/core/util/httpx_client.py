import asyncio
import threading
from contextvars import ContextVar
from typing import Optional
from app import logger

import httpx
from fastapi import Request


_global_httpx_client: Optional[httpx.AsyncClient] = None

_global_httpx_client_lock = threading.Lock()

_asyncio_run_client: ContextVar[Optional[httpx.AsyncClient]] = ContextVar('asyncio_run_client', default=None)


def create_httpx_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        verify             = True
        , timeout          = httpx.Timeout(30.0, connect=10.0)
        , follow_redirects = True
    )


def set_global_httpx_client(client: httpx.AsyncClient) -> None:
    global _global_httpx_client
    _global_httpx_client = client


def async_run(coro):

    async def _wrapper():
        try:
            return await coro
        finally:
            client = _asyncio_run_client.get()
            if client:
                try:
                    await client.aclose()
                except Exception:
                    pass
                _asyncio_run_client.set(None)

    return asyncio.run(_wrapper())


def get_httpx_client(request: Optional[Request] = None) -> httpx.AsyncClient:
    if request and hasattr(request.app.state, 'httpx_client'):
        client = request.app.state.httpx_client
        if client:
            return client

    try:
        loop = asyncio.get_running_loop()
        client = _asyncio_run_client.get()
        if client is None:
            client = create_httpx_client()
            _asyncio_run_client.set(client)
        return client
    except RuntimeError:
        pass  

    if _global_httpx_client:
        return _global_httpx_client

    if request is None:

        with _global_httpx_client_lock:

            if _global_httpx_client:
                return _global_httpx_client
            
            try:
                
                logger.warn(
                    "httpx.AsyncClient was not initialized by lifespan/worker_process_init. "
                    "Creating client lazily as fallback. This should not happen in normal operation."
                )
            except ImportError:
                pass

            client = create_httpx_client()

            set_global_httpx_client(client)
            return client

    raise RuntimeError(
        "httpx.AsyncClient not initialized. "
        "Make sure the app lifespan has started or Celery worker_process_init signal has fired."
    )
