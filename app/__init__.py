# investdebate/app/__init__.py
#
# Path extension: automatically merge backend/app/ into this package so that
# both the original modules (graph, agents, tools, auth, ...) and the new
# layered modules (config, main, api/, models/, services/) resolve under the
# same 'app' namespace — in every process, including Uvicorn reload subprocesses.
import os as _os, sys as _sys

_HERE = _os.path.dirname(_os.path.abspath(__file__))          # investdebate/app/
_BACKEND_APP = _os.path.join(_HERE, "..", "backend", "app")   # investdebate/backend/app/
_BACKEND_APP = _os.path.normpath(_BACKEND_APP)

if _BACKEND_APP not in __path__:
    __path__.append(_BACKEND_APP)
