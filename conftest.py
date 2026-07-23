# conftest.py — project-root pytest configuration
#
# sentence_transformers is installed but its transitive dependency (torch) has
# a broken DLL on this machine.  langchain_text_splitters eagerly imports
# sentence_transformers in its __init__.py, so we stub the package here before
# any test module is collected.  This is safe because no test or production
# code in this project uses sentence_transformers directly.
import sys
import types

if "sentence_transformers" not in sys.modules:
    sys.modules["sentence_transformers"] = types.ModuleType("sentence_transformers")
