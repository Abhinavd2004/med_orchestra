"""Loading .env here, at the package root, guarantees it happens before
any submodule's `os.environ.get(...)` call — regardless of whether the
process was started via `uvicorn backend.main:app`, a standalone script
(`python -m backend.tests.run_evaluation`), or a one-off `python -c`
snippet that just imports something from `backend`. Without this,
python-dotenv being in requirements.txt does nothing on its own: it has
to actually be invoked somewhere.
"""

from dotenv import load_dotenv

load_dotenv()
