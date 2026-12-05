import os
import tempfile

# Set before any module-scoped fixture starts a server: tests must never write the user's real ~/.cache/furyfast/state.json.
os.environ["FURYFAST_STATE"] = os.path.join(tempfile.mkdtemp(), "state.json")
