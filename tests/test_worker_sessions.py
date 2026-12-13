import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class WorkerSessionTest(unittest.TestCase):
    def test_login_cookie_survives_worker_change(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(__file__).resolve().parents[1]
            for name in ("app.py", "models.py"):
                shutil.copy(root / name, folder)
            shutil.copytree(root / "templates", Path(folder) / "templates")
            bootstrap = """
import sys, types
bot = types.ModuleType('interview_bot')
bot.load_intents = bot.train_nlp_model = lambda: None
bot.INITIAL_BOT_STATE = {}
sys.modules.update(interview_bot=bot, llm_service=types.ModuleType('llm_service'))
from app import app, db, User
client = app.test_client()
"""
            login = """
with app.app_context():
    user = User(username='test')
    user.set_password('sample')
    db.session.add(user)
    db.session.commit()
assert client.post('/login', data={'username':'test', 'password':'sample'}).status_code == 302
print(client.get_cookie('session').value)
"""
            def worker(key, code, *args):
                return subprocess.check_output(
                    [sys.executable, "-c", bootstrap + code, *args], cwd=folder,
                    env={**os.environ, "SECRET_KEY": key}, text=True
                ).splitlines()[-1]
            cookie = worker("shared-test-key", login)
            read = "client.set_cookie('session', sys.argv[1]); print(client.get('/').location)"
            self.assertEqual(worker("shared-test-key", read, cookie), "/interview")
            self.assertEqual(worker("rotated-test-key", read, cookie), "/login")
