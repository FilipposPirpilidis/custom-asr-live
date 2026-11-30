"""Create a private token file; never overwrite or print an existing secret."""
from pathlib import Path
import os
import secrets
path=Path(__file__).resolve().parents[1]/'.secrets'/'asr-token'
path.parent.mkdir(mode=0o700, exist_ok=True)
try:
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
except FileExistsError:
    print('Token already exists; kept unchanged.')
else:
    with os.fdopen(fd,'w') as f: f.write(secrets.token_urlsafe(32)+'\n')
    print('Token created at .secrets/asr-token (not printed).')
