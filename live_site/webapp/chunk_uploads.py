"""Authenticated, bounded disk-backed uploads; every request stays below CDN limits."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
import uuid
from fastapi import HTTPException

CHUNK_BYTES = 8 * 1024 * 1024
TTL = 24 * 3600

class ChunkUploads:
    def __init__(self, root, max_bytes, extensions):
        self.root = Path(root); self.root.mkdir(exist_ok=True, mode=0o700)
        self.max_bytes = max_bytes; self.extensions = extensions
        self.lock = threading.Lock()

    def _folder(self, token):
        if not re.fullmatch('[a-f0-9]{32}', token): raise HTTPException(404, 'Upload not found')
        return self.root / token

    def _read(self, token, session):
        folder = self._folder(token)
        try: data = json.loads((folder / 'meta.json').read_text())
        except FileNotFoundError: raise HTTPException(404, 'Upload not found')
        if data['owner'] != hashlib.sha256(session.encode()).hexdigest(): raise HTTPException(404, 'Upload not found')
        if time.time() - data['created'] > TTL: raise HTTPException(410, 'Upload expired; select the file again')
        return folder, data

    def create(self, name, size, session):
        if not isinstance(name, str) or len(name) > 240 or Path(name).name != name or Path(name).suffix.lower() not in self.extensions:
            raise HTTPException(400, 'Unsupported filename')
        if type(size) is not int or not 0 < size <= self.max_bytes: raise HTTPException(413, 'File exceeds the 1 GiB upload limit')
        with self.lock:
            for folder in self.root.iterdir():
                if folder.is_dir() and time.time() - folder.stat().st_mtime > TTL: shutil.rmtree(folder)
            if len(list(self.root.iterdir())) >= 4: raise HTTPException(429, 'Finish or cancel an existing upload first')
            if shutil.disk_usage(self.root).free < size + 2 * 1024**3: raise HTTPException(507, 'Insufficient upload space')
            token = uuid.uuid4().hex; folder = self._folder(token); folder.mkdir(mode=0o700)
            data = {'name': name, 'size': size, 'offset': 0, 'created': time.time(), 'owner': hashlib.sha256(session.encode()).hexdigest()}
            (folder/'meta.json').write_text(json.dumps(data)); (folder/'data').touch(mode=0o600)
        return {'upload_id': token, 'chunk_bytes': CHUNK_BYTES, 'offset': 0}

    def append(self, token, offset, body, session):
        with self.lock:
            folder, data = self._read(token, session)
            if not body or len(body) > CHUNK_BYTES or offset < 0 or offset + len(body) > data['size']: raise HTTPException(400, 'Invalid chunk')
            path = folder/'data'
            if offset < data['offset']:
                with path.open('rb') as stream:
                    stream.seek(offset)
                    if offset+len(body) <= data['offset'] and stream.read(len(body)) == body: return {'offset': data['offset']}
                raise HTTPException(409, 'Chunk differs from uploaded content')
            if offset != data['offset']: raise HTTPException(409, 'Incorrect upload offset')
            with path.open('r+b') as stream:
                stream.seek(offset); stream.write(body); stream.flush(); os.fsync(stream.fileno()); stream.truncate()
            data['offset'] += len(body)
            temp = folder/'meta.tmp'; temp.write_text(json.dumps(data)); temp.replace(folder/'meta.json')
            return {'offset': data['offset']}

    def consume(self, token, session, destination):
        with self.lock:
            folder, data = self._read(token, session)
            if data['offset'] != data['size'] or (folder/'data').stat().st_size != data['size']: raise HTTPException(409, 'Upload is incomplete')
            (folder/'data').replace(destination); shutil.rmtree(folder)
            return data['name']

    def filename(self, token, session):
        return self._read(token, session)[1]['name']

    def delete(self, token, session):
        with self.lock:
            folder, _ = self._read(token, session); shutil.rmtree(folder)
