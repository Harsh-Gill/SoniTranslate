"""Shared content workspace, using the application's authenticated SQLite database."""
import json
import uuid
from datetime import date, datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, Request

STAGES = ('Idea', 'Scripting', 'Storyboard', 'Production', 'Review', 'Ready', 'Published')


def attach_content(app, get_db, require_auth):
    router = APIRouter(prefix='/api/content', dependencies=[Depends(require_auth)])

    def init():
        with get_db() as db:
            db.execute('''CREATE TABLE IF NOT EXISTS content_items (
                id TEXT PRIMARY KEY, title TEXT NOT NULL, owner TEXT NOT NULL,
                stage TEXT NOT NULL, due_date TEXT NOT NULL, brief TEXT NOT NULL,
                scenes TEXT NOT NULL DEFAULT '[]', revision INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL)''')
            db.execute('''CREATE TABLE IF NOT EXISTS content_comments (
                id TEXT PRIMARY KEY, item_id TEXT NOT NULL, author TEXT NOT NULL,
                body TEXT NOT NULL, created_at TEXT NOT NULL)''')

    app.add_event_handler('startup', init)

    async def payload(request):
        # Stream a small bound; Content-Length alone is not trusted.
        data = bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data) > 150000:
                raise HTTPException(413, 'Content entry is too large')
        try:
            value = json.loads(data)
        except (ValueError, UnicodeError):
            raise HTTPException(422, 'Invalid JSON')
        if not isinstance(value, dict):
            raise HTTPException(422, 'Expected an object')
        return value

    def text(value, key, limit, required=False):
        result = value.get(key, '')
        if not isinstance(result, str) or len(result) > limit or (required and not result.strip()):
            raise HTTPException(422, f'Invalid {key} (maximum {limit} characters)')
        return result.strip()

    def fields(value):
        result = {key: text(value, key, limit, key == 'title') for key, limit in
                  [('title', 200), ('owner', 100), ('stage', 30), ('due_date', 10), ('brief', 12000)]}
        if result['stage'] not in STAGES:
            raise HTTPException(422, 'Unknown stage')
        if result['due_date']:
            try:
                date.fromisoformat(result['due_date'])
            except ValueError:
                raise HTTPException(422, 'Due date must be YYYY-MM-DD')
        scenes = value.get('scenes', [])
        if not isinstance(scenes, list) or len(scenes) > 100:
            raise HTTPException(422, 'Maximum 100 scenes')
        cleaned = []
        for scene in scenes:
            if not isinstance(scene, dict):
                raise HTTPException(422, 'Invalid scene')
            cleaned.append({key: text(scene, key, limit) for key, limit in
                            [('title', 200), ('visual', 2000), ('narration', 4000), ('duration', 40)]})
        result['scenes'] = json.dumps(cleaned)
        return result

    def stamp():
        return datetime.now(timezone.utc).isoformat()

    def get(db, item_id):
        row = db.execute('SELECT * FROM content_items WHERE id=?', (item_id,)).fetchone()
        if not row:
            raise HTTPException(404, 'Content item not found')
        result = dict(row)
        result['scenes'] = json.loads(result['scenes'])
        result['comments'] = [dict(r) for r in db.execute(
            'SELECT id, author, body, created_at FROM content_comments WHERE item_id=? ORDER BY created_at,id', (item_id,))]
        return result

    @router.get('')
    def listing():
        with get_db() as db:
            rows = db.execute('SELECT id,title,owner,stage,due_date,revision,updated_at FROM content_items ORDER BY updated_at DESC').fetchall()
        return {'items': [dict(r) for r in rows], 'stages': STAGES}

    @router.post('')
    async def create(request: Request):
        values = fields(await payload(request)); item_id = uuid.uuid4().hex[:12]; now = stamp()
        with get_db() as db:
            db.execute('INSERT INTO content_items (id,title,owner,stage,due_date,brief,scenes,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?)',
                       (item_id, values['title'], values['owner'], values['stage'], values['due_date'], values['brief'], values['scenes'], now, now))
            return get(db, item_id)

    @router.get('/{item_id}')
    def detail(item_id: str):
        with get_db() as db:
            return get(db, item_id)

    @router.put('/{item_id}')
    async def update(item_id: str, request: Request):
        value = await payload(request); values = fields(value)
        revision = value.get('revision')
        if type(revision) is not int or revision < 1:
            raise HTTPException(422, 'Revision required')
        with get_db() as db:
            changed = db.execute('''UPDATE content_items SET title=?,owner=?,stage=?,due_date=?,brief=?,scenes=?,updated_at=?,revision=revision+1
                WHERE id=? AND revision=?''', (values['title'], values['owner'], values['stage'], values['due_date'], values['brief'], values['scenes'], stamp(), item_id, revision)).rowcount
            if not changed:
                get(db, item_id)
                raise HTTPException(409, 'Someone updated this item. Copy your unsaved text, then reopen the item to load their changes.')
            return get(db, item_id)

    @router.post('/{item_id}/comments')
    async def comment(item_id: str, request: Request):
        value = await payload(request)
        author, body = text(value, 'author', 100, True), text(value, 'body', 4000, True)
        with get_db() as db:
            db.execute('BEGIN IMMEDIATE')
            get(db, item_id)
            db.execute('INSERT INTO content_comments VALUES (?,?,?,?,?)', (uuid.uuid4().hex[:12], item_id, author, body, stamp()))
            return get(db, item_id)

    app.include_router(router)
