/* Shared content planning. User-authored values are always escaped before rendering. */
(() => {
'use strict';
const $ = id => document.getElementById(id);
const escape = value => String(value ?? '').replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));
let items = [], stages = [], current = null, dirty = false;
const notice = text => { $('contentNotice').textContent = text; };
async function api(path = '', method = 'GET', body) {
    const response = await fetch('/api/content' + path, {method, headers: body ? {'Content-Type':'application/json'} : {}, body:body ? JSON.stringify(body) : undefined});
    if (response.status === 401) throw new Error('Your session expired. Copy unsaved text, then sign in again.');
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Please check the fields and try again.');
    return data;
}
function confirmLeave() { return !dirty || confirm('Discard unsaved changes to this course?'); }
function chooseView(view) {
    document.querySelectorAll('[data-view]').forEach(button => button.setAttribute('aria-pressed', String(button.dataset.view === view)));
    for (const [key,id] of Object.entries({content:'contentWorkspace',translate:'translatePanel',compress:'compressPanel',jobs:'jobsPanel'})) $(id).hidden = key !== view;
}
document.querySelectorAll('[data-view]').forEach(button => button.addEventListener('click', () => chooseView(button.dataset.view)));
// Once an upload has been accepted, put its processing status in view.
for (const id of ['jobForm','optimiseForm']) $(id).addEventListener('submit', () => { $('jobsPanel').hidden = false; });
function renderList() {
    const query = $('contentSearch').value.toLowerCase(), stage = $('contentStageFilter').value;
    const shown = items.filter(item => (!stage || item.stage === stage) && (item.title+' '+item.owner).toLowerCase().includes(query));
    $('contentList').innerHTML = shown.length ? shown.map(item => `<button class="content-entry" data-item="${escape(item.id)}" aria-pressed="${current?.id === item.id}"><strong>${escape(item.title)}</strong><small>${escape(item.owner || 'Unassigned')}${item.due_date ? ' · Due '+escape(item.due_date) : ''}</small><span class="stage-label">${escape(item.stage)}</span></button>`).join('') : '<p style="padding:20px 0;color:var(--text2)">No courses yet in this view.</p>';
}
async function refresh() {
    const data = await api(); items = data.items; stages = data.stages;
    const selected = $('contentStageFilter').value;
    $('contentStageFilter').innerHTML = '<option value="">All stages</option>'+stages.map(stage => `<option>${escape(stage)}</option>`).join('');
    $('contentStageFilter').value = selected; renderList();
}
function sceneMarkup(scene) {
    return `<section class="scene"><div class="scene-tools"><strong>Scene</strong><button type="button" class="btn btn-sm" data-scene="up" aria-label="Move scene up">Move up</button><button type="button" class="btn btn-sm" data-scene="down" aria-label="Move scene down">Move down</button><button type="button" class="btn btn-sm" data-scene="remove">Remove scene</button></div>${[['title','Scene title'],['duration','Planned duration (e.g. 30 seconds)'],['visual','Visual / action'],['narration','Narration / script']].map(([key,label]) => `<label>${label}${['visual','narration'].includes(key) ? `<textarea data-field="${key}" maxlength="${key === 'visual' ? 2000 : 4000}">${escape(scene[key])}</textarea>` : `<input data-field="${key}" maxlength="${key === 'title' ? 200 : 40}" value="${escape(scene[key])}">`}</label>`).join('')}</section>`;
}
function numberScenes() { document.querySelectorAll('.scene').forEach((scene,index) => { scene.querySelector('strong').textContent = 'Scene '+(index+1); scene.querySelector('[data-scene="up"]').disabled = index === 0; scene.querySelector('[data-scene="down"]').disabled = index === document.querySelectorAll('.scene').length-1; }); }
function renderComments(comments) {
    $('contentComments').innerHTML = comments.length ? comments.map(comment => `<article class="comment"><strong>${escape(comment.author)}</strong><small> · ${escape(new Date(comment.created_at).toLocaleString())}</small><p>${escape(comment.body)}</p></article>`).join('') : '<p>No comments yet. Add context or ask for a review.</p>';
}
function editor(item) {
    current = item; dirty = false;
    $('contentEditor').innerHTML = `<form id="contentForm"><h2>${item.id ? 'Course details' : 'New course'}</h2><label>Course title<input name="title" maxlength="200" required value="${escape(item.title)}"></label><div class="form-grid"><label>Owner<input name="owner" maxlength="100" placeholder="Team member’s name" value="${escape(item.owner)}"></label><label>Stage<select name="stage">${stages.map(stage => `<option ${stage === item.stage ? 'selected' : ''}>${escape(stage)}</option>`).join('')}</select></label><label>Due date<input type="date" name="due_date" value="${escape(item.due_date)}"></label></div><label>Brief / source links<textarea name="brief" maxlength="12000" placeholder="Audience, learning objectives, source material and delivery notes">${escape(item.brief)}</textarea></label><h3>Storyboard</h3><p>Arrange scenes in order. Describe the visual and the narration for each.</p><div id="contentScenes">${(item.scenes || []).map(sceneMarkup).join('')}</div><button type="button" class="btn btn-sm" id="addScene">Add scene</button><div class="content-actions"><button class="btn btn-primary" type="submit">Save course</button><button class="btn btn-sm" type="button" id="exportContent">Export storyboard</button><span id="saveStatus" role="status">${item.id ? 'Saved' : 'Not saved yet'}</span></div></form><h3>Team discussion</h3><p class="shared-note">Shared login: author names are self-reported.</p><div id="contentComments"></div><form id="commentForm"><label>Your name<input name="author" required maxlength="100" value="${escape(localStorage.getItem('contentAuthor') || '')}"></label><label>Comment<textarea name="body" required maxlength="4000" placeholder="Feedback, decisions or a request for review"></textarea></label><button class="btn btn-primary" ${item.id ? '' : 'disabled'}>Post comment</button>${item.id ? '' : '<p>Save the course before adding comments.</p>'}</form>`;
    renderComments(item.comments || []); numberScenes(); renderList();
    $('contentForm').addEventListener('input', () => { dirty = true; $('saveStatus').textContent = 'Unsaved changes'; });
    $('contentForm').addEventListener('submit', save);
    $('addScene').addEventListener('click', () => { if (document.querySelectorAll('.scene').length >= 100) return notice('Maximum 100 scenes per course.'); $('contentScenes').insertAdjacentHTML('beforeend', sceneMarkup({})); numberScenes(); dirty = true; $('saveStatus').textContent = 'Unsaved changes'; });
    $('exportContent').addEventListener('click', () => {
        const value = collect();
        const text = `${value.title}\nOwner: ${value.owner}\nStage: ${value.stage}\nDue: ${value.due_date}\n\n${value.brief}\n\n`+value.scenes.map((scene,index) => `SCENE ${index+1}: ${scene.title}\nDuration: ${scene.duration}\nVisual: ${scene.visual}\nNarration: ${scene.narration}`).join('\n\n');
        const url = URL.createObjectURL(new Blob([text], {type:'text/plain;charset=utf-8'})); const link = document.createElement('a'); link.href = url; link.download = 'storyboard.txt'; link.click(); setTimeout(() => URL.revokeObjectURL(url),1000);
    });
    $('commentForm').addEventListener('submit', async event => {
        event.preventDefault(); const form = event.currentTarget, button = form.querySelector('button'); button.disabled = true;
        const value = Object.fromEntries(new FormData(form));
        try { const updated = await api('/'+current.id+'/comments','POST',value); localStorage.setItem('contentAuthor',value.author); renderComments(updated.comments); form.elements.body.value = ''; notice('Comment posted.'); } catch(error) { notice(error.message); } finally { button.disabled = false; }
    });
}
function collect() {
    const value = Object.fromEntries(new FormData($('contentForm')));
    value.scenes = Array.from(document.querySelectorAll('.scene')).map(scene => Object.fromEntries(Array.from(scene.querySelectorAll('[data-field]')).map(field => [field.dataset.field,field.value])));
    if (current.id) value.revision = current.revision;
    return value;
}
async function save(event) {
    event.preventDefault(); const button = event.currentTarget.querySelector('[type="submit"]'); button.disabled = true;
    try { const value = collect(); const saved = await api(current.id ? '/'+current.id : '',current.id ? 'PUT' : 'POST',value); editor(saved); await refresh(); notice('Course saved.'); } catch(error) { notice(error.message); } finally { button.disabled = false; }
}
$('contentEditor').addEventListener('click', event => {
    const button = event.target.closest('[data-scene]'); if (!button) return;
    const scene = button.closest('.scene');
    if (button.dataset.scene === 'remove') { if (!confirm('Remove this scene? Save the course to keep this change.')) return; scene.remove(); }
    if (button.dataset.scene === 'up' && scene.previousElementSibling) scene.previousElementSibling.before(scene);
    if (button.dataset.scene === 'down' && scene.nextElementSibling) scene.nextElementSibling.after(scene);
    dirty = true; $('saveStatus').textContent = 'Unsaved changes'; numberScenes();
});
$('contentList').addEventListener('click', async event => {
    const entry = event.target.closest('[data-item]'); if (!entry || !confirmLeave()) return;
    try { editor(await api('/'+entry.dataset.item)); notice(''); } catch(error) { notice(error.message); }
});
$('newContent').addEventListener('click', () => { if (confirmLeave()) editor({title:'', owner:'', stage:'Idea', due_date:'', brief:'', scenes:[], comments:[]}); });
$('contentSearch').addEventListener('input',renderList); $('contentStageFilter').addEventListener('change',renderList);
window.addEventListener('beforeunload', event => { if (dirty) { event.preventDefault(); event.returnValue = ''; } });
refresh().catch(error => notice(error.message));
})();
