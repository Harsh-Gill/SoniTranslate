// Keep each media request below the proxy limit; retries repeat the same bytes.
async function stageMedia(file, progress) {
    const start = await fetch('/api/uploads', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({filename: file.name, size: file.size})});
    if (!start.ok) throw new Error((await start.json()).detail || 'Could not start upload');
    const info = await start.json();
    try {
        for (let offset = 0; offset < file.size;) {
            const chunk = file.slice(offset, offset + info.chunk_bytes);
            let reply;
            for (let attempt = 0; attempt < 3; attempt++) {
                try {
                    const r = await fetch(`/api/uploads/${info.upload_id}?offset=${offset}`, {method: 'PUT', body: chunk});
                    if (!r.ok) throw new Error((await r.json()).detail || 'Upload failed');
                    reply = await r.json(); break;
                } catch (error) { if (attempt === 2) throw error; await new Promise(resolve => setTimeout(resolve, 1000 * (attempt + 1))); }
            }
            if (reply.offset !== offset + chunk.size) throw new Error('Unexpected upload offset');
            offset = reply.offset; progress(Math.round(offset / file.size * 100));
        }
        return info.upload_id;
    } catch (error) {
        await fetch(`/api/uploads/${info.upload_id}`, {method:'DELETE'}).catch(() => {});
        throw error;
    }
}


    // ── Languages ──────────────────────────────────
    const LANGUAGES = [];
    const selectedLangs = new Set();

    async function loadLanguages() {
        const res = await fetch('/api/languages');
        const langs = await res.json();
        langs.forEach(l => { LANGUAGES.push(l); selectedLangs.add(l.code); });
        renderLangs();
        checkReady();
    }

    function renderLangs() {
        const grid = document.getElementById('langGrid');
        grid.innerHTML = LANGUAGES.map(l => `
            <button type="button" class="lang-pill ${selectedLangs.has(l.code) ? 'selected' : ''}" aria-pressed="${selectedLangs.has(l.code)}"
                 data-code="${l.code}">
                ${l.name} <span style="color: var(--text2); font-size:11px;">(${l.code})</span>
            </button>
        `).join('');

        grid.querySelectorAll('.lang-pill').forEach(pill => {
            pill.addEventListener('click', (e) => {
                e.preventDefault();
                e.stopPropagation();
                const code = pill.dataset.code;
                if (selectedLangs.has(code)) {
                    selectedLangs.delete(code);
                } else {
                    selectedLangs.add(code);
                }
                renderLangs();
                checkReady();
            });
        });
    }

    function selectAllLangs() {
        LANGUAGES.forEach(l => selectedLangs.add(l.code));
        renderLangs();
        checkReady();
    }

    function deselectAllLangs() {
        selectedLangs.clear();
        renderLangs();
        checkReady();
    }

    // ── File Upload ────────────────────────────────
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const fileName = document.getElementById('fileName');
    let uploadedFiles = [];

    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            handleFiles(e.dataTransfer.files);
        }
    });
    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) handleFiles(fileInput.files);
    });

    function showSelectedFiles() {
        fileName.textContent = uploadedFiles.map(file => `${file.name} (${(file.size / 1024 / 1024).toFixed(1)} MB)`).join('\n');
        renderTranscriptRows();
    }
    function handleFiles(files) {
        if (submitting) return;
        if (files.length > 20) { alert('Please select up to 20 videos per batch.'); return; }
        uploadedFiles = Array.from(files);
        showSelectedFiles();
        checkReady();
    }

    // ── SRT Upload ─────────────────────────────────
    const srtDropZone = document.getElementById('srtDropZone');
    const srtInput = document.getElementById('srtInput');
    const srtFileName = document.getElementById('srtFileName');
    const transcriptFiles = new Map();
    function renderTranscriptRows() {
        const rows = document.getElementById('transcriptRows');
        rows.replaceChildren();
        uploadedFiles.forEach(file => {
            const row = document.createElement('div');
            row.style.cssText = 'padding:12px 0;border-bottom:1px solid var(--border);overflow-wrap:anywhere';
            const title = document.createElement('strong'); title.textContent = file.name;
            const label = document.createElement('label'); label.textContent = 'Attach source SRT for this video';
            const input = document.createElement('input'); input.type = 'file'; input.accept = '.srt';
            input.disabled = submitting;
            input.addEventListener('change', () => {
                if (submitting) return;
                const srt = input.files[0];
                if (srt && /\.srt$/i.test(srt.name)) transcriptFiles.set(file, srt);
                renderTranscriptRows();
            });
            label.append(input);
            const status = document.createElement('div');
            status.textContent = transcriptFiles.has(file) ? 'Source SRT: ' + transcriptFiles.get(file).name : 'Automatic transcription';
            row.append(title, label, status);
            if (transcriptFiles.has(file)) {
                const remove = document.createElement('button'); remove.type = 'button'; remove.className = 'btn btn-sm'; remove.textContent = 'Remove SRT'; remove.disabled = submitting;
                remove.addEventListener('click', () => { transcriptFiles.delete(file); renderTranscriptRows(); }); row.append(remove);
            }
            rows.append(row);
        });
    }
    function matchSrtFiles(files) {
        if (submitting) return;
        const base = name => name.replace(/\.[^.]+$/, '').normalize('NFC').toLowerCase();
        const unmatched = [];
        Array.from(files).forEach(srt => {
            const matches = uploadedFiles.filter(video => base(video.name) === base(srt.name));
            const duplicates = Array.from(files).filter(other => base(other.name) === base(srt.name));
            if (/\.srt$/i.test(srt.name) && matches.length === 1 && duplicates.length === 1) transcriptFiles.set(matches[0], srt);
            else unmatched.push(srt.name);
        });
        srtFileName.textContent = unmatched.length ? 'Not matched: ' + unmatched.join(', ') + '. Attach these using the corresponding video row above.' : 'SRT files matched to their videos above.';
        renderTranscriptRows();
    }
    srtDropZone.addEventListener('click', e => { if (!e.target.closest('button') && e.target !== srtInput) srtInput.click(); });
    srtDropZone.addEventListener('dragover', e => e.preventDefault());
    srtDropZone.addEventListener('drop', e => { e.preventDefault(); matchSrtFiles(e.dataTransfer.files); });
    srtInput.addEventListener('change', () => matchSrtFiles(srtInput.files));
    function clearSrt() {
        if (submitting) return;
        transcriptFiles.clear(); srtInput.value = ''; srtFileName.textContent = ''; renderTranscriptRows();
    }

    let submitting = false;
    function workflowMode() {
        const translate = document.getElementById('doTranslate').checked;
        const compress = document.getElementById('doCompress').checked;
        return translate && compress ? 'both' : translate ? 'translate' : compress ? 'optimise' : '';
    }
    function checkReady() {
        const mode = workflowMode();
        const profile = document.getElementById('optProfile').value === 'smallest' ? 'smallest file' : 'fast compression';
        document.getElementById('translationDefaults').textContent = mode === 'optimise' ? `Compress media · ${profile}` : `${selectedLangs.size} languages · ${document.getElementById('outputFormat').value.toUpperCase()} audio + subtitles${mode === 'both' ? ` + compressed source (${profile})` : ''}`;
        const btn = document.getElementById('submitBtn');
        const hint = document.getElementById('submitHint');
        const ready = uploadedFiles.length > 0 && mode && (mode === 'optimise' || selectedLangs.size > 0);
        document.getElementById('videoTranscripts').hidden = mode === 'optimise';
        btn.disabled = submitting || !ready;
        btn.textContent = mode === 'both' ? 'Translate & compress' : mode === 'optimise' ? 'Compress media' : 'Translate';
        if (!mode) hint.textContent = 'Select Translate, Compress, or both';
        else if (!uploadedFiles.length) hint.textContent = 'Select one or more videos to continue';
        else if (mode !== 'optimise' && selectedLangs.size === 0) hint.textContent = 'Select at least one language';
        else hint.textContent = `${uploadedFiles.length} video(s) selected · each gets a separate job`;
    }

    // ── Voice Mode Toggle ───────────────────────
    function onVoiceModeChange() {
        const mode = document.getElementById('voiceMode').value;
        const isMixed = mode === 'mixed';
        document.getElementById('maxSpeakersGroup').style.display = isMixed ? '' : 'none';
        document.getElementById('hfTokenGroup').style.display = isMixed ? '' : 'none';
    }

    // ── Submit Job ─────────────────────────────────
    document.getElementById('jobForm').addEventListener('submit', async (e) => {
        e.preventDefault();
        const btn = document.getElementById('submitBtn');
        btn.disabled = true;
        btn.textContent = 'Uploading...';

        submitting = true;
        const mode = workflowMode();
        const profile = document.getElementById('optProfile').value;
        const formData = new FormData();

        formData.append('target_langs', Array.from(selectedLangs).join(','));
        formData.append('source_lang', document.getElementById('sourceLang').value);
        formData.append('voice_mode', document.getElementById('voiceMode').value);
        formData.append('max_speakers', document.getElementById('maxSpeakers').value);
        formData.append('hf_token', document.getElementById('hfToken').value);
        formData.append('whisper_model', document.getElementById('whisperModel').value);
        formData.append('output_format', document.getElementById('outputFormat').value);
        formData.append('original_volume', document.getElementById('originalVolume').value);
        formData.append('remove_vocals', document.getElementById('removeVocals').checked);
        formData.append('translation_engine', document.getElementById('translationEngine').value);

        const pending = [...uploadedFiles];
        const settings = Array.from(formData.entries());
        const notice = document.getElementById('batchStatus');
        formData.append('workflow', mode === 'both' ? 'both' : 'translate');
        let accepted = 0;
        fileInput.disabled = true;
        try {
            for (const [index, file] of pending.entries()) {
                notice.textContent = `Uploading ${index + 1} of ${pending.length}: ${file.name}. Keep this page open until all uploads finish.`;
                const uploadId = await stageMedia(file, percent => { btn.textContent = `Uploading ${index + 1}/${pending.length} · ${percent}%`; });
                const data = new FormData();
                settings.forEach(([key,value]) => data.append(key,value));
                if (mode !== 'optimise' && transcriptFiles.has(file)) data.append('srt_file', transcriptFiles.get(file));
                data.append('upload_id',uploadId);
                data.append('workflow', mode === 'both' ? 'both' : 'translate');
                data.append('compression_profile',profile);
                data.append('profile',profile);
                const res = await fetch(mode === 'optimise' ? '/api/optimise' : '/api/jobs', {method:'POST',body:data});
                if (!res.ok) {
                    const error = await res.json();
                    await fetch(`/api/uploads/${uploadId}`,{method:'DELETE'}).catch(() => {});
                    throw new Error(error.detail || 'Could not queue video');
                }
                transcriptFiles.delete(file);
                accepted++;
                uploadedFiles = pending.slice(accepted);
                showSelectedFiles();
                currentOffset = 0;
                await loadJobs();
            }
            fileInput.value = '';
            clearSrt();
            notice.textContent = `${accepted} video(s) queued. GPU steps run in one shared queue; translation runs alongside them. You can leave once uploads are complete.`;
        } catch (error) {
            notice.textContent = `${accepted} of ${pending.length} queued. ${error.message}. Remaining videos stay selected for retry. Check the jobs table before retrying after a network error.`;
        } finally {
            submitting = false;
            fileInput.disabled = false;
            checkReady();
        }
    });

    // ── Jobs List (paginated + searchable) ───────
    let pollTimer = null;
    let currentOffset = 0;
    const PAGE_SIZE = 10;
    let currentSearch = '';
    let currentStatusFilter = '';
    let totalJobs = 0;
    let hasActiveJobs = false;

    // Debounced search
    let searchTimeout = null;
    document.getElementById('jobSearch').addEventListener('input', (e) => {
        clearTimeout(searchTimeout);
        searchTimeout = setTimeout(() => {
            currentSearch = e.target.value.trim();
            currentOffset = 0;
            loadJobs();
        }, 300);
    });

    document.getElementById('jobStatusFilter').addEventListener('change', (e) => {
        currentStatusFilter = e.target.value;
        currentOffset = 0;
        loadJobs();
    });

    function nextPage() {
        if (currentOffset + PAGE_SIZE < totalJobs) {
            currentOffset += PAGE_SIZE;
            loadJobs();
        }
    }
    function prevPage() {
        if (currentOffset > 0) {
            currentOffset = Math.max(0, currentOffset - PAGE_SIZE);
            loadJobs();
        }
    }

    async function loadJobs() {
        try {
            const params = new URLSearchParams({
                offset: currentOffset,
                limit: PAGE_SIZE,
            });
            if (currentSearch) params.set('search', currentSearch);
            if (currentStatusFilter) params.set('status', currentStatusFilter);

            const res = await fetch('/api/jobs?' + params.toString());
            const data = await res.json();
            if (!res.ok) throw new Error(data.detail || 'Could not load jobs');
            totalJobs = data.total;
            if (currentOffset >= totalJobs && currentOffset > 0) {
                currentOffset = Math.max(0, Math.ceil(totalJobs / PAGE_SIZE) - 1) * PAGE_SIZE;
                return loadJobs();
            }
            const oldTable = document.querySelector('.jobs-table-wrap');
            const tableScroll = oldTable ? {left:oldTable.scrollLeft,top:oldTable.scrollTop} : {left:0,top:0};
            const openLanguageLists = new Set(oldTable ? Array.from(oldTable.querySelectorAll('details[open][data-language-list]'), item => item.dataset.languageList) : []);
            renderJobs(data.jobs);
            const newTable = document.querySelector('.jobs-table-wrap');
            if (newTable) {
                newTable.querySelectorAll('details[data-language-list]').forEach(item => {item.open=openLanguageLists.has(item.dataset.languageList);});
                newTable.scrollLeft=tableScroll.left;newTable.scrollTop=tableScroll.top;
            }
            renderPagination();

            // Track active jobs for beforeunload warning + visible banner
            const activeJobs = data.jobs.filter(j => j.status === 'queued' || j.status === 'processing');
            hasActiveJobs = activeJobs.length > 0;
            const banner = document.getElementById('activeJobsBanner');
            const countEl = document.getElementById('activeJobsCount');
            if (hasActiveJobs) {
                banner.style.display = 'block';
                countEl.textContent = activeJobs.length === 1
                    ? '1 job in progress'
                    : `${activeJobs.length} jobs in progress`;
            } else {
                banner.style.display = 'none';
            }
            // If we're not on page 1 and filtering by active, there could be active jobs on other pages
            // So also check if any active exist (the API tells us via the jobs on current page)

            // Poll more frequently if any job is active
            clearInterval(pollTimer);
            pollTimer = setInterval(loadJobs, hasActiveJobs ? 3000 : 15000);
        } catch (err) {
            console.error('Failed to load jobs:', err);
            document.getElementById('jobsInfo').textContent = 'Could not refresh jobs. Please reload or sign in again.';
        }
    }

    function renderPagination() {
        const paginationDiv = document.getElementById('jobsPagination');
        if (totalJobs <= 0) {
            paginationDiv.style.display = 'none';
            return;
        }
        paginationDiv.style.display = 'flex';

        const page = Math.floor(currentOffset / PAGE_SIZE) + 1;
        const totalPages = Math.ceil(totalJobs / PAGE_SIZE);
        const start = currentOffset + 1;
        const end = Math.min(currentOffset + PAGE_SIZE, totalJobs);

        document.getElementById('jobsInfo').textContent = `Showing ${start}–${end} of ${totalJobs} jobs`;
        document.getElementById('pageInfo').textContent = `Page ${page} / ${totalPages}`;
        document.getElementById('prevPageBtn').disabled = currentOffset <= 0;
        document.getElementById('nextPageBtn').disabled = currentOffset + PAGE_SIZE >= totalJobs;
    }

    const expandedJobs = new Set();
    const retryRequests = new Set();
    async function retryFailed(jobId) {
        if (retryRequests.has(jobId)) return;
        retryRequests.add(jobId);
        try {
            const response=await fetch(`/api/jobs/${jobId}/retry`,{method:'POST'});
            const result=await response.json();
            if (!response.ok) throw new Error(result.detail || 'Could not retry failed work');
            await loadJobs();
        } catch(error) { alert(error.message); }
        finally { retryRequests.delete(jobId); }
    }
    function toggleFiles(jobId) {
        if (expandedJobs.has(jobId)) expandedJobs.delete(jobId); else expandedJobs.add(jobId);
        const row = document.getElementById('files-' + jobId);
        if (row) row.hidden = !expandedJobs.has(jobId);
        const button = document.querySelector(`[data-action="toggleFiles"][data-job-id="${jobId}"]`);
        if (button) button.setAttribute('aria-expanded', String(expandedJobs.has(jobId)));
    }
    function compressionValues(job) {
        if (!['optimise', 'combined'].includes(job.job_type)) return {reduction:'—', duration:'—', note:'Compression not requested'};
        if (['queued','processing'].includes(job.status) && job.compression_status !== 'completed') return {reduction:'Pending', duration:'Pending', note:''};
        const summary = job.compression_summary || job.progress || '';
        const savings = summary.match(/(\d+(?:\.\d+)?)% smaller/);
        const duration = summary.match(/Δdur\s*([+-]?\d+(?:\.\d+)?)s/);
        const kept = /kept original|original retained/i.test(summary);
        const failed = /compression failed/i.test(summary);
        const seconds = duration ? Number(duration[1]) : null;
        return {
            reduction:savings ? `${savings[1]}%` : kept ? '0%' : 'Not recorded',
            duration:seconds === null ? 'Not recorded' : seconds === 0 ? '0.000 s' : `${seconds > 0 ? '+' : ''}${seconds.toFixed(3)} s`,
            note:failed ? 'Compression failed' : kept ? 'Original kept: already smaller' : seconds === 0 ? 'Same duration as original' : ''
        };
    }
    function languageLabel(code) { return (LANGUAGES.find(language => language.code === code) || {}).name || code; }
    function jobWorkProgress(job, targets, completed, failed) {
        const active=['queued','processing'].includes(job.status);
        const running=active && job.status !== 'queued' ? (job.running_languages || {}) : {};
        const runningCodes=Object.keys(running);
        const retryPending=failed.filter(code => !runningCodes.includes(code));
        const waiting=targets.filter(code => !completed.includes(code) && !failed.includes(code) && !runningCodes.includes(code));
        const names=codes => codes.map(code => escapeHtml(languageLabel(code))).join(', ');
        const list=(label,codes) => !codes.length ? '' : ['Done','Waiting','Recovery pending'].includes(label) ? `<details class="language-progress-line" data-language-list="${escapeHtml(job.id+'-'+label)}"><summary>${label} (${codes.length})</summary>${names(codes)}</details>` : `<div class="language-progress-line"><strong>${label} (${codes.length}):</strong> ${names(codes)}</div>`;
        let html='';
        if (job.job_type !== 'optimise') {
            html+=`<div class="work-step"><strong>Translation · ${completed.length}/${targets.length} done</strong><progress max="${targets.length || 1}" value="${completed.length}" aria-label="Languages completed"></progress>`;
            if (runningCodes.length) html+=`<div class="language-progress-line"><strong>Running (${runningCodes.length}):</strong>${runningCodes.map(code => `<div>${escapeHtml(languageLabel(code))} <span>— ${escapeHtml(running[code])}</span></div>`).join('')}</div>`;
            else if(active && job.current_lang && ['translation_and_speech','retrying_failed'].includes(job.stage)) html+=list('In progress / scheduled',job.current_lang.split(',').filter(Boolean));
            html+=list('Done',completed)+list(active ? 'Recovery pending' : 'Needs retry',retryPending)+list('Waiting',waiting)+'</div>';
        }
        if (['optimise','combined'].includes(job.job_type)) {
            const state=job.compression_status || (job.status==='completed' ? 'completed' : 'queued');
            const percent=state==='completed' ? 100 : Math.max(0,Math.min(99,Number(job.compression_progress)||0));
            const text=state==='completed' ? 'Done · 100%' : state==='failed' ? (active ? 'Waiting for retry' : 'Needs retry') : state==='processing' ? (percent ? `${percent}% encoded` : 'Encoding / validating') : 'Waiting';
            html+=`<div class="work-step"><strong>Compression · ${text}</strong><progress max="100" value="${percent}" aria-label="Compression encoded percentage"></progress></div>`;
        }
        return html;
    }
    function renderJobs(jobs) {
        const container = document.getElementById('jobsList');
        if (!jobs.length) {
            container.innerHTML = '<div class="empty-state">No jobs match this view.</div>';
            return;
        }
        container.innerHTML = `<div class="jobs-table-wrap"><table class="jobs-table"><caption class="defaults-note">Recent jobs · newest first</caption><thead><tr><th scope="col">File name</th><th scope="col">Operation</th><th scope="col">Status and progress</th><th scope="col">File size reduced<small>Compared with original</small></th><th scope="col">File duration change<small>Compressed − original</small></th><th scope="col">Submitted</th><th scope="col">Downloads & actions</th></tr></thead><tbody>${jobs.map(job => {
            const optimise = job.job_type === 'optimise';
            const targets = (job.target_langs || '').split(',').filter(Boolean);
            const completed = (job.completed_langs || '').split(',').filter(Boolean);
            const failed = (job.failed_langs || '').split(',').filter(Boolean);
            const files = job.output_files || [];
            const active = ['processing','queued'].includes(job.status);
            const status = ['processing','queued','completed','partial','failed'].includes(job.status) ? job.status : 'unknown';
            const date = job.created_at ? new Date(/(?:Z|[+-]\d\d:\d\d)$/.test(job.created_at) ? job.created_at : job.created_at+'Z').toLocaleString() : '—';
            const displayName = job.filename || '';
            const backend = job.status === 'queued' ? 'Waiting for compute' : job.compute_backend === 'gpu' ? 'GPU' : job.compute_backend === 'gpu_requested' ? 'GPU requested' : 'No GPU stage recorded';
            const compression = compressionValues(job);
            const stageNames={queued:'Waiting in queue',preprocessing:'Transcription & vocal separation',ready_for_translation:'GPU steps complete · waiting for translation',translation_and_speech:'Translation & speech generation',retrying_failed:'Retrying failed languages',compressing:'Compressing source file',completed:'All requested steps complete',partial:'Some requested steps need retry',failed:'Processing stopped'};
            const stage=stageNames[job.stage] || (active ? 'Processing' : stageNames[job.status] || '');
            const retryButton=['partial','failed'].includes(job.status) ? `<button class="btn btn-sm btn-primary" data-action="retryFailed" data-job-id="${job.id}" ${job.retrying || retryRequests.has(job.id) ? 'disabled' : ''}>Retry failed only${failed.length ? ` (${failed.length})` : ''}</button>` : '';
            const progress = active ? job.progress || 'Waiting to start…' : optimise ? '' : `${completed.length}/${targets.length} languages complete${failed.length ? ` · ${failed.length} failed` : ''}`;
            const detailButton = `<button class="btn btn-sm" data-action="toggleFiles" data-job-id="${job.id}" aria-expanded="${expandedJobs.has(job.id)}" aria-controls="files-${job.id}">View details</button>`;
            const actions = files.length > 1 ? `<a class="btn btn-sm btn-download-all" href="/api/jobs/${job.id}/download-all" download>Download ZIP</a><button class="btn btn-sm" data-action="toggleFiles" data-job-id="${job.id}" aria-expanded="${expandedJobs.has(job.id)}" aria-controls="files-${job.id}">View details (${files.length} files)</button>` : files.length === 1 ? `<a class="btn btn-sm btn-download-all" href="${escapeHtml(files[0].url)}" download>Download · ${Number(files[0].size_mb)} MB</a>` : '<small>Not available yet</small>';
            const links = files.map(file => {
                const match = file.name.match(/__([a-z]+)\.(\w+)$/i);
                const language = match && LANGUAGES.find(l => l.code === match[1]);
                const label = match ? `${language ? language.name : match[1] === 'en' ? 'English' : match[1]} · ${match[2].toUpperCase()}` : file.name.includes('_compressed.') ? `Compressed source · ${file.name.split('.').pop().toUpperCase()}` : file.name;
                return `<a href="${escapeHtml(file.url)}" download title="${escapeHtml(file.name)}"><span>${escapeHtml(label)}</span><small>${Number(file.size_mb)} MB</small></a>`;
            }).join('');
            const detail = `<dl class="job-detail"><div><dt>Full file name</dt><dd>${escapeHtml(displayName)}</dd></div><div><dt>Submitted</dt><dd>${escapeHtml(date)}</dd></div><div><dt>Job ID</dt><dd>${escapeHtml(job.id)}</dd></div><div><dt>Status and progress</dt><dd>${escapeHtml(progress || job.status)}</dd></div><div><dt>Completed languages</dt><dd>${escapeHtml(completed.map(languageLabel).join(', ') || 'None yet')}</dd></div><div><dt>Failed languages</dt><dd>${escapeHtml(failed.map(languageLabel).join(', ') || 'None')}</dd></div></dl>`;
            return `<tr id="job-${job.id}"><td><span class="file-title">${escapeHtml(displayName)}</span></td><td>${optimise ? 'Compression only' : job.job_type === 'combined' ? 'Translation + compression' : 'Translation only'}${!optimise ? `<small>${targets.length} target languages</small>` : ''}<small>${backend}${optimise ? ` · ${job.compression_profile === 'fast' ? 'Fast' : 'Smallest file'}` : ''}</small></td><td><span class="status-badge status-${status}">${escapeHtml(job.status)}</span><small><strong>Stage:</strong> ${escapeHtml(stage)}</small><div class="progress-text">${escapeHtml(progress)}</div>${jobWorkProgress(job,targets,completed,failed)}${!active && job.error ? `<small style="color:var(--red)">${escapeHtml(job.error)}</small>` : ''}</td><td class="compression-result"><strong>${escapeHtml(compression.reduction)}</strong>${compression.note && !compression.note.includes('duration') ? `<small>${escapeHtml(compression.note)}</small>` : ''}</td><td class="compression-result"><span class="duration-value">${escapeHtml(compression.duration)}</span>${compression.note.includes('duration') ? `<small>${escapeHtml(compression.note)}</small>` : ''}</td><td>${escapeHtml(date)}</td><td><div class="table-actions">${retryButton}${actions}${files.length > 1 ? '' : detailButton}<button class="btn btn-sm btn-danger" data-action="deleteJob" data-job-id="${job.id}" aria-label="Delete ${escapeHtml(displayName)}">Delete</button></div></td></tr>${`<tr id="files-${job.id}" class="files-row" ${expandedJobs.has(job.id) ? '' : 'hidden'}><td colspan="7">${detail}<div class="files-grid">${links}</div></td></tr>`}`;
        }).join('')}</tbody></table></div>`;
    }

    async function refreshJob(jobId) {
        try {
            const res = await fetch(`/api/jobs/${jobId}`);
            if (res.ok) loadJobs();
        } catch (err) {}
    }

    async function downloadAll(jobId) {
        // Download all files as a single zip
        const a = document.createElement('a');
        a.href = `/api/jobs/${jobId}/download-all`;
        a.download = '';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
    }

    async function deleteJob(jobId) {
        if (!confirm('Delete this job and all its output files?')) return;
        try {
            const res = await fetch(`/api/jobs/${jobId}`, { method: 'DELETE' });
            if (res.ok) loadJobs();
            else alert('Failed to delete job');
        } catch (err) {
            alert('Error: ' + err.message);
        }
    }

    function escapeHtml(s) {
        if (!s) return '';
        const div = document.createElement('div');
        div.textContent = s;
        return div.innerHTML.replace(/"/g, '&quot;').replace(/'/g, '&#39;');
    }

    // ── Init ───────────────────────────────────────
    loadLanguages();
    loadJobs();

const actions = {retryFailed, clearSrt, toggleFiles, selectAllLangs, deselectAllLangs, prevPage, nextPage, downloadAll, deleteJob, refreshJob};
document.addEventListener('click', event => {
    const button = event.target.closest('[data-action]');
    if (button && actions[button.dataset.action]) actions[button.dataset.action](button.dataset.jobId);
});
document.getElementById('voiceMode').addEventListener('change', onVoiceModeChange);

document.getElementById('outputFormat').addEventListener('change', checkReady);

document.getElementById('doTranslate').addEventListener('change', checkReady);
document.getElementById('doCompress').addEventListener('change', checkReady);
document.getElementById('optProfile').addEventListener('change', checkReady);

function setTableExpanded(expanded) {
    document.getElementById('jobsCard').classList.toggle('table-expanded', expanded);
    document.body.classList.toggle('table-is-expanded', expanded);
    const button = document.getElementById('expandJobs');
    button.setAttribute('aria-expanded', String(expanded));
    button.textContent = expanded ? 'Close expanded table' : 'Expand table';
    const wrapper = document.querySelector('.jobs-table-wrap');
    if (wrapper) wrapper.scrollLeft = 0;
}
document.getElementById('expandJobs').addEventListener('click', () => setTableExpanded(!document.getElementById('jobsCard').classList.contains('table-expanded')));
document.addEventListener('keydown', event => { if (event.key === 'Escape') setTableExpanded(false); });

window.addEventListener('beforeunload', event => { if (submitting) { event.preventDefault(); event.returnValue = ''; } });
