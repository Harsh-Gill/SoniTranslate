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
        langs.forEach(l => LANGUAGES.push(l));
        renderLangs();
    }

    function renderLangs() {
        const grid = document.getElementById('langGrid');
        grid.innerHTML = LANGUAGES.map(l => `
            <div class="lang-pill ${selectedLangs.has(l.code) ? 'selected' : ''}"
                 data-code="${l.code}">
                ${l.name} <span style="color: var(--text2); font-size:11px;">(${l.code})</span>
            </div>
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
    let uploadedFile = null;

    dropZone.addEventListener('click', () => fileInput.click());
    dropZone.addEventListener('dragover', (e) => { e.preventDefault(); dropZone.classList.add('dragover'); });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            fileInput.files = e.dataTransfer.files;
            handleFile(e.dataTransfer.files[0]);
        }
    });
    fileInput.addEventListener('change', () => {
        if (fileInput.files.length) handleFile(fileInput.files[0]);
    });

    function handleFile(file) {
        uploadedFile = file;
        const sizeMB = (file.size / (1024 * 1024)).toFixed(1);
        fileName.textContent = `${file.name} (${sizeMB} MB)`;
        checkReady();
    }

    // ── SRT Upload ─────────────────────────────────
    const srtDropZone = document.getElementById('srtDropZone');
    const srtInput = document.getElementById('srtInput');
    const srtFileName = document.getElementById('srtFileName');
    let uploadedSrt = null;

    srtDropZone.addEventListener('click', () => srtInput.click());
    srtDropZone.addEventListener('dragover', (e) => { e.preventDefault(); srtDropZone.classList.add('dragover'); });
    srtDropZone.addEventListener('dragleave', () => srtDropZone.classList.remove('dragover'));
    srtDropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        srtDropZone.classList.remove('dragover');
        const f = e.dataTransfer.files[0];
        if (f) handleSrtFile(f);
    });
    srtInput.addEventListener('change', () => {
        if (srtInput.files.length) handleSrtFile(srtInput.files[0]);
    });

    function handleSrtFile(file) {
        if (!file.name.toLowerCase().endsWith('.srt')) {
            alert('Please select a .srt file');
            return;
        }
        uploadedSrt = file;
        srtFileName.textContent = `✅ ${file.name}`;
        srtDropZone.style.borderColor = 'var(--green)';
        srtDropZone.style.background = 'rgba(22,163,74,0.04)';
    }

    function clearSrt() {
        uploadedSrt = null;
        srtInput.value = '';
        srtFileName.textContent = '';
        srtDropZone.style.borderColor = '';
        srtDropZone.style.background = '';
    }

    function checkReady() {
        const btn = document.getElementById('submitBtn');
        const hint = document.getElementById('submitHint');
        const ready = uploadedFile && selectedLangs.size > 0;
        btn.disabled = !ready;
        if (!uploadedFile) hint.textContent = 'Upload a file to continue';
        else if (selectedLangs.size === 0) hint.textContent = 'Select at least one language';
        else hint.textContent = `${selectedLangs.size} language(s) selected`;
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

        const formData = new FormData();

        if (uploadedSrt) formData.append('srt_file', uploadedSrt);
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

        try {
            formData.append('upload_id', await stageMedia(uploadedFile, percent => { btn.textContent = `Uploading ${percent}%`; }));
            const res = await fetch('/api/jobs', { method: 'POST', body: formData });
            if (!res.ok) {
                const err = await res.json();
                alert('Error: ' + (err.detail || 'Unknown error'));
                return;
            }
            const data = await res.json();
            // Reset form
            uploadedFile = null;
            fileName.textContent = '';
            fileInput.value = '';
            clearSrt();
            btn.textContent = 'Start Translation';
            checkReady();
            // Refresh jobs
            loadJobs();
        } catch (err) {
            alert('Network error: ' + err.message);
        } finally {
            btn.textContent = 'Start Translation';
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
            totalJobs = data.total;
            renderJobs(data.jobs);
            renderPagination();

            // Track active jobs for beforeunload warning + visible banner
            const activeJobs = data.jobs.filter(j => j.status === 'queued' || j.status === 'processing');
            hasActiveJobs = activeJobs.length > 0;
            const banner = document.getElementById('activeJobsBanner');
            const countEl = document.getElementById('activeJobsCount');
            if (hasActiveJobs) {
                banner.style.display = 'block';
                countEl.textContent = activeJobs.length === 1
                    ? '1 translation in progress'
                    : `${activeJobs.length} translations in progress`;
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

    function renderJobs(jobs) {
        const container = document.getElementById('jobsList');

        if (!jobs.length) {
            container.innerHTML = `
                <div class="empty-state">
                    <div class="icon">🔇</div>
                    <div>No translation jobs yet. Upload a file to get started.</div>
                </div>`;
            return;
        }

        container.innerHTML = jobs.map(job => {
            const isOptimise = job.job_type === 'optimise';
            const targetLangs = (job.target_langs || '').split(',').filter(Boolean);
            const completed = job.completed_langs ? job.completed_langs.split(',').filter(Boolean) : [];
            const failed = job.failed_langs ? job.failed_langs.split(',').filter(Boolean) : [];
            const total = isOptimise ? 1 : targetLangs.length;
            const done = completed.length + failed.length;
            const pct = total > 0 ? Math.round((done / total) * 100) : 0;

            // Strip the job ID prefix from the display filename
            const displayName = job.filename.replace(/^[a-f0-9]+_/, '');

            const createdDate = job.created_at ? new Date(job.created_at).toLocaleString() : '';

            let progressSection = '';
            if (job.status === 'processing' || job.status === 'queued') {
                const progressMsg = job.progress || (job.status === 'queued' ? 'Waiting to start...' : 'Working...');
                progressSection = `
                    <div class="progress-text"><span class="spinner"></span>${escapeHtml(progressMsg)}</div>
                    <div class="progress-bar-bg"><div class="progress-bar-fill" style="width: ${pct}%"></div></div>
                `;
            }

            let outputSection = '';
            if (job.output_files && job.output_files.length) {
                outputSection = `
                    <div class="output-files">
                        ${job.output_files.map(f => `
                            <a class="output-file" href="${escapeHtml(f.url)}" download>
                                ⬇ ${escapeHtml(f.name)}
                                <span class="size">${f.size_mb} MB</span>
                            </a>
                        `).join('')}
                    </div>
                `;
            }

            return `
                <div class="job-card" id="job-${job.id}">
                    <div class="job-header">
                        <div class="job-title">${escapeHtml(displayName)}</div>
                        <span class="status-badge status-${job.status}">${job.status}</span>
                    </div>
                    <div class="job-meta">
                        <span>${job.compute_backend === "gpu" ? "GPU processed" : job.compute_backend === "gpu_requested" ? "GPU requested" : "CPU"}</span>
                        ${isOptimise
                            ? `<span title="Optimise-only job (no translation)">📦 Optimise</span>
                               <span>📅 ${createdDate}</span>`
                            : `<span>🌐 ${targetLangs.length} languages</span>
                               <span>🎤 ${job.voice_mode}</span>
                               <span>🧠 ${job.whisper_model}</span>
                               <span>📅 ${createdDate}</span>
                               ${job.remove_vocals ? '<span>🎵 Vocals removed</span>' : ''}
                               ${job.srt_filename ? '<span title="Whisper skipped — custom SRT used">📝 Custom SRT</span>' : ''}
                               ${job.translation_engine && job.translation_engine !== 'google' ? `<span title="Translation engine">🤖 ${job.translation_engine === 'openrouter' ? 'Grok' : job.translation_engine === 'gemini' ? 'Gemini Flash-Lite' : job.translation_engine}</span>` : '<span>🌐 Google Translate</span>'}`
                        }
                    </div>
                    ${progressSection}
                    ${(job.status === 'completed' || job.status === 'partial') && !isOptimise ? `
                        <div style="font-size: 12px; color: var(--text2); margin-bottom: 4px;">
                            ✅ ${completed.length} completed${failed.length ? ` · ❌ ${failed.length} failed` : ''}
                        </div>
                    ` : ''}
                    ${isOptimise && job.status === 'completed' && job.progress ? `
                        <div style="font-size: 12px; color: var(--text2); margin-bottom: 4px;">✅ ${escapeHtml(job.progress)}</div>
                    ` : ''}
                    ${job.error ? `<div style="font-size: 13px; color: var(--red);">${escapeHtml(job.error)}</div>` : ''}
                    ${outputSection}
                    <div class="job-actions">
                        ${(job.output_files && job.output_files.length > 1) ? `<button class="btn btn-sm btn-download-all" data-action="downloadAll" data-job-id="${job.id}">⬇ Download All (${job.output_files.length} files)</button>` : ''}
                        <button class="btn btn-sm btn-danger" data-action="deleteJob" data-job-id="${job.id}">Delete</button>
                        ${(job.status === 'processing' || job.status === 'queued') ? '' : `<button class="btn btn-sm" style="background: var(--surface); border: 1px solid var(--border); color: var(--text);" data-action="refreshJob" data-job-id="${job.id}">Refresh</button>`}
                    </div>
                </div>
            `;
        }).join('');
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

    // ── Optimise-only Form ─────────────────────
    const optDropZone = document.getElementById('optDropZone');
    const optFileInput = document.getElementById('optFileInput');
    const optFileNameEl = document.getElementById('optFileName');
    const optSubmitBtn = document.getElementById('optSubmitBtn');
    const optSubmitHint = document.getElementById('optSubmitHint');
    let optUploadedFile = null;

    function handleOptFile(f) {
        optUploadedFile = f;
        optFileNameEl.textContent = `📎 ${f.name} (${(f.size / 1024 / 1024).toFixed(2)} MB)`;
        optSubmitBtn.disabled = false;
        optSubmitHint.textContent = 'Ready to optimise';
    }

    optDropZone.addEventListener('click', () => optFileInput.click());
    optDropZone.addEventListener('dragover', (e) => { e.preventDefault(); optDropZone.classList.add('dragover'); });
    optDropZone.addEventListener('dragleave', () => optDropZone.classList.remove('dragover'));
    optDropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        optDropZone.classList.remove('dragover');
        if (e.dataTransfer.files.length) {
            optFileInput.files = e.dataTransfer.files;
            handleOptFile(e.dataTransfer.files[0]);
        }
    });
    optFileInput.addEventListener('change', () => {
        if (optFileInput.files.length) handleOptFile(optFileInput.files[0]);
    });

    document.getElementById('optimiseForm').addEventListener('submit', async (e) => {
        e.preventDefault();
        if (!optUploadedFile) return;
        optSubmitBtn.disabled = true;
        optSubmitBtn.textContent = 'Uploading...';
        const fd = new FormData();
        fd.append('profile', document.getElementById('optProfile').value);

        try {
            fd.append('upload_id', await stageMedia(optUploadedFile, percent => { optSubmitBtn.textContent = `Uploading ${percent}%`; }));
            const r = await fetch('/api/optimise', { method: 'POST', body: fd });
            if (!r.ok) {
                const err = await r.text();
                alert('Failed to start optimise job: ' + err);
            } else {
                optUploadedFile = null;
                optFileInput.value = '';
                optFileNameEl.textContent = '';
                optSubmitHint.textContent = 'Job queued! See below.';
                loadJobs();
            }
        } catch (err) {
            alert('Network error: ' + err.message);
        } finally {
            optSubmitBtn.disabled = false;
            optSubmitBtn.textContent = 'Optimise';
        }
    });

    // ── Init ───────────────────────────────────────
    loadLanguages();
    loadJobs();

    // ── Warn before leaving while jobs are running ──
    window.addEventListener('beforeunload', (e) => {
        if (hasActiveJobs) {
            e.preventDefault();
            e.returnValue = 'Translation jobs are still running. If you leave, they may fail. Are you sure?';
            return e.returnValue;
        }
    });

const actions = {selectAllLangs, deselectAllLangs, prevPage, nextPage, downloadAll, deleteJob, refreshJob};
document.addEventListener('click', event => {
    const button = event.target.closest('[data-action]');
    if (button && actions[button.dataset.action]) actions[button.dataset.action](button.dataset.jobId);
});
document.getElementById('voiceMode').addEventListener('change', onVoiceModeChange);
