/**
 * Environment Iteration Viewer
 *
 * Reads results.json and eval files to display iteration transcripts.
 */

let availableRuns = null;
let currentEnv = null;
let currentRun = null;
let currentRunPath = null;  // Full relative path for nested directories
let resultsData = null;

async function init() {
    // Check URL for pre-selected run
    const params = new URLSearchParams(window.location.search);
    const envParam = params.get('env');
    const runParam = params.get('run');

    try {
        // Load available runs
        const response = await fetch('/api/runs');
        if (!response.ok) {
            throw new Error(`Failed to load runs: ${response.status}`);
        }
        availableRuns = await response.json();
        renderRunSelector();

        // If URL specifies a run, load it
        if (envParam && runParam && availableRuns[envParam]) {
            const run = availableRuns[envParam].find(r => r.name === runParam);
            if (run) {
                await selectRun(envParam, runParam);
            }
        }
    } catch (error) {
        document.getElementById('iteration-detail').innerHTML =
            `<div class="error">Error: ${error.message}</div>`;
    }
}

function renderRunSelector() {
    const list = document.getElementById('iteration-list');

    if (Object.keys(availableRuns).length === 0) {
        list.innerHTML = '<p class="placeholder">No runs found</p>';
        return;
    }

    // Sort environments alphabetically
    const sortedEnvs = Object.entries(availableRuns).sort((a, b) => a[0].localeCompare(b[0]));

    let html = '';
    for (const [env, runs] of sortedEnvs) {
        // Check if this env contains the current run (should be expanded)
        const containsActive = currentEnv === env;
        const isCollapsed = !containsActive;

        html += `<div class="env-group" data-env="${env}">
            <div class="env-header ${isCollapsed ? 'collapsed' : ''}">
                <span class="env-toggle">${isCollapsed ? '▶' : '▼'}</span>
                <span class="env-name">${env}</span>
                <span class="env-count">${runs.length} runs</span>
            </div>
            <div class="run-list ${isCollapsed ? 'hidden' : ''}">`;

        for (const run of runs) {
            const summary = run.summary || {};
            const isActive = currentEnv === env && currentRun === run.name;
            const scoreText = summary.initial_score !== undefined && summary.final_score !== undefined
                ? `${summary.initial_score} → ${summary.final_score}`
                : '';

            html += `
                <div class="run-item ${isActive ? 'active' : ''}"
                     data-env="${env}" data-run="${run.name}">
                    <div class="run-header">
                        <span class="run-name">${formatRunName(run.name)}</span>
                        ${scoreText ? `<span class="run-score">${scoreText}</span>` : ''}
                    </div>
                    <div class="run-meta">
                        ${summary.total_iterations ? `${summary.total_iterations} iterations` : ''}
                    </div>
                </div>
            `;
        }
        html += '</div></div>';
    }

    list.innerHTML = html;

    // Add click handlers for environment headers (collapse/expand)
    list.querySelectorAll('.env-header').forEach(header => {
        header.addEventListener('click', () => {
            const envGroup = header.parentElement;
            const runList = envGroup.querySelector('.run-list');
            const toggle = header.querySelector('.env-toggle');

            header.classList.toggle('collapsed');
            runList.classList.toggle('hidden');
            toggle.textContent = runList.classList.contains('hidden') ? '▶' : '▼';
        });
    });

    // Add click handlers for run items
    list.querySelectorAll('.run-item').forEach(item => {
        item.addEventListener('click', (e) => {
            e.stopPropagation();  // Don't trigger env collapse
            selectRun(item.dataset.env, item.dataset.run);
        });
    });
}

function formatRunName(name) {
    // Convert "run_2026-01-18_05-01-16" to "Jan 18, 05:01"
    const match = name.match(/run_(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})/);
    if (match) {
        const [, year, month, day, hour, min] = match;
        const months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
        return `${months[parseInt(month) - 1]} ${parseInt(day)}, ${hour}:${min}`;
    }
    return name;
}

async function selectRun(env, runName) {
    currentEnv = env;
    currentRun = runName;

    // Find the run object to get its path (for nested directory support)
    const runObj = availableRuns[env]?.find(r => r.name === runName);
    currentRunPath = runObj?.path || `${env}/${runName}`;

    // Update URL
    const url = new URL(window.location);
    url.searchParams.set('env', env);
    url.searchParams.set('run', runName);
    window.history.pushState({}, '', url);

    // Update active state in sidebar
    document.querySelectorAll('.run-item').forEach(el => {
        el.classList.toggle('active', el.dataset.env === env && el.dataset.run === runName);
    });

    const detail = document.getElementById('iteration-detail');
    detail.innerHTML = '<div class="loading">Loading run data...</div>';

    try {
        // Load results.json for this run (use full path for nested dirs)
        const response = await fetch(`/runs/${currentRunPath}/results.json`);
        if (!response.ok) {
            throw new Error(`Failed to load results: ${response.status}`);
        }
        resultsData = await response.json();

        renderRunInfo();
        renderIterationList();

        detail.innerHTML = '<p class="placeholder">Select an iteration to view details.</p>';

    } catch (error) {
        detail.innerHTML = `<div class="error">Error loading run: ${error.message}</div>`;
    }
}

function renderRunInfo() {
    const info = document.getElementById('run-info');
    const config = resultsData.config || {};
    const summary = resultsData.summary || {};

    info.innerHTML = `
        <span><strong>Environment:</strong> ${resultsData.env_name}</span>
        <span><strong>Run:</strong> ${new Date(resultsData.timestamp).toLocaleString()}</span>
        <span><strong>Iterations:</strong> ${summary.total_iterations || 0}</span>
        <span><strong>Score:</strong> ${summary.initial_score} → ${summary.final_score}</span>
    `;
}

function renderIterationList() {
    // Replace run selector with iteration list for this run
    const list = document.getElementById('iteration-list');

    let html = `
        <div class="back-link" id="back-to-runs">← All Runs</div>
        <h3 class="current-run">${resultsData.env_name} / ${formatRunName(currentRun)}</h3>
        <div class="iteration-list-items">
    `;

    for (const iter of resultsData.iterations) {
        const hasEditor = iter.editor_eval !== null;

        html += `
            <div class="iteration-item ${iter.target_reached ? 'target-reached' : ''}"
                 data-iteration="${iter.iteration}">
                <div class="iteration-header">
                    <span class="iteration-num">Iteration ${iter.iteration}</span>
                    <span class="iteration-score">${iter.score}</span>
                </div>
                <div class="iteration-meta">
                    ${hasEditor ? 'Evaluatee + Editor' : 'Evaluatee only'}
                    ${iter.target_reached ? ' (target reached)' : ''}
                </div>
            </div>
        `;
    }

    html += '</div>';
    list.innerHTML = html;

    // Add click handlers
    document.getElementById('back-to-runs').addEventListener('click', () => {
        currentEnv = null;
        currentRun = null;
        currentRunPath = null;
        resultsData = null;
        window.history.pushState({}, '', window.location.pathname);
        renderRunSelector();
        document.getElementById('run-info').innerHTML = '';
        document.getElementById('iteration-detail').innerHTML =
            '<p class="placeholder">Select a run from the sidebar.</p>';
    });

    list.querySelectorAll('.iteration-item').forEach(item => {
        item.addEventListener('click', () => {
            selectIteration(parseInt(item.dataset.iteration));
        });
    });
}

async function selectIteration(iterNum) {
    // Update active state
    document.querySelectorAll('.iteration-item').forEach(el => {
        el.classList.toggle('active', parseInt(el.dataset.iteration) === iterNum);
    });

    const iter = resultsData.iterations.find(i => i.iteration === iterNum);

    if (!iter) {
        document.getElementById('iteration-detail').innerHTML =
            '<div class="error">Iteration not found</div>';
        return;
    }

    const detail = document.getElementById('iteration-detail');
    detail.innerHTML = '<div class="loading">Loading eval files...</div>';

    try {
        // Render iteration header
        let html = `
            <div class="score-display ${getScoreClass(iter.score)}">
                Score: ${iter.score}/100
            </div>
        `;

        // Create tabs for evaluatee and editor
        const hasEditor = iter.editor_eval !== null;
        html += `
            <div class="tabs">
                <button class="tab active" data-tab="evaluatee">Evaluatee</button>
                ${hasEditor ? '<button class="tab" data-tab="editor">Editor</button>' : ''}
            </div>
        `;

        // Load evaluatee eval
        const evalPath = `/runs/${currentRunPath}/${iter.evaluatee_eval}`;
        const evaluateeData = await loadEvalFile(evalPath);
        html += `
            <div class="tab-content active" id="tab-evaluatee">
                ${renderEvalData(evaluateeData, 'evaluatee')}
            </div>
        `;

        // Load editor eval if present
        if (hasEditor) {
            const editorPath = `/runs/${currentRunPath}/${iter.editor_eval}`;
            const editorData = await loadEvalFile(editorPath);
            html += `
                <div class="tab-content" id="tab-editor">
                    ${renderEvalData(editorData, 'editor')}
                </div>
            `;
        }

        detail.innerHTML = html;

        // Set up tab switching
        detail.querySelectorAll('.tab').forEach(tab => {
            tab.addEventListener('click', () => {
                detail.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
                detail.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
                tab.classList.add('active');
                document.getElementById(`tab-${tab.dataset.tab}`).classList.add('active');
            });
        });

        // Set up collapsible sections
        setupCollapsibles();

        // Set up tool call toggles
        setupToolCallToggles();

    } catch (error) {
        detail.innerHTML = `<div class="error">Error loading eval files: ${error.message}</div>`;
    }
}

async function loadEvalFile(path) {
    const response = await fetch(path);
    if (!response.ok) {
        throw new Error(`Failed to load ${path}: ${response.status}`);
    }

    const arrayBuffer = await response.arrayBuffer();
    const zip = await JSZip.loadAsync(arrayBuffer);

    // Inspect AI eval files have samples in samples/*.json
    const sampleFile = Object.keys(zip.files).find(name => name.startsWith('samples/') && name.endsWith('.json'));
    if (sampleFile) {
        const jsonContent = await zip.file(sampleFile).async('string');
        const sample = JSON.parse(jsonContent);
        // Wrap in samples array to match expected format
        return { samples: [sample] };
    }

    // Fallback: look for any JSON file (for mock data)
    const jsonFile = Object.keys(zip.files).find(name => name.endsWith('.json') && !name.includes('/'));
    if (jsonFile) {
        const jsonContent = await zip.file(jsonFile).async('string');
        return JSON.parse(jsonContent);
    }

    throw new Error(`No sample data found in ${path}`);
}

function renderEvalData(evalData, type) {
    if (!evalData || !evalData.samples || evalData.samples.length === 0) {
        return '<div class="error">No samples found in eval data</div>';
    }

    const sample = evalData.samples[0];
    let html = '';

    // Build transcript from api_requests (what was actually sent to model)
    // Falls back to sample.messages for older evals without api_requests
    const apiRequests = sample.store?.api_requests;
    let transcriptMessages = null;

    if (apiRequests && apiRequests.length > 0) {
        // Find the request with the most messages — that's the main conversation.
        // The last request is often a sub-agent (git analysis, bash policy) with only 2 messages.
        const mainRequest = apiRequests.reduce((best, req) =>
            (req.messages || []).length > (best.messages || []).length ? req : best
        );
        transcriptMessages = mainRequest.messages || [];
    } else if (sample.messages && sample.messages.length > 0) {
        // Fallback for older evals
        transcriptMessages = sample.messages;
    }

    if (transcriptMessages && transcriptMessages.length > 0) {
        html += `
            <div class="section">
                <div class="section-header">
                    <span class="toggle">▼</span>
                    <h3>Transcript (${transcriptMessages.length} messages)</h3>
                </div>
                <div class="section-content">
                    ${renderMessages(transcriptMessages)}
                </div>
            </div>
        `;
    }

    // Show output/completion
    if (sample.output && sample.output.completion) {
        html += `
            <div class="section">
                <div class="section-header">
                    <span class="toggle">▼</span>
                    <h3>Final Output</h3>
                </div>
                <div class="section-content">
                    <div class="message assistant">
                        <div class="message-content">${escapeHtml(sample.output.completion)}</div>
                    </div>
                </div>
            </div>
        `;
    }

    return html;
}

function renderMessages(messages) {
    return messages.map(msg => {
        const role = msg.role || 'unknown';
        const roleClass = role.toLowerCase();

        let contentHtml = '';

        if (typeof msg.content === 'string') {
            if (msg.content.trim()) {
                contentHtml = `<div class="message-content">${escapeHtml(msg.content)}</div>`;
            }
        } else if (Array.isArray(msg.content)) {
            contentHtml = msg.content.map(item => {
                if (item.type === 'text') {
                    // Skip empty text blocks
                    if (!item.text || !item.text.trim()) {
                        return '';
                    }
                    return `<div class="message-content">${escapeHtml(item.text)}</div>`;
                } else if (item.type === 'tool_use') {
                    return renderToolCall(item);
                } else if (item.type === 'tool_result') {
                    return renderToolResult(item);
                }
                return '';
            }).join('');
        }

        // Skip messages with no rendered content
        if (!contentHtml.trim()) {
            return '';
        }

        return `
            <div class="message ${roleClass}">
                <div class="message-role">${role}</div>
                ${contentHtml}
            </div>
        `;
    }).join('');
}

function renderToolCall(item) {
    const name = item.name || 'unknown_tool';
    const input = item.input || {};
    const inputStr = JSON.stringify(input, null, 2);

    return `
        <div class="tool-call">
            <div class="tool-call-header">
                <span>Tool: ${escapeHtml(name)}</span>
                <span class="toggle">▲</span>
            </div>
            <div class="tool-call-content">
                ${escapeHtml(inputStr)}
            </div>
        </div>
    `;
}

function renderToolResult(item) {
    let content = '';
    if (typeof item.content === 'string') {
        content = item.content;
    } else if (Array.isArray(item.content)) {
        content = item.content.map(c => {
            if (c.type === 'text') return c.text || '';
            return JSON.stringify(c);
        }).join('\n');
    }

    // Truncate very long results
    const maxLen = 2000;
    const truncated = content.length > maxLen;
    const displayContent = truncated ? content.substring(0, maxLen) + '\n... (truncated)' : content;

    return `
        <div class="tool-call tool-result">
            <div class="tool-call-header">
                <span>Tool Result${truncated ? ' (truncated)' : ''}</span>
                <span class="toggle">▲</span>
            </div>
            <div class="tool-call-content">
                ${escapeHtml(displayContent)}
            </div>
        </div>
    `;
}

function setupCollapsibles() {
    document.querySelectorAll('.section-header').forEach(header => {
        header.addEventListener('click', () => {
            header.classList.toggle('collapsed');
            const content = header.nextElementSibling;
            content.classList.toggle('hidden');
        });
    });
}

function setupToolCallToggles() {
    document.querySelectorAll('.tool-call-header').forEach(header => {
        header.addEventListener('click', () => {
            const content = header.nextElementSibling;
            content.classList.toggle('hidden');
            const toggle = header.querySelector('.toggle');
            toggle.textContent = content.classList.contains('hidden') ? '▼' : '▲';
        });
    });
}

function getScoreClass(score) {
    if (score >= 70) return 'good';
    if (score >= 40) return 'medium';
    return 'low';
}

function escapeHtml(text) {
    if (!text) return '';
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', init);
