/* Research_IQ Frontend Controller */

const state = {
  runId: null,
  filename: null,
  isSample: false,
  analyses: null,
  readiness: null,
  activeTab: 'citation',
  chatHistory: [],
  settings: {
    semanticScholarKey: localStorage.getItem('riq_s2_key') || '',
    geminiKey: localStorage.getItem('riq_gemini_key') || '',
    openaiKey: localStorage.getItem('riq_openai_key') || '',
    verifyOnline: localStorage.getItem('riq_verify_online') !== 'false',
  },
};

const $ = (id) => document.getElementById(id);

function esc(str) {
  if (str === null || str === undefined) return '';
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function severityPill(sev) {
  const s = String(sev || '').toUpperCase();
  if (s === 'HIGH' || s === 'BAD' || s === 'WEAK') return `<span class="pill pill-bad">${esc(sev)}</span>`;
  if (s === 'MEDIUM' || s === 'NEEDS IMPROVEMENT' || s === 'SATISFACTORY') return `<span class="pill pill-warn">${esc(sev)}</span>`;
  if (s === 'LOW' || s === 'GOOD' || s === 'PASS' || s === 'VERIFIED') return `<span class="pill pill-good">${esc(sev)}</span>`;
  return `<span class="pill pill-neutral">${esc(sev || 'N/A')}</span>`;
}

function downloadUrl(artifact) {
  return `/api/download/${encodeURIComponent(state.runId)}/${encodeURIComponent(artifact)}`;
}

function renderStrengthsWeaknesses(d) {
  const strengths = d?.strengths || [];
  const weaknesses = d?.weaknesses || [];
  if (!strengths.length && !weaknesses.length) return '';
  return `
    <div class="grid-2" style="margin-top: 18px;">
      <div class="card sw-card sw-strengths">
        <div class="card-title" style="color: var(--good-text);">Strengths</div>
        <ul class="sw-list">
          ${strengths.map((s) => `<li>${esc(s)}</li>`).join('') || '<li class="muted">None recorded.</li>'}
        </ul>
      </div>
      <div class="card sw-card sw-weaknesses">
        <div class="card-title" style="color: var(--bad-text);">Weaknesses</div>
        <ul class="sw-list">
          ${weaknesses.map((w) => `<li>${esc(w)}</li>`).join('') || '<li class="muted">None recorded.</li>'}
        </ul>
      </div>
    </div>
  `;
}

function rerunBtnHtml(tabKey) {
  if (!state.runId || state.isSample) return '';
  return `<button class="btn btn-ghost btn-sm" type="button" onclick="rerunTab('${tabKey}')">Re-run Tab</button>`;
}

async function rerunTab(tabKey) {
  if (!state.runId || state.isSample) return;
  const panelMap = {
    citation: 'citation',
    grammar: 'grammar',
    novelty: 'novelty',
    plagiarism: 'plagiarism',
    technical_review: 'technical',
    quality: 'quality',
  };
  const panel = $(`panel-${panelMap[tabKey]}`);
  if (panel) {
    panel.innerHTML = `<div class="loading-card"><div class="spinner"></div><h3>Re-running ${esc(tabKey.replace('_', ' '))}…</h3></div>`;
  }
  try {
    const res = await fetch(`/api/analyze/${encodeURIComponent(state.runId)}/${encodeURIComponent(tabKey)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        semantic_scholar_key: state.settings.semanticScholarKey || null,
        verify_citations_online: state.settings.verifyOnline,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Re-run failed.');
    state.analyses[tabKey] = data.result;
    state.readiness = data.readiness;
    if (state.readiness) {
      $('readinessScoreBadge').textContent = `${state.readiness.overall_readiness_score}%`;
      $('readinessVerdict').textContent = state.readiness.verdict;
    }
    updateTabPills();
    if (tabKey === 'citation') renderCitationTab();
    else if (tabKey === 'grammar') renderGrammarTab();
    else if (tabKey === 'novelty') renderNoveltyTab();
    else if (tabKey === 'plagiarism') renderPlagiarismTab();
    else if (tabKey === 'technical_review') renderTechnicalTab();
    else if (tabKey === 'quality') renderQualityTab();
    renderChatbotTab();
  } catch (err) {
    alert('Re-run error: ' + err.message);
  }
}

/* Tab Switching */
document.querySelectorAll('.tab-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    const tab = btn.dataset.tab;
    switchTab(tab);
  });
});

function switchTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll('.tab-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.tab === tab);
  });
  document.querySelectorAll('.tab-panel').forEach((p) => {
    p.classList.toggle('active', p.id === `panel-${tab}`);
  });
}

/* File Upload & Drag/Drop */
$('paperFileInput').addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (file) analyzeFile(file);
  e.target.value = '';
});

const dropZone = $('dropZone');
['dragenter', 'dragover'].forEach((evt) => {
  dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropZone.classList.add('drag-over');
  });
});
['dragleave', 'drop'].forEach((evt) => {
  dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
  });
});
dropZone.addEventListener('drop', (e) => {
  const file = e.dataTransfer.files[0];
  if (file) analyzeFile(file);
});

async function analyzeFile(file) {
  $('emptyState').classList.add('hidden');
  $('tabPanels').classList.add('hidden');
  $('loadingState').classList.remove('hidden');
  $('loadingSubtitle').textContent = `Analyzing "${file.name}" across all 6 pre-publication modules…`;

  const form = new FormData();
  form.append('file', file);
  form.append('semantic_scholar_key', state.settings.semanticScholarKey);
  form.append('verify_citations_online', state.settings.verifyOnline ? 'true' : 'false');

  try {
    const res = await fetch('/api/analyze', { method: 'POST', body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || 'Analysis failed.');
    applyRunPayload(data);
  } catch (err) {
    alert('Error analyzing paper: ' + err.message);
    $('loadingState').classList.add('hidden');
    if (!state.analyses) $('emptyState').classList.remove('hidden');
    else $('tabPanels').classList.remove('hidden');
  }
}

/* Load Sample (.pkl) */
$('btnSample').addEventListener('click', loadSample);
$('btnSampleHero').addEventListener('click', loadSample);

async function loadSample() {
  $('emptyState').classList.add('hidden');
  $('tabPanels').classList.add('hidden');
  $('loadingState').classList.remove('hidden');
  $('loadingSubtitle').textContent = 'Loading pre-analyzed .pkl datasets and 6-tab benchmark…';

  try {
    const res = await fetch('/api/sample');
    const data = await res.json();
    applyRunPayload(data);
  } catch (err) {
    alert('Error loading sample: ' + err.message);
    $('loadingState').classList.add('hidden');
    $('emptyState').classList.remove('hidden');
  }
}

function applyRunPayload(data) {
  state.runId = data.run_id;
  state.filename = data.filename;
  state.isSample = Boolean(data.is_sample);
  state.analyses = data.analyses || {};
  state.readiness = data.readiness || null;
  state.chatHistory = [];

  $('loadingState').classList.add('hidden');
  $('emptyState').classList.add('hidden');
  $('tabPanels').classList.remove('hidden');
  $('readinessStrip').classList.remove('hidden');

  $('activePaperName').textContent = state.filename;
  $('sampleTag').classList.toggle('hidden', !state.isSample);
  if (state.readiness) {
    $('readinessScoreBadge').textContent = `${state.readiness.overall_readiness_score}%`;
    $('readinessVerdict').textContent = state.readiness.verdict;
  }

  updateTabPills();
  renderCitationTab();
  renderGrammarTab();
  renderNoveltyTab();
  renderPlagiarismTab();
  renderTechnicalTab();
  renderQualityTab();
  renderChatbotTab();
}

function updateTabPills() {
  const a = state.analyses;
  $('pill-citation').textContent = a.citation?.error ? 'Err' : `${a.citation?.citation_health_score ?? 0}%`;
  $('pill-grammar').textContent = a.grammar?.error ? 'Err' : `${a.grammar?.total_issues ?? 0}`;
  $('pill-novelty').textContent = a.novelty?.error ? 'Err' : `${a.novelty?.estimated_novelty_indicator ?? 0}%`;
  $('pill-plagiarism').textContent = a.plagiarism?.error ? 'Err' : `${a.plagiarism?.flagged_passages ?? 0} flag`;
  $('pill-technical').textContent = a.technical_review?.error ? 'Err' : `${a.technical_review?.overall_score ?? 0}%`;
  $('pill-quality').textContent = a.quality?.error ? 'Err' : `${a.quality?.overall_score ?? 0}%`;
}

/* ==================== TAB 1: CITATION ==================== */
function renderCitationTab() {
  const el = $('panel-citation');
  const d = state.analyses?.citation;
  if (!d || d.error) {
    el.innerHTML = `<div class="notice-box">Citation Analysis error: ${esc(d?.error || 'No data')}</div>`;
    return;
  }

  const findings = d.findings || [];
  const refs = d.references || [];

  el.innerHTML = `
    <div class="panel-header">
      <div>
        <h2>1. Citation &amp; Reference Verification</h2>
        <p>Connected to <code>citation_analysis.pkl</code> schema — verifies bibliography entries against Crossref, OpenAlex &amp; Semantic Scholar.</p>
      </div>
      <div class="panel-actions">
        ${rerunBtnHtml('citation')}
        <a class="btn btn-outline btn-sm" href="${downloadUrl('citation_findings.csv')}">Download Findings CSV</a>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Citation Health Score</div>
        <div class="kpi-value">${d.citation_health_score}%</div>
        <div class="kpi-sub">${d.high_severity_issues} High · ${d.medium_severity_issues} Medium</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">References Parsed</div>
        <div class="kpi-value">${d.total_references}</div>
        <div class="kpi-sub">Checked ${d.references_checked} online</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Verified Citations</div>
        <div class="kpi-value">${d.verified_count}</div>
        <div class="kpi-sub">Mismatches: ${d.mismatch_count} · Not found: ${d.not_found_count}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">In-Text Citations</div>
        <div class="kpi-value">${d.in_text_citations?.total_in_text ?? 0}</div>
        <div class="kpi-sub">Numeric: ${d.in_text_citations?.numeric_citations_count ?? 0} · Author-Year: ${d.in_text_citations?.author_year_citations_count ?? 0}</div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">
        <span>Citation Audit Findings (${findings.length})</span>
        <div class="filter-bar" style="margin:0;">
          <select id="citSeverityFilter">
            <option value="ALL">All Severities</option>
            <option value="High">High</option>
            <option value="Medium">Medium</option>
            <option value="Low">Low</option>
          </select>
        </div>
      </div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Category</th>
              <th>Severity</th>
              <th>Reference</th>
              <th>Issues</th>
              <th>Recommended Action</th>
            </tr>
          </thead>
          <tbody id="citFindingsBody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-title">Parsed Reference Verification Log (${refs.length})</div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Status</th>
              <th>Reference Text</th>
              <th>Cited Year</th>
              <th>Indexed Match</th>
            </tr>
          </thead>
          <tbody>
            ${refs.slice(0, 40).map((r) => `
              <tr>
                <td>${r.index}</td>
                <td>${severityPill(r.status)}</td>
                <td>${esc(r.reference.slice(0, 220))}${r.reference.length > 220 ? '…' : ''}</td>
                <td>${esc(r.cited_year ?? '—')}</td>
                <td>
                  ${r.matched_title ? `<strong>${esc(r.matched_title)}</strong> (${esc(r.matched_year ?? '—')})<br/><span class="muted">${esc(r.matched_source || '')}</span>` : '<span class="muted">No indexed match</span>'}
                </td>
              </tr>
            `).join('') || '<tr><td colspan="5" class="muted">No references parsed.</td></tr>'}
          </tbody>
        </table>
      </div>
    </div>
    ${renderStrengthsWeaknesses(d)}
  `;

  const renderCitRows = () => {
    const sev = $('citSeverityFilter').value;
    const filtered = sev === 'ALL' ? findings : findings.filter((f) => f.Severity === sev);
    $('citFindingsBody').innerHTML = filtered.map((f) => `
      <tr>
        <td><strong>${esc(f.Category)}</strong></td>
        <td>${severityPill(f.Severity)}</td>
        <td>${esc(f.Reference)}</td>
        <td>${esc(f.Issues)}</td>
        <td>${esc(f['Recommended Action'])}</td>
      </tr>
    `).join('') || '<tr><td colspan="5" class="muted">No findings match this filter.</td></tr>';
  };
  $('citSeverityFilter').addEventListener('change', renderCitRows);
  renderCitRows();
}

/* ==================== TAB 2: GRAMMAR ==================== */
function renderGrammarTab() {
  const el = $('panel-grammar');
  const d = state.analyses?.grammar;
  if (!d || d.error) {
    el.innerHTML = `<div class="notice-box">Grammar Analysis error: ${esc(d?.error || 'No data')}</div>`;
    return;
  }

  const issues = d.issues || [];
  const types = Object.keys(d.by_type || {});

  el.innerHTML = `
    <div class="panel-header">
      <div>
        <h2>2. Grammar, Spelling &amp; Academic Style Analysis</h2>
        <p>Connected to <code>grammar_analysis_(1).pkl</code> schema — page &amp; paragraph-level proofreading with suggested fixes.</p>
      </div>
      <div class="panel-actions">
        ${rerunBtnHtml('grammar')}
        <a class="btn btn-outline btn-sm" href="${downloadUrl('grammar_issues.csv')}">Download Issues CSV</a>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Grammar &amp; Style Score</div>
        <div class="kpi-value">${d.grammar_score}%</div>
        <div class="kpi-sub">${d.error_rate_per_100_words} issues / 100 words</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Total Issues</div>
        <div class="kpi-value">${d.total_issues}</div>
        <div class="kpi-sub">High: ${d.by_priority?.High || 0} · Medium: ${d.by_priority?.Medium || 0} · Low: ${d.by_priority?.Low || 0}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Paragraphs Analyzed</div>
        <div class="kpi-value">${d.paragraphs_analyzed}</div>
        <div class="kpi-sub">${d.total_words} words scanned</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Error Categories</div>
        <div class="kpi-value">${types.length}</div>
        <div class="kpi-sub">${types.map((t) => `${t}: ${d.by_type[t]}`).join(' · ') || 'None'}</div>
      </div>
    </div>

    <div class="card">
      <div class="filter-bar">
        <input id="gramSearch" type="text" placeholder="Search mistake, line, or explanation…" />
        <select id="gramPriority">
          <option value="ALL">All Priorities</option>
          <option value="High">High</option>
          <option value="Medium">Medium</option>
          <option value="Low">Low</option>
        </select>
        <select id="gramType">
          <option value="ALL">All Error Types</option>
          ${types.map((t) => `<option value="${esc(t)}">${esc(t)}</option>`).join('')}
        </select>
      </div>

      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>#</th>
              <th>Loc</th>
              <th>Priority</th>
              <th>Type</th>
              <th>Mistake → Suggestion</th>
              <th>Original / Corrected Line</th>
              <th>Explanation</th>
            </tr>
          </thead>
          <tbody id="gramBody"></tbody>
        </table>
      </div>
    </div>
    ${renderStrengthsWeaknesses(d)}
  `;

  const renderRows = () => {
    const q = $('gramSearch').value.trim().toLowerCase();
    const pr = $('gramPriority').value;
    const tp = $('gramType').value;
    const filtered = issues.filter((r) => {
      if (pr !== 'ALL' && r.Priority !== pr) return false;
      if (tp !== 'ALL' && r['Error Type'] !== tp) return false;
      if (q) {
        const hay = `${r.Mistake} ${r['Original Line']} ${r.Explanation} ${r['Suggested Correction']}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    $('gramBody').innerHTML = filtered.slice(0, 200).map((r) => `
      <tr>
        <td>${esc(r['Issue No'])}</td>
        <td style="white-space:nowrap;">P${esc(r.Page)} · ¶${esc(r.Paragraph)}</td>
        <td>${severityPill(r.Priority)}</td>
        <td><span class="pill pill-neutral">${esc(r['Error Type'])}</span></td>
        <td>
          <span class="diff-bad">${esc(r.Mistake)}</span> →
          <span class="diff-good">${esc(r['Suggested Correction'])}</span>
        </td>
        <td>
          <div>${esc(r['Original Line'])}</div>
          <div class="muted" style="margin-top:4px;"><strong>Fix:</strong> ${esc(r['Corrected Line'])}</div>
        </td>
        <td>${esc(r.Explanation)}</td>
      </tr>
    `).join('') || '<tr><td colspan="7" class="muted">No grammar issues match the selected filters.</td></tr>';
  };

  $('gramSearch').addEventListener('input', renderRows);
  $('gramPriority').addEventListener('change', renderRows);
  $('gramType').addEventListener('change', renderRows);
  renderRows();
}

/* ==================== TAB 3: NOVELTY ==================== */
function renderNoveltyTab() {
  const el = $('panel-novelty');
  const d = state.analyses?.novelty;
  if (!d || d.error) {
    el.innerHTML = `<div class="notice-box">Novelty Analysis error: ${esc(d?.error || 'No data')}</div>`;
    return;
  }

  const secEntries = Object.entries(d.section_wise_similarity || {});
  const papers = d.similar_papers || [];

  el.innerHTML = `
    <div class="panel-header">
      <div>
        <h2>3. Novelty Analysis Against Published Literature</h2>
        <p>Connected to <code>novelty_analysis_backend_v2.pkl</code> — model: <strong>${esc(d.similarity_model)}</strong> · Sources: ${esc((d.sources_used || []).join(', ') || 'None')}</p>
      </div>
      <div class="panel-actions">
        ${rerunBtnHtml('novelty')}
        <a class="btn btn-outline btn-sm" href="${downloadUrl('novelty_papers.csv')}">Download Similar Papers CSV</a>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Estimated Novelty</div>
        <div class="kpi-value">${d.estimated_novelty_indicator}%</div>
        <div class="kpi-sub">${esc(d.classification)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Combined Similarity</div>
        <div class="kpi-value">${d.combined_similarity_estimate}%</div>
        <div class="kpi-sub">0.70×Max + 0.30×Top5 Avg</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Highest Similarity</div>
        <div class="kpi-value">${d.highest_similarity}%</div>
        <div class="kpi-sub">Top-5 avg: ${d.average_top_5_similarity}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Papers Retrieved</div>
        <div class="kpi-value">${d.papers_retrieved}</div>
        <div class="kpi-sub">Title: ${esc((d.research_title || '').slice(0, 40))}…</div>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-title">Section-Wise Maximum Similarity</div>
        ${secEntries.map(([sec, score]) => {
          const cls = score >= 75 ? 'bad' : score >= 55 ? 'warn' : 'good';
          return `
            <div class="progress-row">
              <div class="progress-label"><span>${esc(sec)}</span><span>${score}%</span></div>
              <div class="progress-track"><div class="progress-fill ${cls}" style="width:${Math.min(100, score)}%"></div></div>
            </div>
          `;
        }).join('') || '<p class="muted">No sections available.</p>'}
        <div style="margin-top:16px;">
          <div class="card-title" style="margin-bottom:8px;">Extracted TF-IDF Keywords</div>
          <div class="chip-list">
            ${(d.keywords || []).map((k) => `<span class="chip">${esc(k)}</span>`).join('')}
          </div>
        </div>
      </div>

      <div class="card">
        <div class="card-title">Novelty Recommendations</div>
        <ul style="margin:0 0 14px 18px; padding:0; font-size:13.5px;">
          ${(d.recommendations || []).map((r) => `<li style="margin-bottom:8px;">${esc(r)}</li>`).join('')}
        </ul>
        <div class="notice-box" style="margin-bottom:0;">
          <strong>Important Limitations:</strong>
          ${(d.limitations || []).map((l) => esc(l)).join(' ')}
        </div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">Top 10 Most Similar Published Papers</div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Title</th>
              <th>Year</th>
              <th>Similarity</th>
              <th>Authors &amp; Venue</th>
              <th>Citations</th>
            </tr>
          </thead>
          <tbody>
            ${papers.map((p) => `
              <tr>
                <td>
                  <strong>${p.URL ? `<a href="${esc(p.URL)}" target="_blank" rel="noopener">${esc(p.Title)}</a>` : esc(p.Title)}</strong>
                  <div class="muted" style="margin-top:4px; font-size:12px;">${esc((p.Abstract || '').slice(0, 220))}${(p.Abstract || '').length > 220 ? '…' : ''}</div>
                </td>
                <td>${esc(p.Year ?? '—')}</td>
                <td>${severityPill(p.Similarity_Percentage >= 75 ? 'HIGH' : p.Similarity_Percentage >= 55 ? 'MEDIUM' : 'LOW')} <strong>${p.Similarity_Percentage}%</strong></td>
                <td>${esc(p.Authors || '—')}<br/><span class="muted">${esc(p.Venue || '')}</span></td>
                <td>${esc(p.Citation_Count ?? '—')}</td>
              </tr>
            `).join('') || '<tr><td colspan="5" class="muted">No similar papers retrieved.</td></tr>'}
          </tbody>
        </table>
      </div>
    </div>
    ${renderStrengthsWeaknesses(d)}
  `;
}

/* ==================== TAB 4: PLAGIARISM ==================== */
function renderPlagiarismTab() {
  const el = $('panel-plagiarism');
  const d = state.analyses?.plagiarism;
  if (!d || d.error) {
    el.innerHTML = `<div class="notice-box">Plagiarism Risk Detection error: ${esc(d?.error || 'No data')}</div>`;
    return;
  }

  const results = d.results || [];
  const art = d.annotated_artifact;

  el.innerHTML = `
    <div class="panel-header">
      <div>
        <h2>4. Plagiarism Risk Detection</h2>
        <p>Connected to <code>plagiarism_risk_detection_backend.pkl</code> — passage-level Semantic + TF-IDF Lexical + 5-gram exact overlap screening.</p>
      </div>
      <div class="panel-actions">
        ${rerunBtnHtml('plagiarism')}
        ${art ? `<a class="btn btn-primary btn-sm" href="${downloadUrl(art)}">Download Highlighted ${art.endsWith('.pdf') ? 'PDF' : 'DOCX'}</a>` : ''}
        <a class="btn btn-outline btn-sm" href="${downloadUrl('plagiarism_matches.csv')}">Download Matches CSV</a>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Originality Score</div>
        <div class="kpi-value">${d.overall_originality_score}%</div>
        <div class="kpi-sub">Highest indicator: ${d.highest_similarity_indicator}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Passages Screened</div>
        <div class="kpi-value">${d.passages_searched} / ${d.total_passages}</div>
        <div class="kpi-sub">${d.retrieved_snippets} source snippets compared</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Flagged Passages</div>
        <div class="kpi-value">${d.flagged_passages}</div>
        <div class="kpi-sub">Matched passages: ${d.matched_passages}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Risk Breakdown</div>
        <div class="kpi-value">${d.high_risk_count}H · ${d.medium_risk_count}M · ${d.low_risk_count}L</div>
        <div class="kpi-sub">Flagged items by risk tier</div>
      </div>
    </div>

    <div class="notice-box">
      <strong>Screening Notice:</strong> ${(d.limitations || []).join(' ')}
    </div>

    <div class="card">
      <div class="card-title">
        <span>Passage-Level Similarity Matches (${results.length})</span>
        <div class="filter-bar" style="margin:0;">
          <select id="plagFilter">
            <option value="FLAGGED">Flagged for Review Only</option>
            <option value="ALL">All Matched Passages</option>
            <option value="HIGH">High Risk Only</option>
            <option value="MEDIUM">Medium Risk Only</option>
          </select>
        </div>
      </div>
      <div id="plagList"></div>
    </div>
    ${renderStrengthsWeaknesses(d)}
  `;

  const renderList = () => {
    const f = $('plagFilter').value;
    let items = results;
    if (f === 'FLAGGED') items = results.filter((r) => r['Flagged for Review']);
    else if (f === 'HIGH') items = results.filter((r) => r['Risk Level'] === 'HIGH');
    else if (f === 'MEDIUM') items = results.filter((r) => r['Risk Level'] === 'MEDIUM');

    $('plagList').innerHTML = items.map((r) => `
      <div class="passage-card ${r['Risk Level'] === 'HIGH' ? 'high-risk' : r['Flagged for Review'] ? 'flagged' : ''}">
        <div class="passage-meta">
          <div>
            <strong>${esc(r.Location)}</strong> ·
            ${severityPill(r['Risk Level'])}
            ${r['Flagged for Review'] ? '<span class="pill pill-warn">FLAGGED</span>' : '<span class="pill pill-neutral">UNFLAGGED</span>'}
          </div>
          <div style="font-size:12.5px;">
            <strong>Combined: ${r['Combined Similarity Indicator (%)']}%</strong>
            (Semantic ${r['Semantic Similarity (%)']}% · Lexical ${r['Lexical Similarity (%)']}% · 5-gram ${r['Exact Phrase Overlap (%)']}%)
          </div>
        </div>
        <div style="font-size:13px;">
          Matched Paper: ${r['Source URL'] ? `<a href="${esc(r['Source URL'])}" target="_blank" rel="noopener"><strong>${esc(r['Matched Research Paper'])}</strong></a>` : `<strong>${esc(r['Matched Research Paper'])}</strong>`}
          <span class="muted">${r.Authors ? ' — ' + esc(r.Authors) : ''}</span>
        </div>
        <div class="passage-compare">
          <div class="snippet-box">
            <strong>Uploaded Manuscript Passage</strong>
            ${esc(r['Uploaded Passage'].slice(0, 500))}${r['Uploaded Passage'].length > 500 ? '…' : ''}
          </div>
          <div class="snippet-box">
            <strong>Published Source Snippet (${esc(r['Source Section'])})</strong>
            ${esc(r['Source Snippet'].slice(0, 500))}${r['Source Snippet'].length > 500 ? '…' : ''}
          </div>
        </div>
      </div>
    `).join('') || '<p class="muted">No passages match this filter.</p>';
  };
  $('plagFilter').addEventListener('change', renderList);
  renderList();
}

/* ==================== TAB 5: TECHNICAL REVIEW ==================== */
function renderTechnicalTab() {
  const el = $('panel-technical');
  const d = state.analyses?.technical_review;
  if (!d || d.error) {
    el.innerHTML = `<div class="notice-box">Technical Review error: ${esc(d?.error || 'No data')}</div>`;
    return;
  }

  const rows = d.summary_rows || [];
  const sections = d.sections || {};
  const suggestions = d.suggestions || [];

  el.innerHTML = `
    <div class="panel-header">
      <div>
        <h2>5. Automated Technical Review</h2>
        <p>Connected to <code>automated_technical_review.pkl</code> — weighted structural &amp; completeness audit across 5 paper sections.</p>
      </div>
      <div class="panel-actions">
        ${rerunBtnHtml('technical_review')}
        <a class="btn btn-outline btn-sm" href="${downloadUrl('technical_review_summary.csv')}">Download Summary CSV</a>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Overall Technical Score</div>
        <div class="kpi-value">${d.overall_score}%</div>
        <div class="kpi-sub">${severityPill(d.overall_status)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Sections Detected</div>
        <div class="kpi-value">${d.sections_detected} / 5</div>
        <div class="kpi-sub">Abstract, Intro, Methods, Results, Conclusion</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Total Words</div>
        <div class="kpi-value">${d.total_words}</div>
        <div class="kpi-sub">Document length</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Improvement Items</div>
        <div class="kpi-value">${suggestions.length}</div>
        <div class="kpi-sub">Actionable checklist items</div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">Section-Wise Quality Scorecard</div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Section</th>
              <th>Weight</th>
              <th>Word Count</th>
              <th>Checks Passed</th>
              <th>Quality Score</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            ${rows.map((r) => `
              <tr>
                <td><strong>${esc(r.Section)}</strong></td>
                <td>${esc(r.Weight)}</td>
                <td>${r['Word Count']}</td>
                <td>${r['Passed Checks']} / ${r['Total Checks']}</td>
                <td><strong>${r['Quality Score (%)']}%</strong></td>
                <td>${severityPill(r.Status)}</td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    </div>

    <div class="grid-2">
      <div>
        ${Object.entries(sections).map(([secName, secData]) => `
          <div class="section-block">
            <div class="card-title">
              <span>${esc(secName)} (${secData.words} words)</span>
              <span>${severityPill(secData.status)} <strong>${secData.score}%</strong></span>
            </div>
            ${(secData.checks || []).map((c) => `
              <div class="check-row">
                <div>
                  <strong>${esc(c.check)}</strong>
                  <div class="muted" style="font-size:12px;">${esc(c.feedback)}</div>
                </div>
                <div>${severityPill(c.status)}</div>
              </div>
            `).join('') || '<p class="muted">Section missing from manuscript.</p>'}
          </div>
        `).join('')}
      </div>

      <div class="card" style="align-self:start;">
        <div class="card-title">Consolidated Improvement Recommendations</div>
        <ul style="margin:0 0 14px 18px; padding:0; font-size:13.5px;">
          ${suggestions.map((s) => `<li style="margin-bottom:8px;"><strong>${esc(s.Section)}:</strong> ${esc(s.Suggestion)}</li>`).join('') || '<li class="muted">All automated checklist items passed!</li>'}
        </ul>
        <div class="notice-box" style="margin-bottom:0;">
          ${esc(d.disclaimer)}
        </div>
      </div>
    </div>

    ${d.patentability_indicator ? `
      <div class="card patent-card">
        <div class="card-title">
          <span>Patentability Indicator</span>
          <span class="pill ${d.patentability_indicator.innovation_level === 'High' ? 'pill-good' : 'pill-blue'}">${esc(d.patentability_indicator.recommendation)}</span>
        </div>
        <div class="kpi-grid" style="margin-bottom:12px;">
          <div class="kpi-card">
            <div class="kpi-label">Innovation Level</div>
            <div class="kpi-value" style="font-size:20px;">${esc(d.patentability_indicator.innovation_level)}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Commercial Potential</div>
            <div class="kpi-value" style="font-size:20px;">${esc(d.patentability_indicator.commercial_potential)}</div>
          </div>
          <div class="kpi-card" style="grid-column: span 2;">
            <div class="kpi-label">Filing Recommendation</div>
            <div style="font-size:14.5px; font-weight:700; color: var(--primary); margin-top:4px;">${esc(d.patentability_indicator.recommendation)}</div>
          </div>
        </div>
        <ul style="margin:0 0 10px 18px; padding:0; font-size:13px;">
          ${(d.patentability_indicator.signals_detected || []).map((sig) => `<li style="margin-bottom:5px;">${esc(sig)}</li>`).join('')}
        </ul>
        <div class="muted" style="font-size:12px;">${esc(d.patentability_indicator.disclaimer)}</div>
      </div>
    ` : ''}

    ${renderStrengthsWeaknesses(d)}
  `;
}

/* ==================== TAB 6: QUALITY & REGENERATION ==================== */
function renderQualityTab() {
  const el = $('panel-quality');
  const d = state.analyses?.quality;
  if (!d || d.error) {
    el.innerHTML = `<div class="notice-box">Quality Analysis error: ${esc(d?.error || 'No data')}</div>`;
    return;
  }

  const art = d.artifacts || {};
  const hasArtifacts = Object.keys(art).length > 0;

  el.innerHTML = `
    <div class="panel-header">
      <div>
        <h2>6. Figure, Table &amp; Quality Analysis (+ Auto-Regeneration)</h2>
        <p>Connected to <code>research_paper_quality_analysis.pkl</code> — inspects DPI (≥300), captions, numbering sequence &amp; builds regenerated PDF.</p>
      </div>
      <div class="panel-actions">
        ${rerunBtnHtml('quality')}
        ${art.annotated_pdf ? `<a class="btn btn-primary btn-sm" href="${downloadUrl(art.annotated_pdf)}">Annotated Original PDF</a>` : ''}
        ${art.regenerated_pdf ? `<a class="btn btn-outline btn-sm" href="${downloadUrl(art.regenerated_pdf)}">Regenerated PDF</a>` : ''}
        ${art.detail_csv ? `<a class="btn btn-outline btn-sm" href="${downloadUrl(art.detail_csv)}">Findings CSV</a>` : ''}
        ${art.summary_csv ? `<a class="btn btn-outline btn-sm" href="${downloadUrl(art.summary_csv)}">Summary CSV</a>` : ''}
        ${art.accuracy_csv ? `<a class="btn btn-outline btn-sm" href="${downloadUrl(art.accuracy_csv)}">Manual Review CSV</a>` : ''}
      </div>
    </div>

    ${d.note ? `<div class="notice-box">${esc(d.note)}</div>` : ''}

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Overall Quality Score</div>
        <div class="kpi-value">${d.overall_score}%</div>
        <div class="kpi-sub">Total issues: ${d.total_issues} (${d.total_pages} pages)</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Figure Validation</div>
        <div class="kpi-value">${d.figure_score}%</div>
        <div class="kpi-sub">${d.figures_detected} detected · ${d.low_res_figures} low DPI · ${d.missing_figure_captions} uncaptioned</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Table Validation</div>
        <div class="kpi-value">${d.table_score}%</div>
        <div class="kpi-sub">${d.tables_detected} detected · ${d.missing_table_captions} uncaptioned</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Auto-Repair Coverage</div>
        <div class="kpi-value">${d.correction_percentage}%</div>
        <div class="kpi-sub">Remaining manual: ${d.remaining_percentage}% · Numbering issues: ${d.numbering_issues_count}</div>
      </div>
    </div>

    <div class="card">
      <div class="card-title">Validation Findings (${(d.findings || []).length})</div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr><th>ID</th><th>Type</th><th>Page</th><th>Issue</th><th>Details</th></tr>
          </thead>
          <tbody>
            ${(d.findings || []).map((f) => `
              <tr>
                <td>${f.ID}</td>
                <td><strong>${esc(f.Type)}</strong></td>
                <td>${f.Page ? `Page ${f.Page}` : 'Document'}</td>
                <td>${severityPill(f.Issue)}</td>
                <td>${esc(f.Details)}</td>
              </tr>
            `).join('') || '<tr><td colspan="5" class="muted">No figure, table, or numbering issues detected!</td></tr>'}
          </tbody>
        </table>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-title">Detected Figures (${(d.figures || []).length})</div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>#</th><th>Page</th><th>Size (px)</th><th>DPI</th><th>Caption Status</th></tr></thead>
            <tbody>
              ${(d.figures || []).map((f) => `
                <tr>
                  <td>Fig ${f.id}</td>
                  <td>${f.page}</td>
                  <td>${f.width}×${f.height}</td>
                  <td>${f.low_resolution ? `<span class="pill pill-bad">${f.dpi} DPI</span>` : `<span class="pill pill-good">${f.dpi} DPI</span>`}</td>
                  <td>${f.missing_caption ? '<span class="pill pill-bad">Missing</span>' : esc((f.caption_text || '').slice(0, 80))}</td>
                </tr>
              `).join('') || '<tr><td colspan="5" class="muted">No embedded figures detected.</td></tr>'}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-title">Detected Tables (${(d.tables || []).length})</div>
        <div class="table-wrap">
          <table>
            <thead><tr><th>#</th><th>Page</th><th>Dimensions</th><th>Caption Status</th></tr></thead>
            <tbody>
              ${(d.tables || []).map((t) => `
                <tr>
                  <td>Table ${t.id}</td>
                  <td>${t.page}</td>
                  <td>${t.rows} rows × ${t.columns} cols</td>
                  <td>${t.missing_caption ? '<span class="pill pill-bad">Missing</span>' : esc((t.caption_text || '').slice(0, 80))}</td>
                </tr>
              `).join('') || '<tr><td colspan="4" class="muted">No tables detected.</td></tr>'}
            </tbody>
          </table>
        </div>
      </div>
    </div>
    ${renderStrengthsWeaknesses(d)}
  `;
}

/* ==================== TAB 7: CHATBOT ==================== */
function renderChatbotTab() {
  const el = $('panel-chatbot');
  const r = state.readiness || { overall_readiness_score: 0, verdict: '', tab_scores: {}, blockers: [] };

  const suggestedPrompts = [
    'Summarize this paper: what problem, methodology, and results are reported?',
    'What dataset, algorithm, and accuracy/metrics did the authors use?',
    'What are the strengths and weaknesses across all 6 analysis engines?',
    'What is the patentability indicator and commercial potential?',
    'Is this paper ready for publication? What are the top blockers?',
    'Which references, grammar issues, or figure DPI/caption issues need fixing?',
  ];

  el.innerHTML = `
    <div class="panel-header">
      <div>
        <h2>7. Research_IQ Paper &amp; Review Chatbot</h2>
        <p>Connected to <code>AI_Research_Intelligence_Chatbot.pkl</code> (TF-IDF RAG + <code>gemini-2.5-flash</code>) — ask <strong>any question</strong> about the uploaded paper or any of the 6 tabs.</p>
      </div>
      <div class="panel-actions" style="align-items:center;">
        <input id="inlineGeminiKey" type="password" value="${esc(state.settings.geminiKey)}" placeholder="Paste Gemini API Key (gemini-2.5-flash)…" style="padding:6px 10px; border:1px solid var(--border-strong); border-radius:7px; font-size:12.5px; width:250px;" />
        <button id="btnInlineGeminiSave" class="btn btn-outline btn-sm" type="button">Connect Gemini</button>
        <span id="geminiModeBadge" class="pill ${state.settings.geminiKey ? 'pill-good' : 'pill-warn'}">${state.settings.geminiKey ? 'gemini-2.5-flash Ready' : 'Local RAG Mode'}</span>
      </div>
    </div>

    <div class="chat-layout">
      <aside class="chat-sidebar">
        <div class="card-title" style="margin-bottom:8px;">6-Tab Context Snapshot</div>
        <div style="font-size:13px; margin-bottom:12px;">
          <div><strong>Readiness:</strong> ${r.overall_readiness_score}%</div>
          <div class="muted" style="margin-top:2px;">${esc(r.verdict)}</div>
        </div>
        ${Object.entries(r.tab_scores || {}).map(([k, v]) => `
          <div class="progress-row" style="margin-bottom:9px;">
            <div class="progress-label" style="font-size:12px;"><span>${esc(k)}</span><span>${v}%</span></div>
            <div class="progress-track" style="height:6px;"><div class="progress-fill ${v >= 75 ? 'good' : v >= 55 ? 'warn' : 'bad'}" style="width:${Math.min(100, v)}%"></div></div>
          </div>
        `).join('')}

        <hr style="border:none; border-top:1px solid var(--border); margin:14px 0;" />
        <div class="card-title" style="margin-bottom:8px;">Ask a Quick Question</div>
        ${suggestedPrompts.map((p) => `<button class="prompt-btn" type="button" data-prompt="${esc(p)}">${esc(p)}</button>`).join('')}
      </aside>

      <section class="chat-main">
        <div id="chatMessages" class="chat-messages">
          <div class="chat-msg assistant">
            <strong>Research_IQ Assistant:</strong> I have loaded the analysis from all 6 tabs for <strong>${esc(state.filename)}</strong>. Ask me anything about your paper's publication readiness, citation errors, grammar issues, novelty vs. published papers, plagiarism risk, technical review checks, or figure/table quality.
          </div>
        </div>
        <form id="chatForm" class="chat-input-bar">
          <input id="chatInput" type="text" placeholder="Ask a question grounded in the 6-tab analysis…" autocomplete="off" />
          <button class="btn btn-primary" type="submit">Send</button>
        </form>
      </section>
    </div>
  `;

  el.querySelectorAll('.prompt-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      sendChat(btn.dataset.prompt);
    });
  });

  $('btnInlineGeminiSave').addEventListener('click', () => {
    const key = $('inlineGeminiKey').value.trim();
    state.settings.geminiKey = key;
    localStorage.setItem('riq_gemini_key', key);
    const badge = $('geminiModeBadge');
    badge.className = `pill ${key ? 'pill-good' : 'pill-warn'}`;
    badge.textContent = key ? 'gemini-2.5-flash Ready' : 'Local RAG Mode';
  });

  $('chatForm').addEventListener('submit', (e) => {
    e.preventDefault();
    const val = $('chatInput').value.trim();
    if (val) {
      $('chatInput').value = '';
      sendChat(val);
    }
  });
}

function formatSimpleMarkdown(text) {
  let html = esc(text);
  html = html.replace(/^### (.+)$/gm, '<h3>$1</h3>');
  html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/\*(.+?)\*/g, '<em>$1</em>');
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
  // Convert markdown bullets
  const lines = html.split('\n');
  let out = [];
  let inList = false;
  for (const line of lines) {
    if (/^\s*-\s+/.test(line)) {
      if (!inList) {
        out.push('<ul>');
        inList = true;
      }
      out.push(`<li>${line.replace(/^\s*-\s+/, '')}</li>`);
    } else {
      if (inList) {
        out.push('</ul>');
        inList = false;
      }
      if (line.trim()) out.push(`<p style="margin:4px 0;">${line}</p>`);
    }
  }
  if (inList) out.push('</ul>');
  return out.join('');
}

async function sendChat(question) {
  const box = $('chatMessages');
  const userDiv = document.createElement('div');
  userDiv.className = 'chat-msg user';
  userDiv.textContent = question;
  box.appendChild(userDiv);

  const botDiv = document.createElement('div');
  botDiv.className = 'chat-msg assistant';
  botDiv.innerHTML = '<span class="muted">Analyzing across all 6 tabs…</span>';
  box.appendChild(botDiv);
  box.scrollTop = box.scrollHeight;

  state.chatHistory.push({ role: 'user', content: question });

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        run_id: state.runId,
        question,
        history: state.chatHistory.slice(-8),
        gemini_key: state.settings.geminiKey || null,
        openai_key: state.settings.openaiKey || null,
      }),
    });
    const data = await res.json();
    const answer = data.answer || 'No response generated.';
    state.chatHistory.push({ role: 'assistant', content: answer });
    const modeLabel = data.mode === 'gemini-2.5-flash-rag' ? 'gemini-2.5-flash' : 'TF-IDF RAG';
    botDiv.innerHTML = `<div style="margin-bottom:6px;"><span class="pill ${data.mode === 'gemini-2.5-flash-rag' ? 'pill-good' : 'pill-blue'}" style="font-size:10.5px;">${esc(modeLabel)}</span></div>` + formatSimpleMarkdown(answer);
  } catch (err) {
    botDiv.innerHTML = `<span class="pill pill-bad">Error</span> ${esc(err.message)}`;
  }
  box.scrollTop = box.scrollHeight;
}

/* ==================== MODALS & EXPORT ==================== */
$('btnExportAllJson').addEventListener('click', () => {
  if (state.runId) window.location.href = downloadUrl('full_report.json');
});

$('btnModules').addEventListener('click', async () => {
  $('modulesModal').classList.remove('hidden');
  try {
    const res = await fetch('/api/pkl-info');
    const data = await res.json();
    $('modulesModalBody').innerHTML = `
      <div class="table-wrap">
        <table>
          <thead><tr><th>Tab</th><th>Uploaded .pkl File</th><th>Status</th><th>Contents</th></tr></thead>
          <tbody>
            ${(data.connected_modules || []).map((m) => `
              <tr>
                <td><strong>${esc(m.tab)}</strong></td>
                <td><code>${esc(m.filename)}</code></td>
                <td>${m.present ? '<span class="pill pill-good">Connected</span>' : '<span class="pill pill-bad">Missing</span>'}</td>
                <td>${esc(m.kind)}</td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    `;
  } catch (err) {
    $('modulesModalBody').textContent = 'Error loading module metadata.';
  }
});

$('btnSettings').addEventListener('click', () => {
  $('s2KeyInput').value = state.settings.semanticScholarKey;
  $('geminiKeyInput').value = state.settings.geminiKey;
  $('openaiKeyInput').value = state.settings.openaiKey;
  $('verifyOnlineToggle').checked = state.settings.verifyOnline;
  $('settingsModal').classList.remove('hidden');
});

$('btnSaveSettings').addEventListener('click', () => {
  state.settings.semanticScholarKey = $('s2KeyInput').value.trim();
  state.settings.geminiKey = $('geminiKeyInput').value.trim();
  state.settings.openaiKey = $('openaiKeyInput').value.trim();
  state.settings.verifyOnline = $('verifyOnlineToggle').checked;
  localStorage.setItem('riq_s2_key', state.settings.semanticScholarKey);
  localStorage.setItem('riq_gemini_key', state.settings.geminiKey);
  localStorage.setItem('riq_openai_key', state.settings.openaiKey);
  localStorage.setItem('riq_verify_online', String(state.settings.verifyOnline));
  $('settingsModal').classList.add('hidden');
});

document.querySelectorAll('.modal-close').forEach((btn) => {
  btn.addEventListener('click', () => {
    $(btn.dataset.close).classList.add('hidden');
  });
});
document.querySelectorAll('.modal-backdrop').forEach((bd) => {
  bd.addEventListener('click', (e) => {
    if (e.target === bd) bd.classList.add('hidden');
  });
});
