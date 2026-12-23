import './styles.css';

import {
  AlertTriangle,
  ArrowUp,
  ArrowUpRight,
  ChevronDown,
  Copy,
  CornerDownLeft,
  FileText,
  Loader2,
  PanelLeft,
  PanelRight,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Trash2,
  X,
  createIcons,
} from 'lucide';
import { marked } from 'marked';

interface Citation {
  citation_id: string;
  kind: 'chunk' | 'fact' | string;
  chunk_id?: string | null;
  fact_id?: number | null;
  company_id: string;
  form: string;
  fiscal_year: number | string;
  fiscal_period: string;
  section_item?: string | null;
  accession: string;
  source_url: string;
  excerpt: string;
  char_start?: number | null;
  char_end?: number | null;
}

interface Claim {
  text: string;
  chunk_ids?: string[];
  fact_ids?: number[];
  numbers?: string[];
}

interface AnswerResponse {
  question: string;
  answer: string;
  claims: Claim[];
  citations: Citation[];
  abstained: boolean;
  abstention_reason?: string | null;
  coverage?: {
    companies?: string[];
    periods?: string[];
    indexed_summary?: string;
  };
  intent: string;
  latency_ms: number;
  prompt_tokens?: number;
  completion_tokens?: number;
}

interface CompanyCoverage {
  company_id: string;
  name: string;
  primary_ticker: string;
  sector?: string | null;
  ciks: number[];
  total_filings: number;
  indexed_filings: number;
  periods: string[];
}

interface HealthResponse {
  status: string;
  companies: number;
  total_filings: number;
  indexed_filings: number;
  llm_model: string;
  reranker_backend: string;
}

interface ThreadEntry {
  question: string;
  response?: AnswerResponse;
  error?: string;
}

const STORAGE_API_KEY = 'cite10_api_base_url';
const STORAGE_THREAD_KEY = 'cite10_research_thread';

function resolveDefaultApiUrl(): string {
  const configured = (import.meta.env.VITE_API_URL || '').trim().replace(/\/$/, '');
  if (configured) return configured;
  if (typeof window !== 'undefined' && window.location.protocol.startsWith('http')) {
    const port = window.location.port;
    if (port !== '5173' && port !== '4173') {
      return window.location.origin;
    }
  }
  return 'http://localhost:8000';
}

const DEFAULT_API_URL = resolveDefaultApiUrl();

const SECTOR_PATTERNS: Record<string, RegExp> = {
  Technology: /tech|semiconductor|software|computer|programming|video|electronic/i,
  Financials: /financ|bank|credit|business services/i,
  Healthcare: /health|pharma|hospital|medical/i,
  Energy: /energy|petroleum|oil|gas|refining/i,
  Consumer: /consumer|retail|lumber|variety/i,
};

function matchesSector(rawSector: string | null | undefined, filter: string): boolean {
  if (filter === 'All') return true;
  const text = rawSector || '';
  if (text.toLowerCase().includes(filter.toLowerCase())) return true;
  const pat = SECTOR_PATTERNS[filter];
  return pat ? pat.test(text) : false;
}

function safeStorageGet(key: string): string | null {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function safeStorageSet(key: string, val: string): void {
  try {
    window.localStorage.setItem(key, val);
  } catch {
    /* ignore storage errors */
  }
}

function safeStorageRemove(key: string): void {
  try {
    window.localStorage.removeItem(key);
  } catch {
    /* ignore storage errors */
  }
}

const state: {
  apiUrl: string;
  health: HealthResponse | null;
  companies: CompanyCoverage[];
  sectorFilter: string;
  searchFilter: string;
  expandedCompanyId: string | null;
  thread: ThreadEntry[];
  loading: boolean;
  activeCitationKey: string | null;
  leftOpen: boolean;
  rightOpen: boolean;
} = {
  apiUrl: safeStorageGet(STORAGE_API_KEY) || DEFAULT_API_URL,
  health: null,
  companies: [],
  sectorFilter: 'All',
  searchFilter: '',
  expandedCompanyId: null,
  thread: [],
  loading: false,
  activeCitationKey: null,
  leftOpen: true,
  rightOpen: true,
};

try {
  const savedThread = safeStorageGet(STORAGE_THREAD_KEY);
  if (savedThread) {
    const parsed = JSON.parse(savedThread);
    if (Array.isArray(parsed)) state.thread = parsed;
  }
} catch {
  state.thread = [];
}

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`Missing DOM element #${id}`);
  return el as T;
}

const els = {
  apiStatusDot: byId<HTMLSpanElement>('api-status-dot'),
  apiStatusText: byId<HTMLSpanElement>('api-status-text'),
  statusModelInfo: byId<HTMLSpanElement>('status-model-info'),
  ledgerCountBadge: byId<HTMLSpanElement>('ledger-count-badge'),
  companyLedgerList: byId<HTMLDivElement>('company-ledger-list'),
  inputLedgerSearch: byId<HTMLInputElement>('input-ledger-search'),
  emptyLaunchpad: byId<HTMLElement>('empty-launchpad'),
  heroQueryForm: byId<HTMLFormElement>('hero-query-form'),
  heroQueryInput: byId<HTMLTextAreaElement>('hero-query-input'),
  bottomQueryDock: byId<HTMLDivElement>('bottom-query-dock'),
  threadMessages: byId<HTMLDivElement>('thread-messages'),
  threadScrollArea: byId<HTMLDivElement>('thread-scroll-area'),
  queryForm: byId<HTMLFormElement>('query-form'),
  queryInput: byId<HTMLTextAreaElement>('query-input'),
  btnSubmitQuery: byId<HTMLButtonElement>('btn-submit-query'),
  leftRail: byId<HTMLElement>('left-rail'),
  rightInspector: byId<HTMLElement>('right-inspector'),
  rightResizer: byId<HTMLDivElement>('right-resizer'),
  inspectorProvenanceTitle: byId<HTMLSpanElement>('inspector-provenance-title'),
  inspectorMetaStrip: byId<HTMLDivElement>('inspector-meta-strip'),
  inspectorAccession: byId<HTMLSpanElement>('inspector-accession'),
  inspectorKind: byId<HTMLSpanElement>('inspector-kind'),
  inspectorSpanRow: byId<HTMLDivElement>('inspector-span-row'),
  inspectorCharSpan: byId<HTMLSpanElement>('inspector-char-span'),
  inspectorBody: byId<HTMLDivElement>('inspector-body'),
  inspectorFooter: byId<HTMLDivElement>('inspector-footer'),
  inspectorEdgarLink: byId<HTMLAnchorElement>('inspector-edgar-link'),
  apiSettingsPopover: byId<HTMLDivElement>('api-settings-popover'),
  inputApiUrl: byId<HTMLInputElement>('input-api-url'),
  quickJumpModal: byId<HTMLDivElement>('quick-jump-modal'),
  quickJumpInput: byId<HTMLInputElement>('quick-jump-input'),
  quickJumpResults: byId<HTMLDivElement>('quick-jump-results'),
};

const ICON_SET = {
  AlertTriangle,
  ArrowUp,
  ArrowUpRight,
  ChevronDown,
  Copy,
  CornerDownLeft,
  FileText,
  Loader2,
  PanelLeft,
  PanelRight,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Trash2,
  X,
};

function refreshIcons(): void {
  createIcons({ icons: ICON_SET });
}

function escapeHtml(str: unknown): string {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function renderMarkdown(md: string): string {
  return marked.parse(md || '', { gfm: true, breaks: true }) as string;
}

function apiBase(): string {
  return state.apiUrl.replace(/\/$/, '');
}

async function fetchHealth(): Promise<void> {
  try {
    const res = await fetch(`${apiBase()}/health`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = (await res.json()) as HealthResponse;
    state.health = data;
    els.apiStatusDot.className = 'inline-block w-2 h-2 rounded-xs bg-verified shrink-0';
    els.apiStatusText.textContent = `${data.companies} Companies · ${data.indexed_filings} Filings Indexed`;
    els.statusModelInfo.textContent = `${data.llm_model} · ${data.reranker_backend}`;
  } catch {
    state.health = null;
    els.apiStatusDot.className = 'inline-block w-2 h-2 rounded-xs bg-on-surface-secondary shrink-0';
    els.apiStatusText.textContent = 'Disconnected — check Data Source';
    els.statusModelInfo.textContent = 'Cite10 Research · Public SEC EDGAR Filings';
  }
}

async function fetchCompanies(): Promise<void> {
  try {
    const res = await fetch(`${apiBase()}/companies`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.companies = Array.isArray(data) ? (data as CompanyCoverage[]) : [];
    renderCompanyLedger(false);
  } catch {
    state.companies = [];
    renderCompanyLedger(true);
  }
}

function renderCompanyLedger(isDisconnected = false): void {
  if (!state.companies.length) {
    els.ledgerCountBadge.textContent = '--';
    els.companyLedgerList.innerHTML = `
      <div class="p-lg flex flex-col gap-sm">
        <span class="font-title text-title-sm text-on-surface">Coverage Index</span>
        <p class="font-body text-body-sm text-on-surface-secondary">${
          isDisconnected
            ? 'Could not reach backend API. Open Data Source settings or start FastAPI.'
            : 'No indexed companies available.'
        }</p>
        <button id="btn-retry-companies-dyn" type="button" class="self-start inline-flex items-center gap-xs px-sm py-xs rounded-sm bg-surface text-on-surface border border-border hover:border-border-hover font-label text-label-sm">
          <i data-lucide="refresh-cw" class="w-3 h-3" stroke-width="1.5"></i>
          <span>Refresh Index</span>
        </button>
      </div>`;
    document.getElementById('btn-retry-companies-dyn')?.addEventListener('click', () => {
      void fetchHealth();
      void fetchCompanies();
    });
    refreshIcons();
    return;
  }

  const q = state.searchFilter.trim().toLowerCase();
  const filtered = state.companies.filter((c) => {
    const sectorMatch = matchesSector(c.sector, state.sectorFilter);
    const textMatch =
      !q ||
      (c.primary_ticker || '').toLowerCase().includes(q) ||
      (c.name || '').toLowerCase().includes(q) ||
      (c.sector || '').toLowerCase().includes(q);
    return sectorMatch && textMatch;
  });

  els.ledgerCountBadge.textContent = `${filtered.length}/${state.companies.length}`;
  if (!filtered.length) {
    els.companyLedgerList.innerHTML = `<div class="p-lg font-body text-body-sm text-on-surface-muted">No companies match "${escapeHtml(state.searchFilter || state.sectorFilter)}".</div>`;
    return;
  }

  els.companyLedgerList.innerHTML = filtered
    .map((c) => {
      const isExpanded = state.expandedCompanyId === c.company_id;
      const ratio = `${c.indexed_filings}/${c.total_filings}`;
      const periodsHtml = isExpanded
        ? `
        <div class="px-md pb-md pt-xs bg-surface border-t border-border flex flex-col gap-sm">
          <div class="flex flex-wrap gap-xs">
            ${(c.periods || []).map((p) => `<span class="px-xs py-[2px] rounded-xs bg-canvas border border-border font-mono text-mono-xs text-on-surface-secondary">${escapeHtml(p)}</span>`).join('')}
          </div>
          <button type="button" data-ask-ticker="${escapeHtml(c.primary_ticker)}" class="btn-ask-ticker w-full inline-flex items-center justify-center gap-xs px-sm py-xs rounded-sm bg-panel text-on-surface border border-border hover:border-border-hover font-mono text-mono-xs">
            <span>Ask about ${escapeHtml(c.primary_ticker)}</span>
            <i data-lucide="corner-down-left" class="w-3 h-3" stroke-width="1.5"></i>
          </button>
        </div>`
        : '';

      return `
        <div class="company-row">
          <button type="button" data-company-id="${escapeHtml(c.company_id)}" class="btn-company-toggle w-full px-md py-sm text-left hover:bg-surface transition-colors duration-state-change flex items-center justify-between gap-sm">
            <div class="min-w-0 flex-1">
              <div class="flex items-center gap-sm">
                <span class="font-mono text-mono-sm font-semibold text-on-surface">${escapeHtml(c.primary_ticker)}</span>
                <span class="font-mono text-mono-xs text-on-surface-muted truncate">${escapeHtml(c.sector || 'General')}</span>
              </div>
              <div class="font-body text-body-sm text-on-surface-secondary truncate">${escapeHtml(c.name)}</div>
            </div>
            <span class="font-mono text-mono-xs text-on-surface-secondary tabular-nums shrink-0">${escapeHtml(ratio)}</span>
          </button>
          ${periodsHtml}
        </div>`;
    })
    .join('');

  els.companyLedgerList.querySelectorAll('.btn-company-toggle').forEach((btn) => {
    btn.addEventListener('click', () => {
      const id = btn.getAttribute('data-company-id');
      state.expandedCompanyId = state.expandedCompanyId === id ? null : id;
      renderCompanyLedger(false);
    });
  });

  els.companyLedgerList.querySelectorAll('.btn-ask-ticker').forEach((btn) => {
    btn.addEventListener('click', () => {
      const ticker = btn.getAttribute('data-ask-ticker') || '';
      const prompt = `What were ${ticker}'s key financial results and risk drivers in the latest indexed filing?`;
      const targetInput = els.emptyLaunchpad.hidden ? els.queryInput : els.heroQueryInput;
      targetInput.value = prompt;
      targetInput.focus();
    });
  });

  refreshIcons();
}

function persistThread(): void {
  safeStorageSet(STORAGE_THREAD_KEY, JSON.stringify(state.thread));
}

function renderThread(): void {
  if (!state.thread.length && !state.loading) {
    els.emptyLaunchpad.hidden = false;
    els.threadMessages.hidden = true;
    els.bottomQueryDock.hidden = true;
    return;
  }
  els.emptyLaunchpad.hidden = true;
  els.threadMessages.hidden = false;
  els.bottomQueryDock.hidden = false;
  els.btnSubmitQuery.disabled = state.loading;

  let html = state.thread
    .map((item, idx) => {
      if (item.error || !item.response) {
        return `
          <article class="flex flex-col gap-md border-b border-border pb-xl">
            <div class="font-title text-title-md text-on-canvas">${escapeHtml(item.question)}</div>
            <div class="p-md rounded-sm bg-error-tint border border-error flex items-center justify-between gap-md">
              <div class="flex items-center gap-sm min-w-0">
                <i data-lucide="alert-triangle" class="w-4 h-4 text-on-error-tint shrink-0" stroke-width="1.5"></i>
                <span class="font-mono text-mono-xs text-on-error-tint break-words">${escapeHtml(item.error || 'Request failed')}</span>
              </div>
              <button type="button" data-retry-question="${escapeHtml(item.question)}" class="btn-retry-query shrink-0 px-sm py-xs rounded-sm bg-panel text-on-surface border border-border hover:border-border-hover font-mono text-mono-xs">Retry</button>
            </div>
          </article>`;
      }

      const res = item.response;
      const totalTokens = (res.prompt_tokens || 0) + (res.completion_tokens || 0);
      const coverageTags = [...(res.coverage?.companies || []), ...(res.coverage?.periods || [])]
        .map(
          (t) =>
            `<span class="px-xs py-[2px] rounded-xs bg-surface border border-border font-mono text-mono-xs text-on-surface-secondary">${escapeHtml(t)}</span>`,
        )
        .join('');

      const abstainedHtml = res.abstained
        ? `
          <div class="border-l-2 border-abstention bg-abstention-tint p-md rounded-r-sm flex flex-col gap-xs">
            <div class="font-mono text-mono-xs text-on-abstention-tint font-semibold">ABSTAINED · NOT FOUND IN INDEXED FILINGS</div>
            ${res.abstention_reason ? `<p class="font-body text-body-sm text-on-surface">${escapeHtml(res.abstention_reason)}</p>` : ''}
            ${res.coverage?.indexed_summary ? `<p class="font-mono text-mono-xs text-on-surface-secondary">${escapeHtml(res.coverage.indexed_summary)}</p>` : ''}
          </div>`
        : '';

      const claimsHtml =
        res.claims && res.claims.length
          ? `
            <details class="border border-border rounded-sm bg-panel">
              <summary class="px-md py-sm cursor-pointer select-none flex items-center justify-between font-mono text-mono-xs text-on-surface-secondary hover:text-on-surface">
                <span>CLAIM PROVENANCE AUDIT LEDGER (${res.claims.length})</span>
                <i data-lucide="chevron-down" class="w-3.5 h-3.5" stroke-width="1.5"></i>
              </summary>
              <div class="border-t border-border overflow-x-auto">
                <table class="w-full border-collapse text-left">
                  <thead>
                    <tr class="bg-surface border-b border-border">
                      <th class="px-md py-xs font-mono text-mono-xs text-on-surface-muted uppercase">Claim</th>
                      <th class="px-md py-xs font-mono text-mono-xs text-on-surface-muted uppercase">Numbers</th>
                      <th class="px-md py-xs font-mono text-mono-xs text-on-surface-muted uppercase text-right">Sources</th>
                    </tr>
                  </thead>
                  <tbody class="divide-y divide-border">
                    ${res.claims
                      .map((cl) => {
                        const nums =
                          (cl.numbers || [])
                            .map(
                              (n) =>
                                `<span class="inline-block px-xs py-[1px] rounded-xs bg-surface border border-border font-mono text-mono-xs text-on-surface tabular-nums mr-xs">${escapeHtml(n)}</span>`,
                            )
                            .join('') ||
                          '<span class="font-mono text-mono-xs text-on-surface-muted">--</span>';
                        const factBtns = (cl.fact_ids || [])
                          .map(
                            (fid) =>
                              `<button type="button" data-thread-idx="${idx}" data-fact-id="${fid}" class="btn-inspect-source px-xs py-[1px] rounded-xs bg-verified-tint border border-verified font-mono text-mono-xs text-on-verified-tint ml-xs">FACT #${fid}</button>`,
                          )
                          .join('');
                        const chunkBtns = (cl.chunk_ids || [])
                          .map(
                            (cid, cIdx) =>
                              `<button type="button" data-thread-idx="${idx}" data-chunk-id="${escapeHtml(cid)}" class="btn-inspect-source px-xs py-[1px] rounded-xs bg-surface border border-border hover:border-border-hover font-mono text-mono-xs text-on-surface-secondary ml-xs">CHUNK ${cIdx + 1}</button>`,
                          )
                          .join('');
                        return `
                          <tr>
                            <td class="px-md py-sm font-body text-body-sm text-on-surface">${escapeHtml(cl.text)}</td>
                            <td class="px-md py-sm whitespace-nowrap">${nums}</td>
                            <td class="px-md py-sm text-right whitespace-nowrap">${factBtns}${chunkBtns}</td>
                          </tr>`;
                      })
                      .join('')}
                  </tbody>
                </table>
              </div>
            </details>`
          : '';

      const citationsHtml =
        res.citations && res.citations.length
          ? `
            <div class="flex flex-wrap gap-xs">
              ${res.citations
                .map((cit, cIdx) => {
                  const key = `${idx}:${cit.citation_id}`;
                  const isActive = state.activeCitationKey === key;
                  const label =
                    cit.kind === 'fact'
                      ? `[${cIdx + 1}] ${cit.company_id} · XBRL Fact`
                      : `[${cIdx + 1}] ${cit.company_id} · ${cit.form} · FY${cit.fiscal_year}${cit.section_item ? ' · ' + cit.section_item : ''}`;
                  return `
                    <button type="button" data-thread-idx="${idx}" data-citation-idx="${cIdx}" class="btn-citation-chip px-sm py-xs rounded-xs border ${
                      isActive
                        ? 'border-verified text-on-verified-tint bg-verified-tint'
                        : 'bg-panel border-border text-on-surface-secondary hover:border-border-hover hover:text-on-surface'
                    } font-mono text-mono-xs transition-colors duration-state-change">
                      ${escapeHtml(label)}
                    </button>`;
                })
                .join('')}
            </div>`
          : '';

      return `
        <article class="flex flex-col gap-md border-b border-border pb-xl">
          <div class="font-title text-title-lg text-on-canvas">${escapeHtml(res.question)}</div>

          <div class="flex flex-wrap items-center justify-between gap-sm py-xs px-sm rounded-sm bg-panel border border-border">
            <div class="flex flex-wrap items-center gap-xs">
              <span class="px-xs py-[2px] rounded-xs bg-surface border border-border font-mono text-mono-xs text-on-verified-tint uppercase">${escapeHtml(res.intent)}</span>
              ${coverageTags}
            </div>
            <span class="font-mono text-mono-xs text-on-surface-muted tabular-nums">${Math.round(res.latency_ms)}ms · ${totalTokens} tok</span>
          </div>

          ${abstainedHtml}

          <div class="cite10-prose">${renderMarkdown(res.answer)}</div>

          ${claimsHtml}
          ${citationsHtml}
        </article>`;
    })
    .join('');

  if (state.loading) {
    html += `
      <div class="p-md rounded-sm bg-panel border border-border flex items-center gap-md">
        <i data-lucide="loader-2" class="w-4 h-4 text-on-verified-tint animate-spin" stroke-width="1.5"></i>
        <span class="font-label text-label-md text-on-surface-secondary">Searching SEC filings and verifying XBRL citations...</span>
      </div>`;
  }

  els.threadMessages.innerHTML = html;

  els.threadMessages.querySelectorAll('.btn-citation-chip').forEach((btn) => {
    btn.addEventListener('click', () => {
      const tIdx = Number(btn.getAttribute('data-thread-idx'));
      const cIdx = Number(btn.getAttribute('data-citation-idx'));
      const cit = state.thread[tIdx]?.response?.citations?.[cIdx];
      if (cit) void openInspector(cit, `${tIdx}:${cit.citation_id}`);
    });
  });

  els.threadMessages.querySelectorAll('.btn-inspect-source').forEach((btn) => {
    btn.addEventListener('click', () => {
      const tIdx = Number(btn.getAttribute('data-thread-idx'));
      const fid = btn.getAttribute('data-fact-id');
      const cid = btn.getAttribute('data-chunk-id');
      const cits = state.thread[tIdx]?.response?.citations || [];
      const match = cits.find(
        (c) => (fid && String(c.fact_id) === fid) || (cid && c.chunk_id === cid),
      );
      if (match) {
        void openInspector(match, `${tIdx}:${match.citation_id}`);
      } else if (cid) {
        void openInspector(
          {
            citation_id: cid,
            kind: 'chunk',
            chunk_id: cid,
            fact_id: null,
            company_id: '',
            form: 'Filing',
            fiscal_year: '',
            fiscal_period: '',
            section_item: null,
            accession: '--',
            source_url: '#',
            excerpt: 'Loading passage...',
            char_start: null,
            char_end: null,
          },
          `${tIdx}:${cid}`,
        );
      }
    });
  });

  els.threadMessages.querySelectorAll('.btn-retry-query').forEach((btn) => {
    btn.addEventListener('click', () => {
      void submitQuestion(btn.getAttribute('data-retry-question') || '');
    });
  });

  refreshIcons();
}

function formatFinancialTable(text: string): string | null {
  const lines = String(text || '')
    .split('\n')
    .filter((l) => l.includes('|'));
  if (lines.length < 2) return null;
  const rows = lines
    .filter((l) => !/^\s*\|?[\s:-]+\|[\s|:-]*$/.test(l))
    .map((l) =>
      l
        .replace(/^\||\|$/g, '')
        .split('|')
        .map((cell) => cell.trim()),
    );
  if (!rows.length) return null;
  const headers = rows[0];
  const bodyRows = rows.slice(1);
  return `
    <div class="w-full overflow-x-auto border border-border rounded-sm bg-canvas">
      <table class="w-full border-collapse text-left">
        <thead>
          <tr class="border-b border-border bg-surface">
            ${headers.map((h, i) => `<th class="px-sm py-xs font-mono text-mono-xs text-on-surface-secondary ${i > 0 ? 'text-right' : ''}">${escapeHtml(h)}</th>`).join('')}
          </tr>
        </thead>
        <tbody class="divide-y divide-border">
          ${bodyRows
            .map(
              (r, rIdx) => `
            <tr class="${rIdx % 2 === 1 ? 'bg-surface-zebra' : 'bg-panel'}">
              ${r.map((cell, i) => `<td class="px-sm py-xs font-mono text-mono-xs text-on-surface tabular-nums ${i > 0 ? 'text-right' : ''}">${escapeHtml(cell)}</td>`).join('')}
            </tr>`,
            )
            .join('')}
        </tbody>
      </table>
    </div>`;
}

async function openInspector(cit: Citation, key: string): Promise<void> {
  state.activeCitationKey = key;
  if (!state.rightOpen) toggleRight(true);
  renderThread();

  els.inspectorProvenanceTitle.textContent = `${cit.company_id || 'SEC'} · ${cit.form} · FY${cit.fiscal_year} ${cit.fiscal_period || ''}${cit.section_item ? ' · ' + cit.section_item : ''}`.trim();
  els.inspectorMetaStrip.hidden = false;
  els.inspectorAccession.textContent = cit.accession || '--';
  els.inspectorKind.textContent = cit.kind === 'fact' ? 'XBRL Fact' : 'Filing Passage';
  if (cit.char_start != null && cit.char_end != null) {
    els.inspectorSpanRow.hidden = false;
    els.inspectorCharSpan.textContent = `${cit.char_start} – ${cit.char_end}`;
  } else {
    els.inspectorSpanRow.hidden = true;
  }

  els.inspectorFooter.hidden = !cit.source_url || cit.source_url === '#';
  if (cit.source_url) els.inspectorEdgarLink.href = cit.source_url;

  const tableHtml = formatFinancialTable(cit.excerpt);
  els.inspectorBody.innerHTML =
    tableHtml ||
    `<div class="font-body text-body-sm text-on-surface whitespace-pre-wrap leading-relaxed">${escapeHtml(cit.excerpt)}</div>`;

  if (cit.kind === 'chunk' && cit.chunk_id) {
    try {
      const res = await fetch(`${apiBase()}/passages/${encodeURIComponent(cit.chunk_id)}`);
      if (!res.ok) return;
      const passage = await res.json();
      if (state.activeCitationKey !== key) return;
      if (passage.filing_accession) {
        els.inspectorAccession.textContent = passage.filing_accession;
      }
      if (passage.char_start != null && passage.char_end != null) {
        els.inspectorSpanRow.hidden = false;
        els.inspectorCharSpan.textContent = `${passage.char_start} – ${passage.char_end}`;
      }
      if (passage.source_url) {
        els.inspectorFooter.hidden = false;
        els.inspectorEdgarLink.href = passage.source_url;
      }
      const fullTable =
        passage.chunk_type === 'table' || String(passage.text || '').includes('|')
          ? formatFinancialTable(passage.text)
          : null;
      els.inspectorBody.innerHTML =
        fullTable ||
        `<div class="font-body text-body-sm text-on-surface whitespace-pre-wrap leading-relaxed">${escapeHtml(passage.text)}</div>`;
    } catch {
      /* keep excerpt fallback */
    }
  }
}

async function submitQuestion(question: string): Promise<void> {
  const q = (question || '').trim();
  if (!q || state.loading) return;
  state.loading = true;
  renderThread();
  els.threadScrollArea.scrollTop = els.threadScrollArea.scrollHeight;

  try {
    const res = await fetch(`${apiBase()}/ask`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ question: q }),
    });
    if (!res.ok) {
      let detail = res.statusText;
      try {
        const body = await res.json();
        if (body?.detail) detail = String(body.detail);
      } catch {
        const txt = await res.text();
        if (txt) detail = txt;
      }
      throw new Error(`HTTP ${res.status}: ${detail}`);
    }
    const data = (await res.json()) as AnswerResponse;
    state.thread.push({ question: q, response: data });
    persistThread();
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Request failed';
    state.thread.push({ question: q, error: msg });
  } finally {
    state.loading = false;
    renderThread();
    els.threadScrollArea.scrollTop = els.threadScrollArea.scrollHeight;
  }
}

function toggleLeft(force?: boolean): void {
  state.leftOpen = typeof force === 'boolean' ? force : !state.leftOpen;
  els.leftRail.hidden = !state.leftOpen;
}

function toggleRight(force?: boolean): void {
  state.rightOpen = typeof force === 'boolean' ? force : !state.rightOpen;
  els.rightInspector.hidden = !state.rightOpen;
  els.rightResizer.hidden = !state.rightOpen;
}

let isResizing = false;
els.rightResizer.addEventListener('mousedown', () => {
  isResizing = true;
  document.body.style.cursor = 'col-resize';
});
window.addEventListener('mousemove', (e) => {
  if (!isResizing) return;
  const newWidth = Math.min(640, Math.max(320, window.innerWidth - e.clientX));
  els.rightInspector.style.width = `${newWidth}px`;
});
window.addEventListener('mouseup', () => {
  isResizing = false;
  document.body.style.cursor = '';
});

document.getElementById('btn-toggle-left')?.addEventListener('click', () => toggleLeft());
document.getElementById('btn-toggle-right')?.addEventListener('click', () => toggleRight());
document.getElementById('btn-close-inspector')?.addEventListener('click', () => toggleRight(false));
document.getElementById('btn-clear-thread')?.addEventListener('click', () => {
  state.thread = [];
  state.activeCitationKey = null;
  safeStorageRemove(STORAGE_THREAD_KEY);
  renderThread();
});

document.getElementById('btn-copy-accession')?.addEventListener('click', () => {
  const text = els.inspectorAccession.textContent;
  if (text && text !== '--' && navigator.clipboard) {
    navigator.clipboard.writeText(text).catch(() => {});
  }
});

const btnApiSettings = document.getElementById('btn-api-settings');
btnApiSettings?.addEventListener('click', () => {
  const open = els.apiSettingsPopover.hidden;
  els.apiSettingsPopover.hidden = !open;
  btnApiSettings.setAttribute('aria-expanded', String(open));
  els.inputApiUrl.value = state.apiUrl;
});
document.getElementById('btn-close-popover')?.addEventListener('click', () => {
  els.apiSettingsPopover.hidden = true;
  btnApiSettings?.setAttribute('aria-expanded', 'false');
});
document.getElementById('btn-reset-api-url')?.addEventListener('click', () => {
  state.apiUrl = DEFAULT_API_URL;
  els.inputApiUrl.value = DEFAULT_API_URL;
  safeStorageRemove(STORAGE_API_KEY);
  els.apiSettingsPopover.hidden = true;
  void fetchHealth();
  void fetchCompanies();
});
document.getElementById('btn-save-api-url')?.addEventListener('click', () => {
  const val = els.inputApiUrl.value.trim() || DEFAULT_API_URL;
  state.apiUrl = val;
  safeStorageSet(STORAGE_API_KEY, val);
  els.apiSettingsPopover.hidden = true;
  void fetchHealth();
  void fetchCompanies();
});

document.querySelectorAll('.sector-tab').forEach((tab) => {
  tab.addEventListener('click', () => {
    state.sectorFilter = tab.getAttribute('data-sector') || 'All';
    document.querySelectorAll('.sector-tab').forEach((t) => {
      const active = t === tab;
      t.className = `sector-tab px-xs py-xs rounded-xs font-label text-label-sm border ${
        active
          ? 'border-border-hover bg-surface text-on-surface'
          : 'border-border bg-panel text-on-surface-secondary hover:border-border-hover'
      }`;
    });
    renderCompanyLedger(false);
  });
});

els.inputLedgerSearch.addEventListener('input', (e) => {
  state.searchFilter = (e.target as HTMLInputElement).value;
  renderCompanyLedger(false);
});

document.querySelectorAll('.template-card').forEach((card) => {
  card.addEventListener('click', () => {
    const q = card.getAttribute('data-template') || '';
    void submitQuestion(q);
  });
});

els.heroQueryForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const q = els.heroQueryInput.value;
  if (!q.trim()) return;
  els.heroQueryInput.value = '';
  void submitQuestion(q);
});
els.heroQueryInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    els.heroQueryForm.requestSubmit();
  }
});

els.queryForm.addEventListener('submit', (e) => {
  e.preventDefault();
  const q = els.queryInput.value;
  if (!q.trim()) return;
  els.queryInput.value = '';
  els.queryInput.style.height = 'auto';
  void submitQuestion(q);
});
els.queryInput.addEventListener('input', () => {
  els.queryInput.style.height = 'auto';
  els.queryInput.style.height = `${Math.min(160, els.queryInput.scrollHeight)}px`;
});
els.queryInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    els.queryForm.requestSubmit();
  }
});

function renderQuickJump(q: string): void {
  const term = q.trim().toLowerCase();
  const matches = state.companies
    .filter(
      (c) =>
        !term ||
        c.primary_ticker.toLowerCase().includes(term) ||
        c.name.toLowerCase().includes(term),
    )
    .slice(0, 12);

  if (!matches.length) {
    els.quickJumpResults.innerHTML = `<div class="p-md font-mono text-mono-xs text-on-surface-muted">${state.companies.length ? 'No matching tickers' : 'Connect FastAPI to populate tickers'}</div>`;
    return;
  }

  els.quickJumpResults.innerHTML = matches
    .map(
      (c) => `
      <button type="button" data-jump-id="${escapeHtml(c.company_id)}" class="w-full px-md py-sm text-left hover:bg-surface flex items-center justify-between">
        <div>
          <span class="font-mono text-mono-sm font-semibold text-on-surface mr-sm">${escapeHtml(c.primary_ticker)}</span>
          <span class="font-body text-body-sm text-on-surface-secondary">${escapeHtml(c.name)}</span>
        </div>
        <span class="font-mono text-mono-xs text-on-surface-muted">${escapeHtml(c.sector || '')}</span>
      </button>`,
    )
    .join('');

  els.quickJumpResults.querySelectorAll('button').forEach((b) => {
    b.addEventListener('click', () => {
      state.expandedCompanyId = b.getAttribute('data-jump-id');
      toggleLeft(true);
      renderCompanyLedger(false);
      els.quickJumpModal.hidden = true;
      const targetInput = els.emptyLaunchpad.hidden ? els.queryInput : els.heroQueryInput;
      targetInput.focus();
    });
  });
}

function openQuickJump(): void {
  els.quickJumpModal.hidden = false;
  els.quickJumpInput.value = '';
  renderQuickJump('');
  els.quickJumpInput.focus();
}

document.getElementById('btn-quick-jump')?.addEventListener('click', openQuickJump);
document.getElementById('btn-close-quick-jump')?.addEventListener('click', () => {
  els.quickJumpModal.hidden = true;
});
els.quickJumpInput.addEventListener('input', (e) => {
  renderQuickJump((e.target as HTMLInputElement).value);
});
window.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    if (els.quickJumpModal.hidden) openQuickJump();
    else els.quickJumpModal.hidden = true;
  } else if (e.key === 'Escape') {
    els.quickJumpModal.hidden = true;
  }
});

document.getElementById('btn-retry-companies')?.addEventListener('click', () => {
  void fetchHealth();
  void fetchCompanies();
});

refreshIcons();
renderThread();
void fetchHealth();
void fetchCompanies();
