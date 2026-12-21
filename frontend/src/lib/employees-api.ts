// Typed client for the supervised AI-employee API (/v1/employees*).
//
// Every call goes through apiFetch() so the Bearer auth header is attached
// when the local server is running with an API key (see api.ts, #266). The
// server's error bodies are always `{ detail: { code, message } }` with fixed
// sentences — this module surfaces that message verbatim and never invents or
// rewrites it. Nothing here stores, logs, or renders a credential.

import { apiFetch } from './api';

export const EMPLOYEE_STATUSES = [
  'queued',
  'assigned',
  'running',
  'awaiting_approval',
  'completed',
  'failed',
  'timed_out',
  'cancelled',
] as const;

export type EmployeeStatus = (typeof EMPLOYEE_STATUSES)[number];

export const TERMINAL_STATUSES: readonly EmployeeStatus[] = [
  'completed',
  'failed',
  'timed_out',
  'cancelled',
];

export const ACTIVE_STATUSES: readonly EmployeeStatus[] = [
  'queued',
  'assigned',
  'running',
  'awaiting_approval',
];

export function isTerminalStatus(status: string): boolean {
  return (TERMINAL_STATUSES as readonly string[]).includes(status);
}

export function isActiveStatus(status: string): boolean {
  return (ACTIVE_STATUSES as readonly string[]).includes(status);
}

// Review modes the server accepts. `never` (hands-free) is deliberately not
// representable here: the backend rejects it with a fixed error and the UI
// must never offer it.
export const REVIEW_MODES = ['all', 'matters', 'clicks'] as const;
export type ReviewMode = (typeof REVIEW_MODES)[number];

export const REVIEW_MODE_LABELS: Record<ReviewMode, string> = {
  all: 'All — ask before every reviewed step',
  matters: 'Matters — ask before costly steps',
  clicks: 'Clicks — ask before clicks and tab changes',
};

// Built-in step action handlers for the task composer. `ai_task` dispatches
// through the real inference engine; the rest are the local handlers the
// service registers. Every action is still subject to the employee's
// capability and review policy on the server.
export const COMPOSER_ACTIONS = [
  'ai_task',
  'write_document',
  'draft_email',
  'save_screenshot',
  'inspect',
  'wait',
  'open',
  'focus',
] as const;

export type ComposerAction = (typeof COMPOSER_ACTIONS)[number];

// Limits enforced by the backend; mirrored here so the composer can warn
// before submitting. The server remains the authority.
export const MAX_AI_PROMPT_CHARS = 8000;
export const MAX_STEP_TEXT = 5000;
export const MAX_TARGET_LENGTH = 120;
export const MAX_TASK_LENGTH = 2000;
export const MAX_STEPS = 8;
export const MAX_EMPLOYEE_NAME = 80;
export const MAX_EMPLOYEE_ROLE = 200;

export const STEP_EFFECTS = [
  'none',
  'pay',
  'delete',
  'run',
  'send',
  'move',
  'agree',
  'record',
] as const;
export type StepEffect = (typeof STEP_EFFECTS)[number];

// ---------------------------------------------------------------------------
// Types (mirror the JSON returned by src/ultron/employees/employee_router.py)
// ---------------------------------------------------------------------------

export interface RoleProfile {
  profile: string;
  name: string;
  role: string;
  review_mode: ReviewMode;
}

export interface RoleProfileList {
  roles: RoleProfile[];
  count: number;
}

export interface Employee {
  id: string;
  name: string;
  role: string;
  review_mode: ReviewMode;
  profile: string;
  created_at: string;
}

export interface EmployeeList {
  employees: Employee[];
  count: number;
}

export interface CreateEmployeeBody {
  name: string;
  role?: string;
  review_mode?: ReviewMode;
  profile?: string;
}

export interface SeedResult {
  created: Employee[];
  created_count: number;
  count: number;
}

export type StepState =
  | 'waiting'
  | 'running'
  | 'verified'
  | 'failed'
  | 'stopped'
  | 'awaiting_approval';

export interface ExecutionStep {
  index: number;
  action: string;
  state: StepState;
  detail_code: string;
  detail: string;
  verified: boolean;
}

export interface ExecutionApproval {
  index: number;
  decision: 'approved' | 'denied';
  decided_at: string;
}

export interface ExecutionArtifact {
  id: string;
  execution_id: string;
  step_index: number;
  kind: string;
  filename: string;
  size: number;
  sha256: string;
  created_at: string;
}

export interface ArtifactContent {
  id: string;
  execution_id: string;
  kind: string;
  filename: string;
  size: number;
  sha256: string;
  content: string;
}

export interface ExecutionProgress {
  index: number;
  total: number;
  completed: number;
  running: boolean;
  stopped: boolean;
  outcome: 'running' | 'verified' | 'partial' | 'stopped';
  states: string[];
}

export interface Execution {
  id: string;
  employee_id: string;
  task: string;
  status: EmployeeStatus;
  outcome: string;
  progress: ExecutionProgress;
  review_mode: ReviewMode;
  created_at: string;
  updated_at: string;
  finished_at: string;
  error_code: string;
  error_detail: string;
  total_steps: number;
  next_step: number;
  pending_index: number | null;
  assigned_at: string;
  claimed_by: string;
  steps: ExecutionStep[];
  approvals: ExecutionApproval[];
  artifacts: ExecutionArtifact[];
  max_steps: number;
  approval_required_index: number | null;
}

export interface ExecutionList {
  executions: Execution[];
  count: number;
}

export interface StepInput {
  action: ComposerAction | string;
  target?: string;
  text?: string;
  effect?: StepEffect;
  count?: number;
}

export interface StartExecutionBody {
  task: string;
  steps: StepInput[];
}

export type ApprovalDecision = 'approved' | 'denied';

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/**
 * A backend error carrying the HTTP status and the server's fixed message.
 * `code` is the machine-readable `detail.code` when the server supplied one;
 * `message` is ALWAYS the server's own `detail.message` (never paraphrased).
 */
export class EmployeeApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code: string,
  ) {
    super(message);
    this.name = 'EmployeeApiError';
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Extract the server's fixed `detail.{code,message}` from an error body. */
export function parseEmployeeError(status: number, body: unknown): EmployeeApiError {
  if (isRecord(body) && isRecord(body.detail)) {
    const code = typeof body.detail.code === 'string' ? body.detail.code : '';
    const message =
      typeof body.detail.message === 'string' && body.detail.message
        ? body.detail.message
        : `Request failed (HTTP ${status}).`;
    return new EmployeeApiError(message, status, code);
  }
  // FastAPI rejects malformed/extra fields (422) with a string or list detail.
  if (isRecord(body) && typeof body.detail === 'string' && body.detail) {
    return new EmployeeApiError(body.detail, status, '');
  }
  return new EmployeeApiError(`Request failed (HTTP ${status}).`, status, '');
}

const UNREACHABLE_MESSAGE =
  'Could not reach the Ultron API. Check the server status and API URL, then retry.';

async function employeeFetch(path: string, init: RequestInit = {}): Promise<Response> {
  try {
    return await apiFetch(path, init);
  } catch {
    throw new EmployeeApiError(UNREACHABLE_MESSAGE, 0, 'network_error');
  }
}

async function readErrorBody(res: Response): Promise<unknown> {
  try {
    return await res.json();
  } catch {
    return null;
  }
}

async function failure(res: Response): Promise<EmployeeApiError> {
  return parseEmployeeError(res.status, await readErrorBody(res));
}

function jsonInit(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  };
}

// ---------------------------------------------------------------------------
// Role profiles & seeding
// ---------------------------------------------------------------------------

export async function fetchRoleProfiles(): Promise<RoleProfileList> {
  const res = await employeeFetch('/v1/employees/roles');
  if (!res.ok) throw await failure(res);
  const data = await res.json();
  return {
    roles: Array.isArray(data?.roles) ? data.roles : [],
    count: typeof data?.count === 'number' ? data.count : 0,
  };
}

/** Idempotently create any missing built-in role employees. */
export async function seedEmployees(): Promise<SeedResult> {
  const res = await employeeFetch('/v1/employees/seed', { method: 'POST' });
  if (!res.ok) throw await failure(res);
  const data = await res.json();
  return {
    created: Array.isArray(data?.created) ? data.created : [],
    created_count:
      typeof data?.created_count === 'number'
        ? data.created_count
        : Array.isArray(data?.created)
          ? data.created.length
          : 0,
    count: typeof data?.count === 'number' ? data.count : 0,
  };
}

// ---------------------------------------------------------------------------
// Employees
// ---------------------------------------------------------------------------

export async function fetchEmployees(): Promise<EmployeeList> {
  const res = await employeeFetch('/v1/employees');
  if (!res.ok) throw await failure(res);
  const data = await res.json();
  return {
    employees: Array.isArray(data?.employees) ? data.employees : [],
    count: typeof data?.count === 'number' ? data.count : 0,
  };
}

export async function fetchEmployee(employeeId: string): Promise<Employee> {
  const res = await employeeFetch(`/v1/employees/${encodeURIComponent(employeeId)}`);
  if (!res.ok) throw await failure(res);
  return res.json();
}

export async function createEmployee(body: CreateEmployeeBody): Promise<Employee> {
  const res = await employeeFetch('/v1/employees', jsonInit('POST', body));
  if (!res.ok) throw await failure(res);
  return res.json();
}

// ---------------------------------------------------------------------------
// Executions
// ---------------------------------------------------------------------------

export async function fetchEmployeeExecutions(
  employeeId: string,
  limit = 50,
): Promise<ExecutionList> {
  const bounded = Math.max(1, Math.min(Math.trunc(limit) || 50, 200));
  const res = await employeeFetch(
    `/v1/employees/${encodeURIComponent(employeeId)}/executions?limit=${bounded}`,
  );
  if (!res.ok) throw await failure(res);
  const data = await res.json();
  return {
    executions: Array.isArray(data?.executions) ? data.executions : [],
    count: typeof data?.count === 'number' ? data.count : 0,
  };
}

export async function startExecution(
  employeeId: string,
  body: StartExecutionBody,
): Promise<Execution> {
  const res = await employeeFetch(
    `/v1/employees/${encodeURIComponent(employeeId)}/executions`,
    jsonInit('POST', body),
  );
  if (!res.ok) throw await failure(res);
  return res.json();
}

export async function fetchExecution(executionId: string): Promise<Execution> {
  const res = await employeeFetch(
    `/v1/employees/executions/${encodeURIComponent(executionId)}`,
  );
  if (!res.ok) throw await failure(res);
  return res.json();
}

export async function cancelExecution(executionId: string): Promise<Execution> {
  const res = await employeeFetch(
    `/v1/employees/executions/${encodeURIComponent(executionId)}/cancel`,
    { method: 'POST' },
  );
  if (!res.ok) throw await failure(res);
  return res.json();
}

export async function decideExecutionApproval(
  executionId: string,
  stepIndex: number,
  decision: ApprovalDecision,
): Promise<Execution> {
  const res = await employeeFetch(
    `/v1/employees/executions/${encodeURIComponent(executionId)}/approvals/${Math.trunc(stepIndex)}`,
    jsonInit('POST', { decision }),
  );
  if (!res.ok) throw await failure(res);
  return res.json();
}

// ---------------------------------------------------------------------------
// Artifacts
// ---------------------------------------------------------------------------

export async function fetchArtifact(artifactId: string): Promise<ArtifactContent> {
  const res = await employeeFetch(
    `/v1/employees/artifacts/${encodeURIComponent(artifactId)}`,
  );
  if (!res.ok) throw await failure(res);
  return res.json();
}

function filenameFromDisposition(header: string | null, fallback: string): string {
  if (!header) return fallback;
  const match = /filename\*?=(?:UTF-8''|")?([^";]+)"?/i.exec(header);
  if (!match) return fallback;
  try {
    return decodeURIComponent(match[1].trim()) || fallback;
  } catch {
    return match[1].trim() || fallback;
  }
}

/**
 * Download an artifact through the authenticated API call and save it via a
 * Blob URL. A plain <a href> is not enough: the endpoint needs the Bearer
 * header that apiFetch attaches, and the JSON error body must be surfaced as
 * a message, not navigated to.
 */
export async function downloadArtifact(
  artifactId: string,
  fallbackName = 'artifact.txt',
): Promise<{ filename: string; size: number }> {
  const res = await employeeFetch(
    `/v1/employees/artifacts/${encodeURIComponent(artifactId)}/download`,
  );
  if (!res.ok) throw await failure(res);
  const blob = await res.blob();
  const filename = filenameFromDisposition(
    res.headers.get('content-disposition'),
    fallbackName,
  );
  const url = URL.createObjectURL(blob);
  try {
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    anchor.rel = 'noopener';
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  } finally {
    // Give the browser a tick to start the download before revoking.
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }
  return { filename, size: blob.size };
}

// ---------------------------------------------------------------------------
// Pure helpers (used by the UI and directly testable under node)
// ---------------------------------------------------------------------------

export const INACTIVE_FILTER = 'inactive';

export type RosterFilter = 'all' | 'active' | 'awaiting_approval' | 'inflight';

export interface EmployeeRow {
  employee: Employee;
  latest: Execution | null;
  activeCount: number;
  executionCount: number;
}

/** Build the roster rows by pairing employees with their recent executions. */
export function buildRoster(
  employees: readonly Employee[],
  executionsByEmployee: Record<string, Execution[] | undefined>,
): EmployeeRow[] {
  return employees.map((employee) => {
    const executions = executionsByEmployee[employee.id] ?? [];
    const activeCount = executions.filter((e) => isActiveStatus(e.status)).length;
    return {
      employee,
      latest: executions[0] ?? null,
      activeCount,
      executionCount: executions.length,
    };
  });
}

export interface RosterQuery {
  search?: string;
  role?: string;
  status?: string;
}

/**
 * Filter roster rows by free-text search (name, role, profile), role, and the
 * status of their most recent execution. `status: 'inactive'` matches
 * employees with no execution yet; an empty search/role/status means "any".
 */
export function filterRoster(rows: readonly EmployeeRow[], query: RosterQuery): EmployeeRow[] {
  const needle = (query.search ?? '').trim().toLowerCase();
  const role = (query.role ?? '').trim();
  const status = (query.status ?? '').trim();
  return rows.filter((row) => {
    const { employee, latest } = row;
    if (role && employee.role !== role) return false;
    if (status) {
      if (status === INACTIVE_FILTER) {
        if (latest !== null) return false;
      } else if (latest?.status !== status) {
        return false;
      }
    }
    if (!needle) return true;
    const haystack = `${employee.name} ${employee.role} ${employee.profile}`.toLowerCase();
    return haystack.includes(needle);
  });
}

/** Distinct roles present in the roster, sorted, for the role filter select. */
export function rosterRoles(employees: readonly Employee[]): string[] {
  const roles = new Set<string>();
  for (const employee of employees) {
    if (employee.role) roles.add(employee.role);
  }
  return [...roles].sort((a, b) => a.localeCompare(b));
}

export interface StepValidation {
  ok: boolean;
  errors: string[];
  step: StepInput | null;
}

/** Client-side mirror of the backend's step limits (never the authority). */
export function validateStepInput(raw: StepInput): StepValidation {
  const errors: string[] = [];
  const action = typeof raw.action === 'string' ? raw.action : '';
  if (!action) errors.push('Choose an action.');
  const text = raw.text ?? '';
  const target = raw.target ?? '';
  if (action === 'ai_task') {
    // The backend allows a longer prompt for ai_task; every other action keeps
    // the 5,000-character text cap. Mirrored per action, never the authority.
    if (!text.trim()) errors.push('Enter a prompt for the AI task.');
    if (text.length > MAX_AI_PROMPT_CHARS) {
      errors.push(`Prompt must be ${MAX_AI_PROMPT_CHARS} characters or fewer.`);
    }
  } else if (text.length > MAX_STEP_TEXT) {
    errors.push(`Text must be ${MAX_STEP_TEXT} characters or fewer.`);
  }
  if (target.length > MAX_TARGET_LENGTH) {
    errors.push(`Target must be ${MAX_TARGET_LENGTH} characters or fewer.`);
  }
  if (action === 'write_document' || action === 'draft_email') {
    if (!text.trim()) errors.push('Enter the text to save.');
  }
  if (action === 'save_screenshot' && !text.trim()) {
    errors.push('Paste a PNG data URL for the screenshot.');
  }
  if (errors.length) return { ok: false, errors, step: null };
  const step: StepInput = { action, text, target };
  if (raw.effect && raw.effect !== 'none') step.effect = raw.effect;
  if (raw.count && raw.count > 0) step.count = Math.trunc(raw.count);
  return { ok: true, errors: [], step };
}

/** Human-readable elapsed/timestamp for an ISO date, or an empty string. */
export function formatTimestamp(iso: string | null | undefined): string {
  if (!iso) return '';
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return '';
  return date.toLocaleString();
}
