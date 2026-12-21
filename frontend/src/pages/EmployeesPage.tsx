import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { toast } from 'sonner';
import {
  AlertTriangle,
  Ban,
  Bot,
  Check,
  CheckCircle2,
  Clock,
  Download,
  FileText,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  Search,
  ShieldAlert,
  Sparkles,
  Users,
  X,
  XCircle,
} from 'lucide-react';
import {
  COMPOSER_ACTIONS,
  EMPLOYEE_STATUSES,
  INACTIVE_FILTER,
  MAX_AI_PROMPT_CHARS,
  MAX_EMPLOYEE_NAME,
  MAX_EMPLOYEE_ROLE,
  MAX_STEP_TEXT,
  MAX_TARGET_LENGTH,
  MAX_TASK_LENGTH,
  REVIEW_MODES,
  REVIEW_MODE_LABELS,
  TERMINAL_STATUSES,
  EmployeeApiError,
  buildRoster,
  cancelExecution,
  createEmployee,
  decideExecutionApproval,
  downloadArtifact,
  fetchArtifact,
  fetchEmployeeExecutions,
  fetchEmployees,
  fetchExecution,
  fetchRoleProfiles,
  filterRoster,
  formatTimestamp,
  isTerminalStatus,
  rosterRoles,
  seedEmployees,
  startExecution,
  validateStepInput,
} from '../lib/employees-api';
import type {
  ArtifactContent,
  ComposerAction,
  Employee,
  EmployeeRow,
  Execution,
  ExecutionArtifact,
  RoleProfile,
  RosterQuery,
  ReviewMode,
} from '../lib/employees-api';
import {
  ExecutionSession,
  IDLE_SESSION,
  loadRosterExecutions,
} from '../lib/execution-session';
import type { SessionState } from '../lib/execution-session';

// ---------------------------------------------------------------------------
// Presentation helpers (shared design tokens with the rest of the app)
// ---------------------------------------------------------------------------

const STATUS_COLOR: Record<string, string> = {
  queued: 'var(--color-text-tertiary)',
  assigned: 'var(--color-accent-purple)',
  running: 'var(--color-accent)',
  awaiting_approval: 'var(--color-warning)',
  completed: 'var(--color-success)',
  failed: 'var(--color-error)',
  timed_out: 'var(--color-warning)',
  cancelled: 'var(--color-text-tertiary)',
};

function statusColor(status: string): string {
  return STATUS_COLOR[status] ?? 'var(--color-text-tertiary)';
}

function statusLabel(status: string): string {
  return status.replace(/_/g, ' ');
}

function errorText(error: unknown): string {
  if (error instanceof Error) return error.message;
  return String(error);
}

function errorMeta(error: unknown): { status: number | null; code: string } {
  if (error instanceof EmployeeApiError) {
    return { status: error.status, code: error.code };
  }
  return { status: null, code: '' };
}

function formatBytes(size: number): string {
  if (!Number.isFinite(size) || size < 0) return '0 B';
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KiB`;
  return `${(size / (1024 * 1024)).toFixed(1)} MiB`;
}

export function StatusBadge({ status }: { status: string }) {
  const color = statusColor(status);
  return (
    <span
      className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full text-xs font-medium whitespace-nowrap"
      style={{ background: `color-mix(in srgb, ${color} 14%, transparent)`, color }}
      title={status}
    >
      <span
        aria-hidden="true"
        className="w-1.5 h-1.5 rounded-full inline-block"
        style={{ background: color }}
      />
      {statusLabel(status)}
    </span>
  );
}

export function ErrorBanner({
  message,
  code,
  status,
}: {
  message: string;
  code?: string;
  status?: number | null;
}) {
  return (
    <div
      role="alert"
      className="flex items-start gap-2 px-3 py-2 rounded-lg text-sm"
      style={{
        background: 'color-mix(in srgb, var(--color-error) 10%, transparent)',
        border: '1px solid color-mix(in srgb, var(--color-error) 30%, transparent)',
        color: 'var(--color-text)',
      }}
    >
      <AlertTriangle size={15} style={{ color: 'var(--color-error)', marginTop: 2 }} />
      <div className="flex-1 min-w-0">
        <div className="break-words">{message}</div>
        {(code || (status && status > 0)) && (
          <div
            className="text-[11px] mt-0.5 font-mono"
            style={{ color: 'var(--color-text-tertiary)' }}
          >
            {[code, status && status > 0 ? `HTTP ${status}` : '']
              .filter(Boolean)
              .join(' · ')}
          </div>
        )}
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Empty state
// ---------------------------------------------------------------------------

export function EmptyEmployeesState({
  onSeed,
  busy,
}: {
  onSeed?: () => void;
  busy?: boolean;
}) {
  return (
    <div
      className="rounded-xl p-10 text-center flex flex-col items-center gap-3"
      style={{ background: 'var(--color-surface)', border: '1px dashed var(--color-border)' }}
      data-testid="employees-empty-state"
    >
      <Users size={28} style={{ color: 'var(--color-text-tertiary)' }} />
      <h2 className="text-base font-semibold" style={{ color: 'var(--color-text)' }}>
        No AI employees yet
      </h2>
      <p className="text-sm max-w-md" style={{ color: 'var(--color-text-secondary)' }}>
        Seed the ten built-in role profiles to get started, or create your own employee with a
        name, role and review mode. Employees are created on the server — nothing is shown
        here until it exists there.
      </p>
      {onSeed && (
        <button
          onClick={onSeed}
          disabled={busy}
          className="mt-1 flex items-center gap-2 px-4 py-2 rounded-lg text-sm font-medium cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
          style={{
            background: 'var(--color-accent)',
            color: 'var(--color-on-accent)',
          }}
        >
          {busy ? (
            <Loader2 size={14} className="animate-spin" />
          ) : (
            <Sparkles size={14} />
          )}
          Seed 10 AI Employees
        </button>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Roster (pure, renders from props)
// ---------------------------------------------------------------------------

export function EmployeeRoster({
  rows,
  totalCount,
  roles,
  query,
  onQueryChange,
  selectedEmployeeId,
  onSelect,
  onRefresh,
  refreshing,
  failedIds,
}: {
  rows: EmployeeRow[];
  totalCount: number;
  roles: string[];
  query: RosterQuery;
  onQueryChange: (next: RosterQuery) => void;
  selectedEmployeeId: string | null;
  onSelect: (employeeId: string) => void;
  onRefresh?: () => void;
  refreshing?: boolean;
  failedIds?: string[];
}) {
  const failed = failedIds ?? [];
  return (
    <section
      className="rounded-xl flex flex-col min-h-0"
      style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}
      aria-label="Employee roster"
    >
      <div
        className="flex flex-wrap items-center gap-2 p-3"
        style={{ borderBottom: '1px solid var(--color-border)' }}
      >
        <div
          className="flex items-center gap-2 px-3 py-1.5 rounded-lg text-sm flex-1 min-w-[160px]"
          style={{ background: 'var(--color-bg-secondary)', border: '1px solid var(--color-border)' }}
        >
          <Search size={14} style={{ color: 'var(--color-text-tertiary)' }} />
          <input
            type="text"
            aria-label="Search employees"
            placeholder="Search by name, role or profile..."
            value={query.search ?? ''}
            onChange={(e) => onQueryChange({ ...query, search: e.target.value })}
            className="flex-1 bg-transparent outline-none text-sm min-w-0"
            style={{ color: 'var(--color-text)' }}
          />
        </div>
        <select
          aria-label="Filter by role"
          value={query.role ?? ''}
          onChange={(e) => onQueryChange({ ...query, role: e.target.value })}
          className="px-2 py-1.5 rounded-lg text-xs"
          style={{
            background: 'var(--color-bg-secondary)',
            border: '1px solid var(--color-border)',
            color: 'var(--color-text)',
          }}
        >
          <option value="">All roles</option>
          {roles.map((role) => (
            <option key={role} value={role}>
              {role}
            </option>
          ))}
        </select>
        <select
          aria-label="Filter by status"
          value={query.status ?? ''}
          onChange={(e) => onQueryChange({ ...query, status: e.target.value })}
          className="px-2 py-1.5 rounded-lg text-xs"
          style={{
            background: 'var(--color-bg-secondary)',
            border: '1px solid var(--color-border)',
            color: 'var(--color-text)',
          }}
        >
          <option value="">All statuses</option>
          {EMPLOYEE_STATUSES.map((status) => (
            <option key={status} value={status}>
              {statusLabel(status)}
            </option>
          ))}
          <option value={INACTIVE_FILTER}>no executions yet</option>
        </select>
        {onRefresh && (
          <button
            onClick={onRefresh}
            disabled={refreshing}
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs cursor-pointer disabled:opacity-50"
            style={{
              background: 'var(--color-bg-secondary)',
              border: '1px solid var(--color-border)',
              color: 'var(--color-text-secondary)',
            }}
          >
            <RefreshCw size={12} className={refreshing ? 'animate-spin' : undefined} />
            Refresh
          </button>
        )}
        <span className="text-xs ml-auto" style={{ color: 'var(--color-text-tertiary)' }}>
          {rows.length} of {totalCount}
        </span>
      </div>

      {failed.length > 0 && (
        <div
          className="px-3 py-1.5 text-xs"
          style={{ color: 'var(--color-warning)', borderBottom: '1px solid var(--color-border)' }}
        >
          Recent executions could not be loaded for {failed.length} employee
          {failed.length === 1 ? '' : 's'}.
        </div>
      )}

      {rows.length === 0 ? (
        <div
          className="p-8 text-center text-sm"
          style={{ color: 'var(--color-text-tertiary)' }}
          data-testid="roster-no-matches"
        >
          No employees match the current filters.
        </div>
      ) : (
        <ul className="divide-y" style={{ borderColor: 'var(--color-border)' }}>
          {rows.map((row) => {
            const selected = row.employee.id === selectedEmployeeId;
            const latestStatus = row.latest?.status ?? null;
            return (
              <li key={row.employee.id}>
                <button
                  onClick={() => onSelect(row.employee.id)}
                  data-employee-id={row.employee.id}
                  aria-pressed={selected}
                  className="w-full text-left px-3 py-2.5 flex items-center gap-3 transition-colors cursor-pointer"
                  style={{
                    background: selected ? 'var(--color-accent-subtle)' : 'transparent',
                  }}
                >
                  <div
                    className="w-8 h-8 rounded-lg flex items-center justify-center shrink-0"
                    style={{
                      background: 'var(--color-bg-secondary)',
                      color: 'var(--color-accent)',
                    }}
                  >
                    <Bot size={16} />
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2">
                      <span
                        className="text-sm font-medium truncate"
                        style={{ color: 'var(--color-text)' }}
                      >
                        {row.employee.name}
                      </span>
                      {row.employee.profile && (
                        <span
                          className="text-[10px] px-1.5 py-0.5 rounded font-mono"
                          style={{
                            background: 'var(--color-bg-secondary)',
                            color: 'var(--color-text-tertiary)',
                          }}
                        >
                          {row.employee.profile}
                        </span>
                      )}
                    </div>
                    <div
                      className="text-xs truncate"
                      style={{ color: 'var(--color-text-secondary)' }}
                    >
                      {row.employee.role || 'no role'} · review: {row.employee.review_mode} ·{' '}
                      {row.executionCount} execution{row.executionCount === 1 ? '' : 's'}
                      {row.activeCount > 0 ? ` · ${row.activeCount} active` : ''}
                    </div>
                  </div>
                  {latestStatus ? (
                    <StatusBadge status={latestStatus} />
                  ) : (
                    <span
                      className="text-[11px]"
                      style={{ color: 'var(--color-text-tertiary)' }}
                    >
                      no runs
                    </span>
                  )}
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
}

// ---------------------------------------------------------------------------
// Create employee form
// ---------------------------------------------------------------------------

export function CreateEmployeeForm({
  roles,
  busy,
  error,
  onCreate,
}: {
  roles: RoleProfile[];
  busy?: boolean;
  error?: string | null;
  onCreate: (body: {
    name: string;
    role: string;
    review_mode: ReviewMode;
    profile: string;
  }) => void;
}) {
  const [name, setName] = useState('');
  const [role, setRole] = useState('');
  const [profile, setProfile] = useState('');
  const [reviewMode, setReviewMode] = useState<ReviewMode>('all');
  const [localError, setLocalError] = useState<string | null>(null);

  const submit = () => {
    const cleaned = name.trim();
    if (!cleaned) {
      setLocalError('Employee name is required.');
      return;
    }
    if (cleaned.length > MAX_EMPLOYEE_NAME) {
      setLocalError(`Employee name must be ${MAX_EMPLOYEE_NAME} characters or fewer.`);
      return;
    }
    if (role.trim().length > MAX_EMPLOYEE_ROLE) {
      setLocalError(`Role must be ${MAX_EMPLOYEE_ROLE} characters or fewer.`);
      return;
    }
    setLocalError(null);
    onCreate({
      name: cleaned,
      role: role.trim(),
      review_mode: reviewMode,
      profile,
    });
  };

  const applyProfile = (value: string) => {
    setProfile(value);
    const template = roles.find((r) => r.profile === value);
    if (template) {
      if (!name.trim()) setName(template.name);
      if (!role.trim()) setRole(template.role);
      setReviewMode(REVIEW_MODES.includes(template.review_mode) ? template.review_mode : 'all');
    }
  };

  const shownError = localError ?? error ?? null;

  return (
    <section
      className="rounded-xl p-3 flex flex-col gap-2"
      style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}
      aria-label="Create employee"
    >
      <h2
        className="text-sm font-semibold flex items-center gap-2"
        style={{ color: 'var(--color-text)' }}
      >
        <Plus size={14} /> Create employee
      </h2>
      <div className="grid grid-cols-2 gap-2">
        <input
          aria-label="Employee name"
          placeholder="Name"
          value={name}
          maxLength={MAX_EMPLOYEE_NAME}
          onChange={(e) => setName(e.target.value)}
          className="px-3 py-1.5 rounded-lg text-sm bg-transparent"
          style={{ border: '1px solid var(--color-border)', color: 'var(--color-text)' }}
        />
        <input
          aria-label="Employee role"
          placeholder="Role (e.g. research)"
          value={role}
          maxLength={MAX_EMPLOYEE_ROLE}
          onChange={(e) => setRole(e.target.value)}
          className="px-3 py-1.5 rounded-lg text-sm bg-transparent"
          style={{ border: '1px solid var(--color-border)', color: 'var(--color-text)' }}
        />
        <select
          aria-label="Role profile"
          value={profile}
          onChange={(e) => applyProfile(e.target.value)}
          className="px-2 py-1.5 rounded-lg text-sm"
          style={{
            background: 'var(--color-bg-secondary)',
            border: '1px solid var(--color-border)',
            color: 'var(--color-text)',
          }}
        >
          <option value="">No profile (custom)</option>
          {roles.map((r) => (
            <option key={r.profile} value={r.profile}>
              {r.name} ({r.profile})
            </option>
          ))}
        </select>
        <select
          aria-label="Review mode"
          value={reviewMode}
          onChange={(e) => setReviewMode(e.target.value as ReviewMode)}
          className="px-2 py-1.5 rounded-lg text-sm"
          style={{
            background: 'var(--color-bg-secondary)',
            border: '1px solid var(--color-border)',
            color: 'var(--color-text)',
          }}
        >
          {REVIEW_MODES.map((mode) => (
            <option key={mode} value={mode}>
              {REVIEW_MODE_LABELS[mode]}
            </option>
          ))}
        </select>
      </div>
      <p className="text-[11px]" style={{ color: 'var(--color-text-tertiary)' }}>
        Hands-free mode is not available. Every capability is still checked on the server and
        every reviewed step still asks for approval.
      </p>
      {shownError && <ErrorBanner message={shownError} />}
      <div className="flex justify-end">
        <button
          onClick={submit}
          disabled={busy}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer disabled:opacity-50"
          style={{ background: 'var(--color-bg-secondary)', border: '1px solid var(--color-border)', color: 'var(--color-text)' }}
        >
          {busy ? <Loader2 size={12} className="animate-spin" /> : <Plus size={12} />}
          Create Employee
        </button>
      </div>
    </section>
  );
}

// ---------------------------------------------------------------------------
// Task composer
// ---------------------------------------------------------------------------

export interface ComposerState {
  action: ComposerAction;
  task: string;
  target: string;
  text: string;
}

const DEFAULT_COMPOSER: ComposerState = {
  action: 'ai_task',
  task: '',
  target: '',
  text: '',
};

const ACTION_PLACEHOLDER: Record<ComposerAction, string> = {
  ai_task: 'Prompt for the model (up to 8,000 characters). It runs only after you approve the step.',
  write_document: 'Document text to write into ~/documents.',
  draft_email: 'Email body to save as a draft summary in ~/documents.',
  save_screenshot: 'PNG data URL (data:image/png;base64,...) to save into ~/pictures.',
  inspect: 'Optional note for this checkpoint.',
  wait: 'Optional note for this checkpoint.',
  open: 'Optional note for this checkpoint.',
  focus: 'Optional note for this checkpoint.',
};

export function TaskComposer({
  employee,
  busy,
  error,
  onSubmit,
}: {
  employee: Employee;
  busy?: boolean;
  error?: string | null;
  onSubmit: (body: { task: string; step: { action: string; target?: string; text?: string } }) => void;
}) {
  const [form, setForm] = useState<ComposerState>(DEFAULT_COMPOSER);
  const [localError, setLocalError] = useState<string | null>(null);

  const update = (patch: Partial<ComposerState>) => setForm((prev) => ({ ...prev, ...patch }));

  const limit = form.action === 'ai_task' ? MAX_AI_PROMPT_CHARS : MAX_STEP_TEXT;

  const submit = () => {
    const task = form.task.trim() || form.text.trim().slice(0, MAX_TASK_LENGTH);
    if (!task) {
      setLocalError('Task is required.');
      return;
    }
    if (task.length > MAX_TASK_LENGTH) {
      setLocalError(`Task must be ${MAX_TASK_LENGTH} characters or fewer.`);
      return;
    }
    const validated = validateStepInput({
      action: form.action,
      text: form.text,
      target: form.target,
    });
    if (!validated.ok || !validated.step) {
      setLocalError(validated.errors.join(' '));
      return;
    }
    setLocalError(null);
    onSubmit({
      task,
      step: {
        action: validated.step.action,
        ...(validated.step.target ? { target: validated.step.target } : {}),
        ...(validated.step.text ? { text: validated.step.text } : {}),
      },
    });
  };

  const shownError = localError ?? error ?? null;

  return (
    <section
      className="rounded-xl p-3 flex flex-col gap-2"
      style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}
      aria-label="Submit task"
    >
      <h2
        className="text-sm font-semibold flex items-center gap-2"
        style={{ color: 'var(--color-text)' }}
      >
        <Play size={14} /> Submit task for {employee.name}
      </h2>
      <div className="grid grid-cols-2 gap-2">
        <input
          aria-label="Task name"
          placeholder="Task (e.g. Draft the weekly summary)"
          value={form.task}
          maxLength={MAX_TASK_LENGTH}
          onChange={(e) => update({ task: e.target.value })}
          className="px-3 py-1.5 rounded-lg text-sm bg-transparent"
          style={{ border: '1px solid var(--color-border)', color: 'var(--color-text)' }}
        />
        <select
          aria-label="Action"
          value={form.action}
          onChange={(e) => update({ action: e.target.value as ComposerAction })}
          className="px-2 py-1.5 rounded-lg text-sm"
          style={{
            background: 'var(--color-bg-secondary)',
            border: '1px solid var(--color-border)',
            color: 'var(--color-text)',
          }}
        >
          {COMPOSER_ACTIONS.map((action) => (
            <option key={action} value={action}>
              {action}
            </option>
          ))}
        </select>
      </div>
      <input
        aria-label="Target filename"
        placeholder="Target filename (optional, e.g. summary.md)"
        value={form.target}
        maxLength={MAX_TARGET_LENGTH}
        onChange={(e) => update({ target: e.target.value })}
        className="px-3 py-1.5 rounded-lg text-sm bg-transparent"
        style={{ border: '1px solid var(--color-border)', color: 'var(--color-text)' }}
      />
      <textarea
        aria-label="Step text or prompt"
        placeholder={ACTION_PLACEHOLDER[form.action]}
        value={form.text}
        maxLength={limit}
        rows={5}
        onChange={(e) => update({ text: e.target.value })}
        className="px-3 py-2 rounded-lg text-sm bg-transparent resize-y"
        style={{ border: '1px solid var(--color-border)', color: 'var(--color-text)' }}
      />
      <div className="flex items-center gap-2">
        <span className="text-[11px] font-mono" style={{ color: 'var(--color-text-tertiary)' }}>
          {form.text.length}/{limit}
        </span>
        {form.action === 'ai_task' && (
          <span className="text-[11px]" style={{ color: 'var(--color-text-tertiary)' }}>
            requires the network:fetch capability and pauses for approval
          </span>
        )}
        <button
          onClick={submit}
          disabled={busy}
          className="ml-auto flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer disabled:opacity-50"
          style={{ background: 'var(--color-accent)', color: 'var(--color-on-accent)' }}
        >
          {busy ? <Loader2 size={12} className="animate-spin" /> : <Play size={12} />}
          Start Execution
        </button>
      </div>
      {shownError && <ErrorBanner message={shownError} />}
    </section>
  );
}

// ---------------------------------------------------------------------------
// Artifact list + viewer
// ---------------------------------------------------------------------------

export function ArtifactList({
  artifacts,
  onView,
  onDownload,
  viewingId,
  downloadingId,
}: {
  artifacts: ExecutionArtifact[];
  onView?: (artifact: ExecutionArtifact) => void;
  onDownload?: (artifact: ExecutionArtifact) => void;
  viewingId?: string | null;
  downloadingId?: string | null;
}) {
  if (artifacts.length === 0) return null;
  return (
    <div className="flex flex-col gap-1.5" data-testid="artifact-list">
      <h3 className="text-xs font-semibold" style={{ color: 'var(--color-text-secondary)' }}>
        Artifacts
      </h3>
      <ul className="flex flex-col gap-1.5">
        {artifacts.map((artifact) => (
          <li
            key={artifact.id}
            className="flex items-center gap-2 px-2.5 py-2 rounded-lg text-xs"
            style={{
              background: 'var(--color-bg-secondary)',
              border: '1px solid var(--color-border)',
            }}
            data-artifact-id={artifact.id}
          >
            <FileText size={14} style={{ color: 'var(--color-accent)' }} />
            <div className="flex-1 min-w-0">
              <div className="font-medium truncate" style={{ color: 'var(--color-text)' }}>
                {artifact.filename}
              </div>
              <div
                className="font-mono text-[10px] truncate"
                style={{ color: 'var(--color-text-tertiary)' }}
              >
                {artifact.kind} · {formatBytes(artifact.size)} · sha256{' '}
                {artifact.sha256.slice(0, 12)}… · step {artifact.step_index + 1}
              </div>
            </div>
            {onView && artifact.kind !== 'screenshot' && (
              <button
                onClick={() => onView(artifact)}
                disabled={viewingId === artifact.id}
                className="px-2 py-1 rounded text-[11px] cursor-pointer disabled:opacity-50"
                style={{
                  background: 'var(--color-bg-tertiary)',
                  color: 'var(--color-text-secondary)',
                }}
              >
                {viewingId === artifact.id ? 'Loading…' : 'View'}
              </button>
            )}
            {onDownload && (
              <button
                onClick={() => onDownload(artifact)}
                disabled={downloadingId === artifact.id}
                className="flex items-center gap-1 px-2 py-1 rounded text-[11px] cursor-pointer disabled:opacity-50"
                style={{
                  background: 'var(--color-bg-tertiary)',
                  color: 'var(--color-text-secondary)',
                }}
              >
                {downloadingId === artifact.id ? (
                  <Loader2 size={10} className="animate-spin" />
                ) : (
                  <Download size={10} />
                )}
                Download
              </button>
            )}
          </li>
        ))}
      </ul>
    </div>
  );
}

export function ArtifactViewer({
  artifact,
  error,
  onClose,
}: {
  artifact: ArtifactContent | null;
  error?: string | null;
  onClose?: () => void;
}) {
  if (error) {
    return (
      <div className="flex flex-col gap-2">
        <ErrorBanner message={error} />
      </div>
    );
  }
  if (!artifact) return null;
  return (
    <div
      className="rounded-lg flex flex-col gap-2"
      style={{ background: 'var(--color-code-bg)', border: '1px solid var(--color-border)' }}
      data-testid="artifact-viewer"
    >
      <div
        className="flex items-center gap-2 px-3 py-2"
        style={{ borderBottom: '1px solid var(--color-border)' }}
      >
        <FileText size={14} style={{ color: 'var(--color-accent)' }} />
        <span className="text-xs font-medium truncate" style={{ color: 'var(--color-text)' }}>
          {artifact.filename}
        </span>
        <span
          className="font-mono text-[10px] ml-auto"
          style={{ color: 'var(--color-text-tertiary)' }}
        >
          {artifact.kind} · {formatBytes(artifact.size)}
        </span>
        {onClose && (
          <button
            onClick={onClose}
            aria-label="Close artifact viewer"
            className="p-0.5 rounded cursor-pointer"
            style={{ color: 'var(--color-text-tertiary)' }}
          >
            <X size={14} />
          </button>
        )}
      </div>
      <pre
        className="px-3 py-2 text-xs whitespace-pre-wrap break-words max-h-72 overflow-y-auto font-mono"
        style={{ color: 'var(--color-text)' }}
      >
        {artifact.content}
      </pre>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Execution monitor
// ---------------------------------------------------------------------------

export function ExecutionMonitor({
  state,
  onApprove,
  onDeny,
  onCancel,
  onViewArtifact,
  onDownloadArtifact,
  artifactContent,
  artifactError,
  onCloseArtifact,
  viewingId,
  downloadingId,
}: {
  state: SessionState;
  onApprove?: (index: number) => void;
  onDeny?: (index: number) => void;
  onCancel?: () => void;
  onViewArtifact?: (artifact: ExecutionArtifact) => void;
  onDownloadArtifact?: (artifact: ExecutionArtifact) => void;
  artifactContent?: ArtifactContent | null;
  artifactError?: string | null;
  onCloseArtifact?: () => void;
  viewingId?: string | null;
  downloadingId?: string | null;
}) {
  const { execution, phase, error, busy } = state;

  if (phase === 'idle' && !execution && !error) {
    return null;
  }

  if (phase === 'starting' && !execution) {
    return (
      <section
        className="rounded-xl p-4 flex items-center gap-2 text-sm"
        style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', color: 'var(--color-text-secondary)' }}
        aria-label="Execution monitor"
      >
        <Loader2 size={14} className="animate-spin" />
        Starting execution…
      </section>
    );
  }

  if (!execution) {
    return (
      <section
        className="rounded-xl p-3 flex flex-col gap-2"
        style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}
        aria-label="Execution monitor"
      >
        {error ? (
          <ErrorBanner message={error.message} code={errorMeta(error).code} status={errorMeta(error).status} />
        ) : null}
      </section>
    );
  }

  const terminal = isTerminalStatus(execution.status);
  const approvalIndex = execution.approval_required_index ?? execution.pending_index;
  const awaiting = execution.status === 'awaiting_approval' && approvalIndex !== null;
  const progress = execution.progress;

  return (
    <section
      className="rounded-xl p-3 flex flex-col gap-3"
      style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}
      aria-label="Execution monitor"
      data-testid="execution-monitor"
    >
      <div className="flex items-center gap-2 flex-wrap">
        <span className="text-sm font-medium" style={{ color: 'var(--color-text)' }}>
          {execution.task}
        </span>
        <StatusBadge status={execution.status} />
        <span className="text-[11px] font-mono" style={{ color: 'var(--color-text-tertiary)' }}>
          {execution.id}
        </span>
        <span className="text-[11px] ml-auto" style={{ color: 'var(--color-text-tertiary)' }}>
          outcome: {execution.outcome || '—'} · review: {execution.review_mode}
        </span>
      </div>

      {/* Progress bar */}
      <div className="flex items-center gap-2">
        <div
          className="flex-1 h-1.5 rounded-full overflow-hidden"
          style={{ background: 'var(--color-bg-tertiary)' }}
        >
          <div
            className="h-full rounded-full transition-all"
            style={{
              width: `${progress.total > 0 ? Math.round((progress.completed / progress.total) * 100) : 0}%`,
              background: 'var(--color-accent)',
            }}
          />
        </div>
        <span className="text-[11px] font-mono" style={{ color: 'var(--color-text-tertiary)' }}>
          {progress.completed}/{progress.total} steps verified
        </span>
      </div>

      {/* Human-in-the-loop approval bar */}
      {awaiting && (
        <div
          className="flex items-center gap-2 flex-wrap px-3 py-2 rounded-lg"
          style={{
            background: 'color-mix(in srgb, var(--color-warning) 12%, transparent)',
            border: '1px solid color-mix(in srgb, var(--color-warning) 35%, transparent)',
          }}
          data-testid="approval-bar"
        >
          <ShieldAlert size={15} style={{ color: 'var(--color-warning)' }} />
          <span className="text-xs flex-1 min-w-[180px]" style={{ color: 'var(--color-text)' }}>
            Step {approvalIndex + 1} ({execution.steps[approvalIndex]?.action ?? 'action'}) is
            waiting for your approval. Nothing runs until you decide.
          </span>
          <button
            onClick={() => onApprove?.(approvalIndex)}
            disabled={busy}
            className="flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer disabled:opacity-50"
            style={{ background: 'var(--color-success)', color: 'var(--color-on-accent)' }}
          >
            <Check size={12} /> Approve
          </button>
          <button
            onClick={() => onDeny?.(approvalIndex)}
            disabled={busy}
            className="flex items-center gap-1 px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer disabled:opacity-50"
            style={{
              background: 'color-mix(in srgb, var(--color-error) 15%, transparent)',
              color: 'var(--color-error)',
            }}
          >
            <X size={12} /> Reject
          </button>
        </div>
      )}

      {/* Cancel */}
      {!terminal && onCancel && (
        <div className="flex justify-end">
          <button
            onClick={onCancel}
            disabled={busy}
            className="flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs cursor-pointer disabled:opacity-50"
            style={{
              background: 'color-mix(in srgb, var(--color-error) 10%, transparent)',
              color: 'var(--color-error)',
            }}
          >
            <Ban size={12} /> Cancel execution
          </button>
        </div>
      )}

      {/* Error from the last action or the execution itself */}
      {error ? (
        <ErrorBanner message={error.message} code={errorMeta(error).code} status={errorMeta(error).status} />
      ) : null}
      {execution.error_code && execution.error_detail && (
        <ErrorBanner message={execution.error_detail} code={execution.error_code} />
      )}

      {/* Steps */}
      <ol className="flex flex-col gap-1">
        {execution.steps.map((step) => (
          <li
            key={step.index}
            className="flex items-center gap-2 px-2 py-1.5 rounded-lg text-xs"
            style={{ background: 'var(--color-bg-secondary)' }}
          >
            {step.state === 'verified' ? (
              <CheckCircle2 size={13} style={{ color: 'var(--color-success)' }} />
            ) : step.state === 'failed' ? (
              <XCircle size={13} style={{ color: 'var(--color-error)' }} />
            ) : step.state === 'stopped' ? (
              <Ban size={13} style={{ color: 'var(--color-text-tertiary)' }} />
            ) : step.state === 'awaiting_approval' ? (
              <Clock size={13} style={{ color: 'var(--color-warning)' }} />
            ) : step.state === 'running' ? (
              <Loader2 size={13} className="animate-spin" style={{ color: 'var(--color-accent)' }} />
            ) : (
              <Clock size={13} style={{ color: 'var(--color-text-tertiary)' }} />
            )}
            <span className="font-mono" style={{ color: 'var(--color-text-tertiary)' }}>
              {step.index + 1}.
            </span>
            <span className="font-medium" style={{ color: 'var(--color-text)' }}>
              {step.action}
            </span>
            <span className="ml-auto" style={{ color: 'var(--color-text-secondary)' }}>
              {statusLabel(step.state)}
            </span>
            {step.detail && (
              <span className="text-[11px]" style={{ color: 'var(--color-text-tertiary)' }}>
                {step.detail}
              </span>
            )}
          </li>
        ))}
      </ol>

      {/* Artifacts */}
      <ArtifactList
        artifacts={execution.artifacts}
        onView={onViewArtifact}
        onDownload={onDownloadArtifact}
        viewingId={viewingId}
        downloadingId={downloadingId}
      />
      {(artifactContent || artifactError) && (
        <ArtifactViewer artifact={artifactContent ?? null} error={artifactError} onClose={onCloseArtifact} />
      )}

      {execution.finished_at && (
        <div className="text-[11px]" style={{ color: 'var(--color-text-tertiary)' }}>
          Finished {formatTimestamp(execution.finished_at)}
        </div>
      )}
    </section>
  );
}

// ---------------------------------------------------------------------------
// Page container
// ---------------------------------------------------------------------------

export function EmployeesPage() {
  const [roles, setRoles] = useState<RoleProfile[]>([]);
  const [employees, setEmployees] = useState<Employee[]>([]);
  const [executionsByEmployee, setExecutionsByEmployee] = useState<
    Record<string, Execution[]>
  >({});
  const [failedIds, setFailedIds] = useState<string[]>([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [loadError, setLoadError] = useState<unknown>(null);
  const [actionError, setActionError] = useState<unknown>(null);

  const [seeding, setSeeding] = useState(false);
  const [seedMessage, setSeedMessage] = useState<string | null>(null);
  const [creating, setCreating] = useState(false);

  const [query, setQuery] = useState<RosterQuery>({ search: '', role: '', status: '' });
  const [selectedEmployeeId, setSelectedEmployeeId] = useState<string | null>(null);
  const [composerError, setComposerError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const [sessionState, setSessionState] = useState<SessionState>(IDLE_SESSION);
  const [artifactContent, setArtifactContent] = useState<ArtifactContent | null>(null);
  const [artifactError, setArtifactError] = useState<string | null>(null);
  const [viewingId, setViewingId] = useState<string | null>(null);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);

  const sessionRef = useRef<ExecutionSession | null>(null);
  const terminalHandledRef = useRef<string | null>(null);

  const fetchAllExecutions = useCallback(async (list: Employee[]) => {
    const result = await loadRosterExecutions(list, fetchEmployeeExecutions, { limit: 20 });
    setExecutionsByEmployee(result.byEmployee);
    setFailedIds(result.failed);
  }, []);

  const loadEmployees = useCallback(
    async (options: { silent?: boolean } = {}) => {
      if (options.silent) setRefreshing(true);
      else setLoading(true);
      try {
        const list = await fetchEmployees();
        setEmployees(list.employees);
        setLoadError(null);
        await fetchAllExecutions(list.employees);
        setSelectedEmployeeId((current) => {
          if (current && list.employees.some((e) => e.id === current)) return current;
          return null;
        });
      } catch (error) {
        setLoadError(error);
      } finally {
        setLoading(false);
        setRefreshing(false);
      }
    },
    [fetchAllExecutions],
  );

  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const profiles = await fetchRoleProfiles();
        if (!cancelled) setRoles(profiles.roles);
      } catch {
        // Roles are only needed for the create form; the roster still loads.
      }
    })();
    void loadEmployees();
    return () => {
      cancelled = true;
    };
  }, [loadEmployees]);

  // One session per page; disposed on unmount so polling stops cleanly.
  useEffect(() => {
    const session = new ExecutionSession({
      startExecution,
      getExecution: fetchExecution,
      cancelExecution,
      decideApproval: decideExecutionApproval,
    });
    sessionRef.current = session;
    const unsubscribe = session.subscribe((next) => {
      setSessionState(next);
      const current = next.execution;
      if (!current) return;
      if (next.phase === 'terminal' && terminalHandledRef.current !== current.id) {
        terminalHandledRef.current = current.id;
        setSubmitting(false);
        void loadEmployees({ silent: true });
      }
    });
    return () => {
      unsubscribe();
      session.dispose();
      sessionRef.current = null;
    };
  }, [loadEmployees]);

  const rosterRows = useMemo(
    () => buildRoster(employees, executionsByEmployee),
    [employees, executionsByEmployee],
  );
  const filteredRows = useMemo(() => filterRoster(rosterRows, query), [rosterRows, query]);
  const roleOptions = useMemo(() => rosterRoles(employees), [employees]);
  const selectedEmployee = useMemo(
    () => employees.find((e) => e.id === selectedEmployeeId) ?? null,
    [employees, selectedEmployeeId],
  );

  const handleSeed = async () => {
    setSeeding(true);
    setSeedMessage(null);
    setActionError(null);
    try {
      const result = await seedEmployees();
      setSeedMessage(
        result.created_count === 0
          ? `All built-in roles were already present (${result.count} employees).`
          : `Seeded ${result.created_count} employee${result.created_count === 1 ? '' : 's'} (${result.count} total).`,
      );
      await loadEmployees({ silent: true });
    } catch (error) {
      setActionError(error);
    } finally {
      setSeeding(false);
    }
  };

  const handleCreate = async (body: {
    name: string;
    role: string;
    review_mode: ReviewMode;
    profile: string;
  }) => {
    setCreating(true);
    setActionError(null);
    try {
      const created = await createEmployee(body);
      setSelectedEmployeeId(created.id);
      await loadEmployees({ silent: true });
    } catch (error) {
      setActionError(error);
    } finally {
      setCreating(false);
    }
  };

  const handleSubmitTask = async (body: {
    task: string;
    step: { action: string; target?: string; text?: string };
  }) => {
    if (!selectedEmployee) return;
    const session = sessionRef.current;
    if (!session) return;
    setComposerError(null);
    setSubmitting(true);
    setArtifactContent(null);
    setArtifactError(null);
    terminalHandledRef.current = null;
    const execution = await session.start(selectedEmployee.id, {
      task: body.task,
      steps: [body.step],
    });
    setSubmitting(false);
    if (!execution) {
      const state = session.getState();
      if (state.error) {
        setComposerError(state.error.message);
        toast.error(state.error.message);
      }
    }
  };

  const handleSelect = (employeeId: string) => {
    setSelectedEmployeeId(employeeId);
    setComposerError(null);
    setArtifactContent(null);
    setArtifactError(null);
    terminalHandledRef.current = null;
    sessionRef.current?.reset();
  };

  const handleApprove = async (index: number) => {
    const session = sessionRef.current;
    if (!session) return;
    const result = await session.approve(index);
    if (!result) {
      const state = session.getState();
      if (state.error) toast.error(state.error.message);
    }
  };

  const handleDeny = async (index: number) => {
    const session = sessionRef.current;
    if (!session) return;
    const result = await session.deny(index);
    if (!result) {
      const state = session.getState();
      if (state.error) toast.error(state.error.message);
    }
  };

  const handleCancel = async () => {
    const session = sessionRef.current;
    if (!session) return;
    const result = await session.cancel();
    if (!result) {
      const state = session.getState();
      if (state.error) toast.error(state.error.message);
    }
  };

  const handleViewArtifact = async (artifact: ExecutionArtifact) => {
    setViewingId(artifact.id);
    setArtifactError(null);
    setArtifactContent(null);
    try {
      const content = await fetchArtifact(artifact.id);
      setArtifactContent(content);
    } catch (error) {
      setArtifactError(errorText(error));
    } finally {
      setViewingId(null);
    }
  };

  const handleDownloadArtifact = async (artifact: ExecutionArtifact) => {
    setDownloadingId(artifact.id);
    setArtifactError(null);
    try {
      const saved = await downloadArtifact(artifact.id, artifact.filename);
      toast.success(`Downloaded ${saved.filename}`);
    } catch (error) {
      setArtifactError(errorText(error));
      toast.error(errorText(error));
    } finally {
      setDownloadingId(null);
    }
  };

  const activeCount = rosterRows.reduce((sum, row) => sum + row.activeCount, 0);

  return (
    <div className="flex-1 flex flex-col overflow-hidden px-6 py-8">
      <div className="max-w-6xl mx-auto w-full flex flex-col gap-4 min-h-0 flex-1 overflow-y-auto">
        <header className="flex flex-wrap items-start gap-3">
          <div className="flex-1 min-w-[240px]">
            <h1
              className="text-lg font-semibold flex items-center gap-2"
              style={{ color: 'var(--color-text)' }}
            >
              <Users size={18} style={{ color: 'var(--color-accent)' }} />
              AI Employees
            </h1>
            <p className="text-sm mt-1" style={{ color: 'var(--color-text-secondary)' }}>
              Supervised, review-enforced task runs. Seed the ten role profiles, submit a task,
              and approve each reviewed step — approval only comes from you.
            </p>
          </div>
          <button
            onClick={handleSeed}
            disabled={seeding}
            className="flex items-center gap-2 px-3 py-2 rounded-lg text-xs font-medium cursor-pointer disabled:opacity-50"
            style={{
              background: 'var(--color-bg-secondary)',
              border: '1px solid var(--color-border)',
              color: 'var(--color-text)',
            }}
            data-testid="seed-employees"
          >
            {seeding ? (
              <Loader2 size={13} className="animate-spin" />
            ) : (
              <Sparkles size={13} />
            )}
            Seed 10 Employees
          </button>
        </header>

        {seedMessage && (
          <div
            className="px-3 py-2 rounded-lg text-xs"
            style={{
              background: 'color-mix(in srgb, var(--color-success) 10%, transparent)',
              border: '1px solid color-mix(in srgb, var(--color-success) 30%, transparent)',
              color: 'var(--color-text)',
            }}
            data-testid="seed-result"
          >
            {seedMessage}
          </div>
        )}

        {loadError ? (
          <ErrorBanner
            message={errorText(loadError)}
            code={errorMeta(loadError).code}
            status={errorMeta(loadError).status}
          />
        ) : null}
        {actionError ? (
          <ErrorBanner
            message={errorText(actionError)}
            code={errorMeta(actionError).code}
            status={errorMeta(actionError).status}
          />
        ) : null}

        {loading ? (
          <div
            className="flex items-center gap-2 text-sm p-8 justify-center"
            style={{ color: 'var(--color-text-secondary)' }}
          >
            <Loader2 size={14} className="animate-spin" /> Loading employees…
          </div>
        ) : (
          <>
            <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
              <div className="lg:col-span-2 flex flex-col gap-4 min-h-0">
                {employees.length === 0 ? (
                  <EmptyEmployeesState onSeed={handleSeed} busy={seeding} />
                ) : (
                  <EmployeeRoster
                    rows={filteredRows}
                    totalCount={employees.length}
                    roles={roleOptions}
                    query={query}
                    onQueryChange={setQuery}
                    selectedEmployeeId={selectedEmployeeId}
                    onSelect={handleSelect}
                    onRefresh={() => void loadEmployees({ silent: true })}
                    refreshing={refreshing}
                    failedIds={failedIds}
                  />
                )}
              </div>
              <div className="flex flex-col gap-4">
                <CreateEmployeeForm
                  roles={roles}
                  busy={creating}
                  error={actionError ? errorText(actionError) : null}
                  onCreate={handleCreate}
                />
                {employees.length > 0 && activeCount > 0 && (
                  <div
                    className="text-[11px] px-3 py-1.5 rounded-lg"
                    style={{
                      background: 'var(--color-bg-secondary)',
                      color: 'var(--color-text-tertiary)',
                    }}
                  >
                    {activeCount} active execution{activeCount === 1 ? '' : 's'} across the roster
                  </div>
                )}
              </div>
            </div>

            {selectedEmployee && (
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <TaskComposer
                  key={selectedEmployee.id}
                  employee={selectedEmployee}
                  busy={submitting}
                  error={composerError}
                  onSubmit={handleSubmitTask}
                />
                <ExecutionMonitor
                  state={sessionState}
                  onApprove={handleApprove}
                  onDeny={handleDeny}
                  onCancel={handleCancel}
                  onViewArtifact={handleViewArtifact}
                  onDownloadArtifact={handleDownloadArtifact}
                  artifactContent={artifactContent}
                  artifactError={artifactError}
                  onCloseArtifact={() => setArtifactContent(null)}
                  viewingId={viewingId}
                  downloadingId={downloadingId}
                />
              </div>
            )}

            {selectedEmployee && (
              <RecentExecutions
                executions={executionsByEmployee[selectedEmployee.id] ?? []}
                onOpen={(execution) => {
                  setArtifactContent(null);
                  setArtifactError(null);
                  terminalHandledRef.current = execution.id;
                  sessionRef.current?.load(execution);
                }}
              />
            )}
          </>
        )}
      </div>
    </div>
  );
}

function RecentExecutions({
  executions,
  onOpen,
}: {
  executions: Execution[];
  onOpen: (execution: Execution) => void;
}) {
  if (executions.length === 0) return null;
  return (
    <section
      className="rounded-xl p-3"
      style={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)' }}
      aria-label="Recent executions"
    >
      <h2
        className="text-sm font-semibold mb-2"
        style={{ color: 'var(--color-text)' }}
      >
        Recent executions
      </h2>
      <ul className="flex flex-col gap-1">
        {executions.map((execution) => (
          <li key={execution.id}>
            <button
              onClick={() => onOpen(execution)}
              className="w-full flex items-center gap-2 px-2 py-1.5 rounded-lg text-xs text-left cursor-pointer"
              style={{ background: 'var(--color-bg-secondary)' }}
            >
              <span
                className="truncate flex-1"
                style={{ color: 'var(--color-text)' }}
              >
                {execution.task}
              </span>
              <StatusBadge status={execution.status} />
              <span
                className="font-mono text-[10px]"
                style={{ color: 'var(--color-text-tertiary)' }}
              >
                {formatTimestamp(execution.created_at)}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

export default EmployeesPage;
