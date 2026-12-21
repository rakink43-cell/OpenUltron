import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Execution } from './employees-api';

// The typed AI-employee client must: hit the real /v1/employees* paths, send
// the Bearer auth header (via apiFetch), send JSON bodies for POSTs, and
// surface the server's fixed `detail.message` verbatim — never fabricate
// success or swallow an error.

const SETTINGS_KEY = 'openjarvis-settings';
const fetchMock = vi.fn<typeof fetch>();

class MemoryStorage {
  private store = new Map<string, string>();
  getItem(k: string): string | null {
    return this.store.has(k) ? (this.store.get(k) as string) : null;
  }
  setItem(k: string, v: string): void {
    this.store.set(k, String(v));
  }
  removeItem(k: string): void {
    this.store.delete(k);
  }
  clear(): void {
    this.store.clear();
  }
}

beforeEach(() => {
  vi.resetModules();
  vi.stubEnv('VITE_SUPABASE_ANON_KEY', 'test-anon-key');
  fetchMock.mockReset();
  globalThis.fetch = fetchMock;
  (globalThis as unknown as { localStorage: MemoryStorage }).localStorage =
    new MemoryStorage();
  localStorage.setItem(SETTINGS_KEY, JSON.stringify({ apiKey: 'sk-local-123' }));
});

afterEach(() => {
  vi.unstubAllEnvs();
  (globalThis as unknown as { localStorage?: MemoryStorage }).localStorage = undefined;
});

async function freshApi() {
  return await import('./employees-api');
}

function jsonResponse(body: unknown, status = 200, headers: Record<string, string> = {}) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', ...headers },
  });
}

function lastCall(): { url: string; init: RequestInit } {
  const [url, init] = fetchMock.mock.calls[fetchMock.mock.calls.length - 1] as [
    string,
    RequestInit,
  ];
  return { url, init };
}

function authHeader(init: RequestInit): string | undefined {
  const headers = init?.headers as Record<string, string> | undefined;
  return headers?.Authorization;
}

function sampleExecution(overrides: Partial<Execution> = {}): Execution {
  return {
    id: 'exec_1',
    employee_id: 'emp_1',
    task: 'Draft summary',
    status: 'queued',
    outcome: 'running',
    progress: {
      index: 0,
      total: 1,
      completed: 0,
      running: false,
      stopped: false,
      outcome: 'stopped',
      states: ['waiting'],
    },
    review_mode: 'all',
    created_at: '2026-01-01T00:00:00+00:00',
    updated_at: '2026-01-01T00:00:00+00:00',
    finished_at: '',
    error_code: '',
    error_detail: '',
    total_steps: 1,
    next_step: 0,
    pending_index: null,
    assigned_at: '',
    claimed_by: '',
    steps: [
      {
        index: 0,
        action: 'ai_task',
        state: 'waiting',
        detail_code: '',
        detail: '',
        verified: false,
      },
    ],
    approvals: [],
    artifacts: [],
    max_steps: 8,
    approval_required_index: null,
    ...overrides,
  };
}

describe('role profiles and seeding', () => {
  it('fetches the ten role templates', async () => {
    const roles = Array.from({ length: 10 }, (_, i) => ({
      profile: `p_${i}`,
      name: `Role ${i}`,
      role: `r${i}`,
      review_mode: 'all',
    }));
    fetchMock.mockResolvedValueOnce(jsonResponse({ roles, count: 10 }));
    const { fetchRoleProfiles } = await freshApi();

    const result = await fetchRoleProfiles();

    expect(result.count).toBe(10);
    expect(result.roles).toHaveLength(10);
    expect(lastCall().url).toBe('/v1/employees/roles');
    expect(lastCall().init.method).toBeUndefined();
    expect(authHeader(lastCall().init)).toBe('Bearer sk-local-123');
  });

  it('seeds employees with POST /v1/employees/seed and returns the real count', async () => {
    const created = Array.from({ length: 10 }, (_, i) => ({
      id: `emp_${i}`,
      name: `Employee ${i}`,
      role: 'r',
      review_mode: 'all',
      profile: `p_${i}`,
      created_at: '2026-01-01T00:00:00+00:00',
    }));
    fetchMock.mockResolvedValueOnce(
      jsonResponse({ created, created_count: 10, count: 10 }, 201),
    );
    const { seedEmployees } = await freshApi();

    const result = await seedEmployees();

    expect(result.created_count).toBe(10);
    expect(result.count).toBe(10);
    expect(result.created).toHaveLength(10);
    expect(lastCall().url).toBe('/v1/employees/seed');
    expect(lastCall().init.method).toBe('POST');
  });

  it('reports a second seed as creating zero employees', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse({ created: [], created_count: 0, count: 10 }, 201),
    );
    const { seedEmployees } = await freshApi();

    const result = await seedEmployees();

    expect(result.created_count).toBe(0);
    expect(result.count).toBe(10);
  });
});

describe('employees', () => {
  it('lists employees', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse({
        employees: [
          { id: 'emp_1', name: 'A', role: 'r', review_mode: 'all', profile: '', created_at: '' },
        ],
        count: 1,
      }),
    );
    const { fetchEmployees } = await freshApi();

    const result = await fetchEmployees();

    expect(result.count).toBe(1);
    expect(result.employees[0].id).toBe('emp_1');
    expect(lastCall().url).toBe('/v1/employees');
  });

  it('creates an employee with a JSON body including review_mode and profile', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse(
        { id: 'emp_9', name: 'Mine', role: 'research', review_mode: 'clicks', profile: '' },
        201,
      ),
    );
    const { createEmployee } = await freshApi();

    const created = await createEmployee({
      name: 'Mine',
      role: 'research',
      review_mode: 'clicks',
      profile: '',
    });

    expect(created.id).toBe('emp_9');
    expect(lastCall().url).toBe('/v1/employees');
    expect(lastCall().init.method).toBe('POST');
    const headers = lastCall().init.headers as Record<string, string>;
    expect(headers['Content-Type']).toBe('application/json');
    expect(JSON.parse(String(lastCall().init.body))).toEqual({
      name: 'Mine',
      role: 'research',
      review_mode: 'clicks',
      profile: '',
    });
  });

  it('fetches one employee', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse({ id: 'emp_1', name: 'A', role: 'r', review_mode: 'all', profile: '' }),
    );
    const { fetchEmployee } = await freshApi();

    await fetchEmployee('emp_1');

    expect(lastCall().url).toBe('/v1/employees/emp_1');
  });
});

describe('executions', () => {
  it('lists executions for an employee with a bounded limit', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse({ executions: [sampleExecution()], count: 1 }),
    );
    const { fetchEmployeeExecutions } = await freshApi();

    const result = await fetchEmployeeExecutions('emp_1', 20);

    expect(result.executions).toHaveLength(1);
    expect(lastCall().url).toBe('/v1/employees/emp_1/executions?limit=20');
  });

  it('submits an ai_task step body', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse(sampleExecution(), 201));
    const { startExecution } = await freshApi();

    const execution = await startExecution('emp_1', {
      task: 'Draft summary',
      steps: [{ action: 'ai_task', target: 'summary.md', text: 'Summarise the tickets' }],
    });

    expect(execution.id).toBe('exec_1');
    expect(lastCall().url).toBe('/v1/employees/emp_1/executions');
    expect(lastCall().init.method).toBe('POST');
    expect(JSON.parse(String(lastCall().init.body))).toEqual({
      task: 'Draft summary',
      steps: [{ action: 'ai_task', target: 'summary.md', text: 'Summarise the tickets' }],
    });
  });

  it('reads one execution', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse(sampleExecution()));
    const { fetchExecution } = await freshApi();

    await fetchExecution('exec_1');

    expect(lastCall().url).toBe('/v1/employees/executions/exec_1');
  });

  it('cancels an execution with POST', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse(sampleExecution({ status: 'cancelled', error_code: 'cancelled' })),
    );
    const { cancelExecution } = await freshApi();

    const cancelled = await cancelExecution('exec_1');

    expect(cancelled.status).toBe('cancelled');
    expect(lastCall().url).toBe('/v1/employees/executions/exec_1/cancel');
    expect(lastCall().init.method).toBe('POST');
  });

  it('posts an approval decision to the step index', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse(
        sampleExecution({
          status: 'completed',
          approvals: [{ index: 0, decision: 'approved', decided_at: 'now' }],
        }),
      ),
    );
    const { decideExecutionApproval } = await freshApi();

    const result = await decideExecutionApproval('exec_1', 0, 'approved');

    expect(result.status).toBe('completed');
    expect(lastCall().url).toBe('/v1/employees/executions/exec_1/approvals/0');
    expect(lastCall().init.method).toBe('POST');
    expect(JSON.parse(String(lastCall().init.body))).toEqual({ decision: 'approved' });
  });

  it('sends denied decisions verbatim', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse(sampleExecution({ status: 'failed' })));
    const { decideExecutionApproval } = await freshApi();

    await decideExecutionApproval('exec_1', 0, 'denied');

    expect(JSON.parse(String(lastCall().init.body))).toEqual({ decision: 'denied' });
  });
});

describe('server error codes are surfaced verbatim', () => {
  it('maps 429 capacity_exceeded to the server message and code', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse(
        {
          detail: {
            code: 'capacity_exceeded',
            message: 'Too many executions are already running. Try again later.',
          },
        },
        429,
      ),
    );
    const { startExecution, EmployeeApiError } = await freshApi();

    const error = await startExecution('emp_1', {
      task: 'x',
      steps: [{ action: 'inspect' }],
    }).catch((e: unknown) => e);

    expect(error).toBeInstanceOf(EmployeeApiError);
    expect((error as InstanceType<typeof EmployeeApiError>).status).toBe(429);
    expect((error as InstanceType<typeof EmployeeApiError>).code).toBe('capacity_exceeded');
    expect((error as Error).message).toBe(
      'Too many executions are already running. Try again later.',
    );
  });

  it('maps 403 capability_denied to the server message', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse({ detail: { code: 'capability_denied', message: 'Action is not allowed for this employee.' } }, 403),
    );
    const { createEmployee } = await freshApi();

    await expect(createEmployee({ name: 'x' })).rejects.toMatchObject({
      status: 403,
      code: 'capability_denied',
      message: 'Action is not allowed for this employee.',
    });
  });

  it.each([
    [502, 'ai_task_failed', 'The provider request failed. Check your network and API key.'],
    [504, 'timed_out', 'The action timed out.'],
    [503, 'engine_unavailable', 'AI execution is not configured.'],
    [409, 'approval_required', 'Paused. Waiting for approval.'],
    [413, 'artifact_too_large', 'Artifact is too large.'],
    [415, 'artifact_unreadable', 'Artifact content is not readable here.'],
    [404, 'employee_not_found', 'Employee not found'],
    [400, 'invalid_step', 'Unsupported action.'],
  ])('maps %i %s to the server message', async (status, code, message) => {
    fetchMock.mockResolvedValueOnce(jsonResponse({ detail: { code, message } }, status));
    const { fetchEmployees } = await freshApi();

    await expect(fetchEmployees()).rejects.toMatchObject({ status, code, message });
  });

  it('keeps the HTTP status when the body has no detail object', async () => {
    fetchMock.mockResolvedValueOnce(new Response('Bad Gateway', { status: 502 }));
    const { fetchEmployees } = await freshApi();

    await expect(fetchEmployees()).rejects.toMatchObject({
      status: 502,
      code: '',
      message: 'Request failed (HTTP 502).',
    });
  });

  it('uses a message-only detail from FastAPI validation errors', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse({ detail: 'Field required' }, 422));
    const { fetchEmployees } = await freshApi();

    await expect(fetchEmployees()).rejects.toMatchObject({
      status: 422,
      message: 'Field required',
    });
  });

  it('reports an unreachable server as a network error without a fake success', async () => {
    fetchMock.mockRejectedValueOnce(new TypeError('Failed to fetch'));
    const { fetchEmployees } = await freshApi();

    await expect(fetchEmployees()).rejects.toMatchObject({
      status: 0,
      code: 'network_error',
      message: expect.stringContaining('Could not reach the Ultron API'),
    });
  });
});

describe('artifacts', () => {
  it('reads artifact content', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse({
        id: 'art_1',
        execution_id: 'exec_1',
        kind: 'ai_output',
        filename: 'summary.md',
        size: 5,
        sha256: 'a'.repeat(64),
        content: 'hello',
      }),
    );
    const { fetchArtifact } = await freshApi();

    const content = await fetchArtifact('art_1');

    expect(content.content).toBe('hello');
    expect(content.kind).toBe('ai_output');
    expect(lastCall().url).toBe('/v1/employees/artifacts/art_1');
  });

  it('downloads an artifact through the authenticated call and clicks a blob link', async () => {
    const blob = new Blob(['hello artifact'], { type: 'text/plain' });
    fetchMock.mockResolvedValueOnce(
      new Response(blob, {
        status: 200,
        headers: {
          'Content-Type': 'text/plain; charset=utf-8',
          'Content-Disposition': 'attachment; filename="summary.md"',
        },
      }),
    );
    const clicked: Array<{ download: string; href: string }> = [];
    const created: unknown[] = [];
    const revoked: string[] = [];
    const anchors: Array<{ href: string; download: string; clicked: boolean }> = [];

    const createElement = vi.fn((_tag: string) => {
      const anchor = {
        href: '',
        download: '',
        rel: '',
        clicked: false,
        click() {
          this.clicked = true;
          clicked.push({ download: this.download, href: this.href });
        },
        remove: vi.fn(),
      };
      anchors.push(anchor);
      return anchor;
    });
    const body = { appendChild: vi.fn(), removeChild: vi.fn() };
    (globalThis as unknown as { document: unknown }).document = {
      createElement,
      body,
    };
    (globalThis as unknown as { URL: typeof URL }).URL = Object.assign(URL, {
      createObjectURL: vi.fn((b: Blob) => {
        created.push(b);
        return 'blob:mock-url';
      }),
      revokeObjectURL: vi.fn((url: string) => revoked.push(url)),
    });

    try {
      const { downloadArtifact } = await freshApi();

      const result = await downloadArtifact('art_1', 'fallback.txt');

      expect(result.filename).toBe('summary.md');
      expect(result.size).toBe(blob.size);
      expect(lastCall().url).toBe('/v1/employees/artifacts/art_1/download');
      expect(authHeader(lastCall().init)).toBe('Bearer sk-local-123');
      expect(clicked).toEqual([{ download: 'summary.md', href: 'blob:mock-url' }]);
      expect(body.appendChild).toHaveBeenCalledTimes(1);
      expect(created).toHaveLength(1);
    } finally {
      (globalThis as unknown as { document?: unknown }).document = undefined;
    }
  });

  it('surfaces a download failure instead of a silent no-op', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse(
        { detail: { code: 'artifact_changed', message: 'File missing or changed. Select it again.' } },
        400,
      ),
    );
    const { downloadArtifact } = await freshApi();

    await expect(downloadArtifact('art_1')).rejects.toMatchObject({
      status: 400,
      code: 'artifact_changed',
      message: 'File missing or changed. Select it again.',
    });
  });
});

describe('pure helpers', () => {
  it('builds the roster pairing employees with their latest execution', async () => {
    const { buildRoster, filterRoster } = await freshApi();
    const employees = [
      { id: 'emp_1', name: 'Research Analyst', role: 'research', review_mode: 'all' as const, profile: 'research_analyst', created_at: '' },
      { id: 'emp_2', name: 'Report Writer', role: 'reporting', review_mode: 'all' as const, profile: 'report_writer', created_at: '' },
      { id: 'emp_3', name: 'Idle One', role: 'ops', review_mode: 'clicks' as const, profile: '', created_at: '' },
    ];
    const running = sampleExecution({ id: 'exec_run', employee_id: 'emp_1', status: 'running' });
    const done = sampleExecution({ id: 'exec_done', employee_id: 'emp_1', status: 'completed' });
    const rows = buildRoster(employees, { emp_1: [running, done] });

    expect(rows).toHaveLength(3);
    expect(rows[0].latest?.id).toBe('exec_run');
    expect(rows[0].activeCount).toBe(1);
    expect(rows[0].executionCount).toBe(2);
    expect(rows[2].latest).toBeNull();

    expect(filterRoster(rows, { search: 'report' }).map((r) => r.employee.id)).toEqual(['emp_2']);
    expect(filterRoster(rows, { search: 'research_analyst' }).map((r) => r.employee.id)).toEqual(['emp_1']);
    expect(filterRoster(rows, { role: 'research' }).map((r) => r.employee.id)).toEqual(['emp_1']);
    expect(filterRoster(rows, { status: 'awaiting_approval' })).toHaveLength(0);
    // emp_2 and emp_3 have no executions yet.
    expect(filterRoster(rows, { status: 'inactive' }).map((r) => r.employee.id)).toEqual(['emp_2', 'emp_3']);
    expect(filterRoster(rows, {})).toHaveLength(3);
  });

  it('lists distinct roles for the role filter', async () => {
    const { rosterRoles } = await freshApi();
    expect(
      rosterRoles([
        { id: '1', name: 'a', role: 'research', review_mode: 'all', profile: '', created_at: '' },
        { id: '2', name: 'b', role: 'research', review_mode: 'all', profile: '', created_at: '' },
        { id: '3', name: 'c', role: 'email', review_mode: 'all', profile: '', created_at: '' },
        { id: '4', name: 'd', role: '', review_mode: 'all', profile: '', created_at: '' },
      ]),
    ).toEqual(['email', 'research']);
  });

  it('validates step input against the backend limits', async () => {
    const { validateStepInput, MAX_AI_PROMPT_CHARS } = await freshApi();

    expect(validateStepInput({ action: 'ai_task', text: '' }).ok).toBe(false);
    expect(validateStepInput({ action: 'ai_task', text: 'p'.repeat(MAX_AI_PROMPT_CHARS) }).ok).toBe(true);
    expect(validateStepInput({ action: 'ai_task', text: 'p'.repeat(MAX_AI_PROMPT_CHARS + 1) }).ok).toBe(false);
    // The backend caps non-ai_task text at 5000.
    expect(validateStepInput({ action: 'write_document', text: 'x'.repeat(5001) }).ok).toBe(false);
    expect(validateStepInput({ action: 'write_document', text: 'hello', target: 'a.md' })).toEqual({
      ok: true,
      errors: [],
      step: { action: 'write_document', text: 'hello', target: 'a.md' },
    });
    expect(validateStepInput({ action: 'wait' }).ok).toBe(true);
    expect(validateStepInput({ action: 'inspect', target: 't'.repeat(121) }).ok).toBe(false);
  });

  it('treats only the four documented terminal statuses as terminal', async () => {
    const { isTerminalStatus, isActiveStatus } = await freshApi();
    for (const status of ['completed', 'failed', 'timed_out', 'cancelled']) {
      expect(isTerminalStatus(status)).toBe(true);
      expect(isActiveStatus(status)).toBe(false);
    }
    for (const status of ['queued', 'assigned', 'running', 'awaiting_approval']) {
      expect(isTerminalStatus(status)).toBe(false);
      expect(isActiveStatus(status)).toBe(true);
    }
  });
});
