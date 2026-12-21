import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vitest';
import {
  ArtifactList,
  ArtifactViewer,
  EmptyEmployeesState,
  EmployeeRoster,
  ErrorBanner,
  ExecutionMonitor,
  StatusBadge,
  TaskComposer,
  CreateEmployeeForm,
} from './EmployeesPage';
import { EmployeeApiError } from '../lib/employees-api';
import type { Execution, ExecutionArtifact, ExecutionProgress, RoleProfile } from '../lib/employees-api';
import { IDLE_SESSION } from '../lib/execution-session';
import type { SessionState } from '../lib/execution-session';

function exec(overrides: Partial<Execution> = {}): Execution {
  return {
    id: 'exec_1',
    employee_id: 'emp_1',
    task: 'Draft the weekly summary',
    status: 'awaiting_approval',
    outcome: 'running',
    progress: {
      index: 0,
      total: 2,
      completed: 1,
      running: false,
      stopped: false,
      outcome: 'stopped',
      states: ['verified', 'awaiting_approval'],
    },
    review_mode: 'all',
    created_at: '2026-01-01T00:00:00+00:00',
    updated_at: '2026-01-01T00:00:00+00:00',
    finished_at: '',
    error_code: '',
    error_detail: '',
    total_steps: 2,
    next_step: 1,
    pending_index: 1,
    assigned_at: '',
    claimed_by: '',
    steps: [
      { index: 0, action: 'inspect', state: 'verified', detail_code: '', detail: '', verified: true },
      { index: 1, action: 'ai_task', state: 'awaiting_approval', detail_code: '', detail: '', verified: false },
    ],
    approvals: [],
    artifacts: [],
    max_steps: 8,
    approval_required_index: 1,
    ...overrides,
  };
}

function rosterState(execution: Execution | null, phase: SessionState['phase'] = 'tracking'): SessionState {
  return {
    phase,
    execution,
    error: null,
    busy: false,
    disposed: false,
  };
}

function artifact(overrides: Partial<ExecutionArtifact> = {}): ExecutionArtifact {
  return {
    id: 'art_1',
    execution_id: 'exec_1',
    kind: 'ai_output',
    filename: 'summary.md',
    size: 2048,
    sha256: 'b'.repeat(64),
    step_index: 0,
    created_at: '2026-01-01T00:00:00+00:00',
    ...overrides,
  };
}

const sampleProgress: ExecutionProgress = {
  index: 0,
  total: 1,
  completed: 0,
  running: false,
  stopped: false,
  outcome: 'stopped',
  states: ['waiting'],
};

describe('empty roster state', () => {
  it('renders an honest empty state with the seed CTA and no fake rows', () => {
    const html = renderToStaticMarkup(<EmptyEmployeesState onSeed={() => {}} />);
    expect(html).toContain('data-testid="employees-empty-state"');
    expect(html).toContain('No AI employees yet');
    expect(html).toContain('Seed 10 AI Employees');
    expect(html).not.toContain('data-employee-id');
    expect(html).not.toContain('Research Analyst');
  });

  it('omits the seed CTA when no handler is provided', () => {
    const html = renderToStaticMarkup(<EmptyEmployeesState />);
    expect(html).toContain('No AI employees yet');
    expect(html).not.toContain('Seed 10 AI Employees');
  });
});

describe('roster', () => {
  const row = {
    employee: {
      id: 'emp_1',
      name: 'Research Analyst',
      role: 'research',
      review_mode: 'all' as const,
      profile: 'research_analyst',
      created_at: '2026-01-01T00:00:00+00:00',
    },
    latest: exec({ status: 'running' }),
    activeCount: 1,
    executionCount: 3,
  };

  it('renders real rows with counts, latest status and review mode', () => {
    const html = renderToStaticMarkup(
      <EmployeeRoster
        rows={[row]}
        totalCount={1}
        roles={['research']}
        query={{}}
        onQueryChange={() => {}}
        selectedEmployeeId="emp_1"
        onSelect={() => {}}
      />,
    );
    expect(html).toContain('Research Analyst');
    expect(html).toContain('research_analyst');
    expect(html).toContain('running');
    expect(html).toContain('1 of 1');
    expect(html).toContain('3 executions');
    expect(html).toContain('1 active');
  });

  it('filters the rendered list through the supplied rows only', () => {
    const html = renderToStaticMarkup(
      <EmployeeRoster
        rows={[]}
        totalCount={10}
        roles={['research']}
        query={{ search: 'zzz' }}
        onQueryChange={() => {}}
        selectedEmployeeId={null}
        onSelect={() => {}}
      />,
    );
    expect(html).toContain('data-testid="roster-no-matches"');
    expect(html).toContain('0 of 10');
    expect(html).not.toContain('data-employee-id');
  });

  it('shows a partial-data note when some executions failed to load', () => {
    const html = renderToStaticMarkup(
      <EmployeeRoster
        rows={[row]}
        totalCount={1}
        roles={[]}
        query={{}}
        onQueryChange={() => {}}
        selectedEmployeeId={null}
        onSelect={() => {}}
        failedIds={['emp_2', 'emp_3']}
      />,
    );
    expect(html).toContain('could not be loaded for 2 employees');
  });
});

describe('execution monitor', () => {
  it('renders nothing while idle', () => {
    const html = renderToStaticMarkup(<ExecutionMonitor state={IDLE_SESSION} onApprove={() => {}} />);
    expect(html).toBe('');
  });

  it('shows the approval bar with Approve/Reject for awaiting_approval', () => {
    const html = renderToStaticMarkup(
      <ExecutionMonitor state={rosterState(exec())} onApprove={() => {}} onDeny={() => {}} onCancel={() => {}} />,
    );
    expect(html).toContain('data-testid="approval-bar"');
    expect(html).toContain('Approve');
    expect(html).toContain('Reject');
    expect(html).toContain('Step 2 (ai_task)');
    expect(html).toContain('Cancel execution');
    expect(html).toContain('1/2 steps verified');
    expect(html).not.toContain('Approve again');
  });

  it('hides the approval bar and cancel button on a terminal execution', () => {
    const html = renderToStaticMarkup(
      <ExecutionMonitor
        state={rosterState(exec({ status: 'completed', outcome: 'verified', approval_required_index: null }), 'terminal')}
        onApprove={() => {}}
        onDeny={() => {}}
        onCancel={() => {}}
      />,
    );
    expect(html).not.toContain('data-testid="approval-bar"');
    expect(html).not.toContain('Cancel execution');
    expect(html).toContain('completed');
  });

  it('renders the server detail for a 429 capacity_exceeded failure', () => {
    const error = new EmployeeApiError(
      'Too many executions are already running. Try again later.',
      429,
      'capacity_exceeded',
    );
    const html = renderToStaticMarkup(
      <ExecutionMonitor state={{ ...IDLE_SESSION, phase: 'failed', error }} />,
    );
    expect(html).toContain('Too many executions are already running. Try again later.');
    expect(html).toContain('capacity_exceeded');
    expect(html).toContain('HTTP 429');
  });

  it('renders the server detail for a 504 timeout on an execution', () => {
    const html = renderToStaticMarkup(
      <ExecutionMonitor
        state={rosterState(
          exec({
            status: 'timed_out',
            outcome: 'stopped',
            error_code: 'ai_task_failed',
            error_detail: 'Inference deadline exceeded',
            approval_required_index: null,
          }),
          'terminal',
        )}
      />,
    );
    expect(html).toContain('Inference deadline exceeded');
    expect(html).toContain('ai_task_failed');
    expect(html).not.toContain('data-testid="approval-bar"');
  });

  it('renders an inline error with code and status', () => {
    const error = new EmployeeApiError('Action is not allowed for this employee.', 403, 'capability_denied');
    const html = renderToStaticMarkup(
      <ExecutionMonitor state={{ ...rosterState(exec()), error }} />,
    );
    expect(html).toContain('Action is not allowed for this employee.');
    expect(html).toContain('capability_denied');
    expect(html).toContain('HTTP 403');
  });
});

describe('artifacts', () => {
  it('renders artifact metadata (kind, size, sha256) and download action', () => {
    const html = renderToStaticMarkup(
      <ArtifactList artifacts={[artifact()]} onView={() => {}} onDownload={() => {}} />,
    );
    expect(html).toContain('summary.md');
    expect(html).toContain('ai_output');
    expect(html).toContain('2.0 KiB');
    expect(html).toContain('bbbbbbbbbbbb');
    expect(html).toContain('Download');
    expect(html).toContain('View');
  });

  it('renders nothing for an empty artifact list', () => {
    const html = renderToStaticMarkup(<ArtifactList artifacts={[]} />);
    expect(html).toBe('');
  });

  it('renders the viewer content and its error state', () => {
    const withContent = renderToStaticMarkup(
      <ArtifactViewer
        artifact={{
          id: 'art_1',
          execution_id: 'exec_1',
          kind: 'ai_output',
          filename: 'summary.md',
          size: 5,
          sha256: 'c'.repeat(64),
          content: 'hello world',
        }}
        onClose={() => {}}
      />,
    );
    expect(withContent).toContain('hello world');
    expect(withContent).toContain('summary.md');
    expect(withContent).toContain('data-testid="artifact-viewer"');

    const withError = renderToStaticMarkup(<ArtifactViewer artifact={null} error="Artifact is too large." />);
    expect(withError).toContain('Artifact is too large.');
    expect(withError).not.toContain('data-testid="artifact-viewer"');
  });
});

describe('form surfaces never expose review mode "never"', () => {
  const roles: RoleProfile[] = [
    { profile: 'research_analyst', name: 'Research Analyst', role: 'research', review_mode: 'all' },
    { profile: 'report_writer', name: 'Report Writer', role: 'reporting', review_mode: 'matters' },
  ];

  it('renders only all | matters | clicks in the create-employee review select', () => {
    const html = renderToStaticMarkup(<CreateEmployeeForm roles={roles} onCreate={() => {}} />);
    expect(html).toContain('value="all"');
    expect(html).toContain('value="matters"');
    expect(html).toContain('value="clicks"');
    expect(html).not.toContain('value="never"');
    expect(html).toContain('Research Analyst');
    expect(html).not.toContain('value="research_analyst" selected');
  });

  it('renders the task composer with the 8,000 character prompt counter for ai_task', () => {
    const html = renderToStaticMarkup(
      <TaskComposer
        employee={{
          id: 'emp_1',
          name: 'Research Analyst',
          role: 'research',
          review_mode: 'all',
          profile: 'research_analyst',
          created_at: '',
        }}
        onSubmit={() => {}}
      />,
    );
    expect(html).toContain('Submit task for Research Analyst');
    expect(html).toContain('0/8000');
    expect(html).toContain('value="ai_task"');
    expect(html).toContain('network:fetch');
    expect(html).not.toContain('ollama');
    expect(html).not.toContain('Ollama');
  });
});

describe('badges and banners', () => {
  it('renders a readable status label', () => {
    const html = renderToStaticMarkup(<StatusBadge status="awaiting_approval" />);
    expect(html).toContain('awaiting approval');
  });

  it('renders the server message verbatim with code and status', () => {
    const html = renderToStaticMarkup(
      <ErrorBanner message="The provider request failed." code="ai_task_failed" status={502} />,
    );
    expect(html).toContain('The provider request failed.');
    expect(html).toContain('ai_task_failed');
    expect(html).toContain('HTTP 502');
  });

  it('does not render any secret or token value', () => {
    const html = renderToStaticMarkup(<ErrorBanner message="Artifact content is not readable here." code="artifact_unreadable" status={415} />);
    expect(html).not.toMatch(/sk-[a-z0-9]/i);
    expect(html).not.toContain('Bearer');
  });
});
