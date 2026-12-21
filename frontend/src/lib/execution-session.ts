// Framework-agnostic controller that tracks one AI-employee execution.
//
// It owns the real network lifecycle: submit -> poll GET /v1/employees/
// executions/{id} until a terminal status, approve/deny a paused step, cancel
// an active run, and stop polling on terminal state or dispose(). Being plain
// TypeScript (no React), the whole flow is testable under node with mocked
// fetch and timers; the page subscribes to it through a thin hook.

import { isTerminalStatus } from './employees-api';
import type {
  ApprovalDecision,
  Execution,
  ExecutionList,
  StartExecutionBody,
} from './employees-api';

export interface ExecutionSessionDeps {
  startExecution: (employeeId: string, body: StartExecutionBody) => Promise<Execution>;
  getExecution: (executionId: string) => Promise<Execution>;
  cancelExecution: (executionId: string) => Promise<Execution>;
  decideApproval: (
    executionId: string,
    stepIndex: number,
    decision: ApprovalDecision,
  ) => Promise<Execution>;
  pollIntervalMs?: number;
  setTimer?: (callback: () => void, ms: number) => unknown;
  clearTimer?: (handle: unknown) => void;
}

export type SessionPhase = 'idle' | 'starting' | 'tracking' | 'terminal' | 'failed';

export interface SessionState {
  phase: SessionPhase;
  execution: Execution | null;
  error: Error | null;
  busy: boolean;
  disposed: boolean;
}

export const IDLE_SESSION: SessionState = {
  phase: 'idle',
  execution: null,
  error: null,
  busy: false,
  disposed: false,
};

export const DEFAULT_POLL_INTERVAL_MS = 1000;

function toError(error: unknown): Error {
  if (error instanceof Error) return error;
  return new Error(String(error));
}

export class ExecutionSession {
  private readonly deps: ExecutionSessionDeps;
  private readonly pollInterval: number;
  private readonly setTimer: (callback: () => void, ms: number) => unknown;
  private readonly clearTimer: (handle: unknown) => void;
  private readonly listeners = new Set<(state: SessionState) => void>();
  private state: SessionState = { ...IDLE_SESSION };
  private timer: unknown = null;
  private polling = false;
  private disposed = false;

  constructor(deps: ExecutionSessionDeps) {
    this.deps = deps;
    this.pollInterval = Math.max(50, deps.pollIntervalMs ?? DEFAULT_POLL_INTERVAL_MS);
    this.setTimer = deps.setTimer ?? ((callback, ms) => setTimeout(callback, ms) as unknown);
    this.clearTimer = deps.clearTimer ?? ((handle) => clearTimeout(handle as number));
  }

  getState(): SessionState {
    return this.state;
  }

  subscribe(listener: (state: SessionState) => void): () => void {
    this.listeners.add(listener);
    listener(this.state);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private update(patch: Partial<SessionState>): void {
    this.state = { ...this.state, ...patch };
    for (const listener of [...this.listeners]) listener(this.state);
  }

  private clearPendingTimer(): void {
    if (this.timer !== null) {
      this.clearTimer(this.timer);
      this.timer = null;
    }
  }

  /** Adopt a snapshot returned by the backend and continue or stop polling. */
  private apply(execution: Execution): void {
    this.clearPendingTimer();
    const terminal = isTerminalStatus(execution.status);
    this.update({
      execution,
      error: null,
      busy: false,
      phase: terminal ? 'terminal' : 'tracking',
    });
    if (!terminal) this.schedulePoll(execution.id);
  }

  private schedulePoll(executionId: string): void {
    if (this.disposed) return;
    this.clearPendingTimer();
    this.timer = this.setTimer(() => {
      this.timer = null;
      void this.poll(executionId);
    }, this.pollInterval);
  }

  private async poll(executionId: string): Promise<void> {
    if (this.disposed || this.polling) return;
    if (this.state.execution?.id !== executionId) return;
    if (isTerminalStatus(this.state.execution.status)) return;
    this.polling = true;
    try {
      const execution = await this.deps.getExecution(executionId);
      if (this.disposed) return;
      if (this.state.execution?.id !== executionId) return;
      this.apply(execution);
    } catch (error) {
      if (this.disposed) return;
      if (this.state.execution?.id !== executionId) return;
      // Stop polling on a failed status read and surface the server message.
      this.update({ phase: 'failed', error: toError(error), busy: false });
    } finally {
      this.polling = false;
    }
  }

  async start(employeeId: string, body: StartExecutionBody): Promise<Execution | null> {
    if (this.disposed) return null;
    this.clearPendingTimer();
    this.update({ phase: 'starting', execution: null, error: null, busy: true });
    try {
      const execution = await this.deps.startExecution(employeeId, body);
      if (this.disposed) return execution;
      this.apply(execution);
      return execution;
    } catch (error) {
      if (!this.disposed) {
        this.update({ phase: 'failed', error: toError(error), busy: false });
      }
      return null;
    }
  }

  approve(stepIndex: number): Promise<Execution | null> {
    return this.decide(stepIndex, 'approved');
  }

  deny(stepIndex: number): Promise<Execution | null> {
    return this.decide(stepIndex, 'denied');
  }

  private async decide(
    stepIndex: number,
    decision: ApprovalDecision,
  ): Promise<Execution | null> {
    const current = this.state.execution;
    if (this.disposed || !current) return null;
    this.update({ busy: true, error: null });
    try {
      const execution = await this.deps.decideApproval(current.id, stepIndex, decision);
      if (!this.disposed && this.state.execution?.id === current.id) this.apply(execution);
      return execution;
    } catch (error) {
      if (!this.disposed) this.update({ busy: false, error: toError(error) });
      return null;
    }
  }

  async cancel(): Promise<Execution | null> {
    const current = this.state.execution;
    if (this.disposed || !current || isTerminalStatus(current.status)) return null;
    this.update({ busy: true, error: null });
    try {
      const execution = await this.deps.cancelExecution(current.id);
      if (!this.disposed && this.state.execution?.id === current.id) this.apply(execution);
      return execution;
    } catch (error) {
      if (!this.disposed) this.update({ busy: false, error: toError(error) });
      return null;
    }
  }

  /** Adopt an existing execution snapshot (e.g. from the recent list). */
  load(execution: Execution): void {
    if (this.disposed) return;
    this.apply(execution);
  }

  /** Forget the current execution and stop polling. */
  reset(): void {
    this.clearPendingTimer();
    if (this.disposed) return;
    this.update({ ...IDLE_SESSION });
  }

  dispose(): void {
    this.disposed = true;
    this.clearPendingTimer();
    this.state = { ...this.state, disposed: true };
    this.listeners.clear();
  }
}

export interface RosterExecutionsResult {
  byEmployee: Record<string, Execution[]>;
  failed: string[];
}

/**
 * Fetch recent executions for every employee with bounded concurrency.
 *
 * Returns, per employee id, its executions (newest first) plus the ids whose
 * fetch failed, so the roster can show a partial-data note instead of
 * pretending an employee has no runs.
 */
export async function loadRosterExecutions(
  employees: readonly { id: string }[],
  fetchExecutions: (employeeId: string, limit: number) => Promise<ExecutionList>,
  options: { limit?: number; concurrency?: number } = {},
): Promise<RosterExecutionsResult> {
  const limit = Math.max(1, Math.min(options.limit ?? 20, 200));
  const concurrency = Math.max(1, Math.min(options.concurrency ?? 6, 16));
  const byEmployee: Record<string, Execution[]> = {};
  const failed: string[] = [];
  let next = 0;

  const worker = async (): Promise<void> => {
    while (next < employees.length) {
      const employee = employees[next];
      next += 1;
      try {
        const list = await fetchExecutions(employee.id, limit);
        byEmployee[employee.id] = list.executions;
      } catch {
        byEmployee[employee.id] = [];
        failed.push(employee.id);
      }
    }
  };

  const workers = Array.from(
    { length: Math.min(concurrency, Math.max(employees.length, 1)) },
    () => worker(),
  );
  await Promise.all(workers);
  return { byEmployee, failed };
}
