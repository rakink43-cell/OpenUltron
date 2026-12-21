import { describe, expect, it, vi } from 'vitest';
import { ExecutionSession, IDLE_SESSION, loadRosterExecutions } from './execution-session';
import type { Execution } from './employees-api';

function exec(overrides: Partial<Execution> = {}): Execution {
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
      { index: 0, action: 'ai_task', state: 'waiting', detail_code: '', detail: '', verified: false },
    ],
    approvals: [],
    artifacts: [],
    max_steps: 8,
    approval_required_index: null,
    ...overrides,
  };
}

interface Timer {
  callback: () => void;
  ms: number;
  cleared: boolean;
}

/** A manual timer queue so polling is driven step by step, deterministically. */
function manualTimers() {
  const timers: Timer[] = [];
  const setTimer = (callback: () => void, ms: number) => {
    const timer: Timer = { callback, ms, cleared: false };
    timers.push(timer);
    return timer;
  };
  const clearTimer = (handle: unknown) => {
    (handle as Timer).cleared = true;
  };
  const pending = () => timers.filter((t) => !t.cleared);
  /** Invoke one timer the way a real host would: retire it, then run it. */
  const trigger = (timer: Timer) => {
    timer.cleared = true;
    timer.callback();
  };
  const fire = async () => {
    const timer = pending().pop();
    if (!timer) throw new Error('no pending timer to fire');
    trigger(timer);
    // Let the poll() promise chain settle.
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
  };
  return { timers, setTimer, clearTimer, pending, fire, trigger };
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

describe('ExecutionSession lifecycle', () => {
  it('starts idle', () => {
    const session = new ExecutionSession({
      startExecution: vi.fn(),
      getExecution: vi.fn(),
      cancelExecution: vi.fn(),
      decideApproval: vi.fn(),
    });
    expect(session.getState()).toEqual(IDLE_SESSION);
  });

  it('runs ai_task -> awaiting_approval -> approve -> completed, stopping polling at terminal', async () => {
    const timers = manualTimers();
    const awaiting = exec({ status: 'awaiting_approval', approval_required_index: 0, pending_index: 0 });
    const completed = exec({
      status: 'completed',
      outcome: 'verified',
      progress: {
        index: 1,
        total: 1,
        completed: 1,
        running: false,
        stopped: false,
        outcome: 'verified',
        states: ['verified'],
      },
      steps: [
        { index: 0, action: 'ai_task', state: 'verified', detail_code: '', detail: '', verified: true },
      ],
      approvals: [{ index: 0, decision: 'approved', decided_at: '2026-01-01T00:00:05+00:00' }],
    });

    const startExecution = vi.fn().mockResolvedValue(exec({ status: 'queued' }));
    const getExecution = vi
      .fn()
      .mockResolvedValueOnce(exec({ status: 'running' }))
      .mockResolvedValueOnce(awaiting);
    const decideApproval = vi.fn().mockResolvedValue(completed);
    const cancelExecution = vi.fn();

    const session = new ExecutionSession({
      startExecution,
      getExecution,
      cancelExecution,
      decideApproval,
      pollIntervalMs: 1000,
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });

    const seen: string[] = [];
    session.subscribe((state) => seen.push(state.phase));

    // 1. Submit
    const started = await session.start('emp_1', {
      task: 'Draft summary',
      steps: [{ action: 'ai_task', text: 'Summarise the tickets' }],
    });
    expect(started?.status).toBe('queued');
    expect(startExecution).toHaveBeenCalledWith('emp_1', {
      task: 'Draft summary',
      steps: [{ action: 'ai_task', text: 'Summarise the tickets' }],
    });
    expect(session.getState().phase).toBe('tracking');
    expect(timers.pending()).toHaveLength(1);
    expect(timers.pending()[0].ms).toBe(1000);

    // 2. Poll #1 -> running (keeps polling)
    await timers.fire();
    expect(getExecution).toHaveBeenCalledWith('exec_1');
    expect(session.getState().execution?.status).toBe('running');
    expect(session.getState().phase).toBe('tracking');
    expect(timers.pending()).toHaveLength(1);

    // 3. Poll #2 -> awaiting_approval (still active, so polling continues)
    await timers.fire();
    expect(session.getState().execution?.status).toBe('awaiting_approval');
    expect(session.getState().execution?.approval_required_index).toBe(0);

    // 4. Approve step 0 -> server returns completed
    const decided = await session.approve(0);
    expect(decideApproval).toHaveBeenCalledWith('exec_1', 0, 'approved');
    expect(decided?.status).toBe('completed');
    expect(session.getState().phase).toBe('terminal');
    expect(session.getState().execution?.progress.completed).toBe(1);

    // 5. Terminal state must not schedule more polling.
    expect(timers.pending()).toHaveLength(0);
    expect(seen).toContain('starting');
    expect(seen).toContain('tracking');
    expect(seen[seen.length - 1]).toBe('terminal');
  });

  it('sends a denied decision verbatim', async () => {
    const timers = manualTimers();
    const awaiting = exec({ status: 'awaiting_approval', approval_required_index: 0 });
    const decideApproval = vi.fn().mockResolvedValue(exec({ status: 'failed', outcome: 'stopped' }));
    const session = new ExecutionSession({
      startExecution: vi.fn(),
      getExecution: vi.fn(),
      cancelExecution: vi.fn(),
      decideApproval,
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    session.load(awaiting);

    const result = await session.deny(0);

    expect(decideApproval).toHaveBeenCalledWith('exec_1', 0, 'denied');
    expect(result?.status).toBe('failed');
    expect(session.getState().phase).toBe('terminal');
    expect(session.getState().error).toBeNull();
  });

  it('cancels a running execution and stops polling', async () => {
    const timers = manualTimers();
    const running = exec({ status: 'running' });
    const cancelled = exec({ status: 'cancelled', outcome: 'stopped' });
    const cancelExecution = vi.fn().mockResolvedValue(cancelled);
    const session = new ExecutionSession({
      startExecution: vi.fn(),
      getExecution: vi.fn().mockResolvedValue(cancelled),
      cancelExecution,
      decideApproval: vi.fn(),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    session.load(running);
    expect(session.getState().phase).toBe('tracking');
    expect(timers.pending()).toHaveLength(1);

    const result = await session.cancel();

    expect(cancelExecution).toHaveBeenCalledWith('exec_1');
    expect(result?.status).toBe('cancelled');
    expect(session.getState().phase).toBe('terminal');
    expect(timers.pending()).toHaveLength(0);
  });

  it('does not call cancel for an already-terminal execution', async () => {
    const timers = manualTimers();
    const cancelExecution = vi.fn();
    const session = new ExecutionSession({
      startExecution: vi.fn(),
      getExecution: vi.fn(),
      cancelExecution,
      decideApproval: vi.fn(),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    session.load(exec({ status: 'completed' }));

    expect(await session.cancel()).toBeNull();
    expect(cancelExecution).not.toHaveBeenCalled();
  });

  it('stops polling and surfaces the error when a status read fails', async () => {
    const timers = manualTimers();
    const failure = Object.assign(new Error('Inference deadline exceeded'), {
      status: 504,
      code: 'timeout',
    });
    const getExecution = vi.fn().mockRejectedValue(failure);
    const session = new ExecutionSession({
      startExecution: vi.fn(),
      getExecution,
      cancelExecution: vi.fn(),
      decideApproval: vi.fn(),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    session.load(exec({ status: 'running' }));

    await timers.fire();

    const state = session.getState();
    expect(state.phase).toBe('failed');
    expect(state.error?.message).toBe('Inference deadline exceeded');
    expect(timers.pending()).toHaveLength(0);
  });

  it('surfaces a start failure without pretending an execution exists', async () => {
    const timers = manualTimers();
    const failure = Object.assign(new Error('Too many executions are already running.'), {
      status: 429,
      code: 'capacity_exceeded',
    });
    const startExecution = vi.fn().mockRejectedValue(failure);
    const session = new ExecutionSession({
      startExecution,
      getExecution: vi.fn(),
      cancelExecution: vi.fn(),
      decideApproval: vi.fn(),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });

    const result = await session.start('emp_1', { task: 'x', steps: [{ action: 'wait' }] });

    expect(result).toBeNull();
    const state = session.getState();
    expect(state.phase).toBe('failed');
    expect(state.execution).toBeNull();
    expect(state.error?.message).toBe('Too many executions are already running.');
    expect(timers.pending()).toHaveLength(0);
  });

  it('stops on dispose() and ignores a late poll response', async () => {
    const timers = manualTimers();
    const pending = deferred<Execution>();
    const getExecution = vi.fn().mockReturnValue(pending.promise);
    const session = new ExecutionSession({
      startExecution: vi.fn(),
      getExecution,
      cancelExecution: vi.fn(),
      decideApproval: vi.fn(),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    const listener = vi.fn();
    session.subscribe(listener);
    session.load(exec({ status: 'running' }));

    // Kick off a poll, then unmount while it is still in flight.
    timers.trigger(timers.pending()[0]);
    await Promise.resolve();
    expect(getExecution).toHaveBeenCalledTimes(1);
    const timersBeforeDispose = timers.timers.length;
    session.dispose();
    const callsAfterDispose = listener.mock.calls.length;

    pending.resolve(exec({ status: 'completed' }));

    await Promise.resolve();
    expect(session.getState().execution?.status).toBe('running');
    expect(listener.mock.calls.length).toBe(callsAfterDispose);
    expect(session.getState().disposed).toBe(true);
    expect(timers.pending()).toHaveLength(0);
    // The late response must not schedule another poll.
    expect(timers.timers.length).toBe(timersBeforeDispose);

    // Nothing further happens after disposal.
    expect(await session.start('emp_1', { task: 'x', steps: [{ action: 'wait' }] })).toBeNull();
  });

  it('reset() clears the tracked execution and its timer', async () => {
    const timers = manualTimers();
    const session = new ExecutionSession({
      startExecution: vi.fn(),
      getExecution: vi.fn(),
      cancelExecution: vi.fn(),
      decideApproval: vi.fn(),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    session.load(exec({ status: 'running' }));
    expect(timers.pending()).toHaveLength(1);

    session.reset();

    expect(session.getState()).toEqual(IDLE_SESSION);
    expect(timers.pending()).toHaveLength(0);
  });

  it('ignores a poll response that belongs to a stale execution id', async () => {
    const timers = manualTimers();
    const first = deferred<Execution>();
    const getExecution = vi.fn().mockReturnValueOnce(first.promise);
    const session = new ExecutionSession({
      startExecution: vi.fn(),
      getExecution,
      cancelExecution: vi.fn(),
      decideApproval: vi.fn(),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    session.load(exec({ id: 'exec_a', status: 'running' }));
    timers.trigger(timers.pending()[0]);
    await Promise.resolve();

    // User switched to another employee/execution while the request was in flight.
    session.load(exec({ id: 'exec_b', status: 'awaiting_approval' }));
    first.resolve(exec({ id: 'exec_a', status: 'failed' }));
    await Promise.resolve();
    await Promise.resolve();

    expect(session.getState().execution?.id).toBe('exec_b');
    expect(session.getState().execution?.status).toBe('awaiting_approval');
  });
});

describe('loadRosterExecutions', () => {
  it('pairs executions per employee and reports failures without hiding them', async () => {
    const fetchExecutions = vi.fn(async (id: string) => {
      if (id === 'emp_2') throw new Error('boom');
      return { executions: [exec({ id: `exec_${id}`, employee_id: id })], count: 1 };
    });

    const result = await loadRosterExecutions(
      [{ id: 'emp_1' }, { id: 'emp_2' }, { id: 'emp_3' }],
      fetchExecutions,
      { limit: 10, concurrency: 2 },
    );

    expect(result.byEmployee.emp_1).toHaveLength(1);
    expect(result.byEmployee.emp_2).toEqual([]);
    expect(result.byEmployee.emp3 ?? result.byEmployee.emp_3).toHaveLength(1);
    expect(result.failed).toEqual(['emp_2']);
    expect(fetchExecutions).toHaveBeenCalledWith('emp_1', 10);
  });

  it('returns an empty result for an empty roster', async () => {
    const fetchExecutions = vi.fn();
    const result = await loadRosterExecutions([], fetchExecutions);
    expect(result).toEqual({ byEmployee: {}, failed: [] });
    expect(fetchExecutions).not.toHaveBeenCalled();
  });
});
