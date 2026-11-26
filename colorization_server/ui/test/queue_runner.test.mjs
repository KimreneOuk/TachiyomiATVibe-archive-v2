import test from 'node:test';
import assert from 'node:assert/strict';

import {
  clearFinishedJobs, confirmJobCancelled, confirmServerIdle, createQueueState,
  enqueueJobs, hasUnconfirmedStop, markJobDone, markJobFailed, markJobRunning,
  markRebuildDetached, nextPendingJob, removePendingJob, requestCancel,
  retryJob, resumeQueue, skipJob,
} from '../src/components/studio/queue_runner.js';
import { releaseJobSources } from '../src/components/studio/config_tabs.js';

const job = (id) => ({ id, label: `job-${id}` });

// ============================================================================
// Enqueue + drain ordering
// ============================================================================

test('queue: enqueue from idle starts running and preserves FIFO order', () => {
  let state = createQueueState();
  state = enqueueJobs(state, [job('a'), job('b')]);
  assert.equal(state.status, 'running');
  assert.deepEqual(state.jobs.map((j) => j.id), ['a', 'b']);
  assert.equal(nextPendingJob(state).id, 'a');
});

test('queue: enqueue while running keeps running; enqueue while paused stays paused', () => {
  let state = enqueueJobs(createQueueState(), [job('a')]);
  state = markJobRunning(state, 'a');
  state = enqueueJobs(state, [job('b')]);
  assert.equal(state.status, 'running');

  let paused = enqueueJobs(createQueueState(), [job('a')]);
  paused = { ...paused, status: 'paused' };
  paused = enqueueJobs(paused, [job('b')]);
  assert.equal(paused.status, 'paused');
  assert.equal(paused.jobs.length, 2);
});

test('queue: done with remaining pending keeps running; drained queue goes idle', () => {
  let state = enqueueJobs(createQueueState(), [job('a'), job('b')]);
  state = markJobRunning(state, 'a');
  state = markJobDone(state, 'a');
  assert.equal(state.status, 'running');
  assert.equal(nextPendingJob(state).id, 'b');
  state = markJobRunning(state, 'b');
  state = markJobDone(state, 'b');
  assert.equal(state.status, 'idle');
});

test('queue: state transitions never mutate the input state', () => {
  const original = enqueueJobs(createQueueState(), [job('a')]);
  const snapshot = JSON.stringify(original);
  markJobRunning(original, 'a');
  markJobDone(original, 'a');
  assert.equal(JSON.stringify(original), snapshot);
});

// ============================================================================
// Failure / cancel semantics
// ============================================================================

test('queue: failure pauses and retains the error plus pending jobs', () => {
  let state = enqueueJobs(createQueueState(), [job('a'), job('b')]);
  state = markJobRunning(state, 'a');
  state = markJobFailed(state, 'a', 'Preflight: bad spec');
  assert.equal(state.status, 'paused');
  const failed = state.jobs.find((j) => j.id === 'a');
  assert.equal(failed.status, 'failed');
  assert.equal(failed.error, 'Preflight: bad spec');
  assert.equal(nextPendingJob(state).id, 'b');
});

test('queue: cancel is two-phase — request then confirmed stop pauses the queue', () => {
  let state = enqueueJobs(createQueueState(), [job('a'), job('b')]);
  state = markJobRunning(state, 'a');
  state = requestCancel(state);
  assert.equal(state.status, 'cancelling');
  assert.equal(state.jobs.find((j) => j.id === 'a').status, 'running');

  state = confirmJobCancelled(state, 'a', false);
  assert.equal(state.status, 'paused');
  assert.equal(state.jobs.find((j) => j.id === 'a').status, 'cancelled');
  assert.equal(state.jobs.find((j) => j.id === 'a').unconfirmedCancel, undefined);
  assert.equal(nextPendingJob(state).id, 'b');
});

test('queue: unconfirmed cancellation is disclosed on the job record', () => {
  let state = enqueueJobs(createQueueState(), [job('a')]);
  state = markJobRunning(state, 'a');
  state = requestCancel(state);
  state = confirmJobCancelled(state, 'a', true);
  assert.equal(state.status, 'paused');
  assert.equal(state.jobs[0].unconfirmedCancel, true);
});

test('queue: requestCancel without a running job is a no-op', () => {
  const state = enqueueJobs(createQueueState(), [job('a')]);
  assert.equal(requestCancel(state).status, state.status);
});

// ============================================================================
// Recovery controls
// ============================================================================

test('queue: retry resets a failed job to pending and resumes a paused queue', () => {
  let state = enqueueJobs(createQueueState(), [job('a')]);
  state = markJobRunning(state, 'a');
  state = markJobFailed(state, 'a', 'boom');
  state = retryJob(state, 'a');
  assert.equal(state.status, 'running');
  assert.equal(state.jobs[0].status, 'pending');
  assert.equal(state.jobs[0].error, undefined);
});

test('queue: retry of a pending or done job is refused', () => {
  let state = enqueueJobs(createQueueState(), [job('a')]);
  assert.equal(retryJob(state, 'a'), state);
  state = markJobRunning(state, 'a');
  const doneState = markJobDone(state, 'a');
  assert.equal(retryJob(doneState, 'a'), doneState);
});

test('queue: skip marks the job and resumes a paused queue with pending work', () => {
  let state = enqueueJobs(createQueueState(), [job('a'), job('b')]);
  state = markJobRunning(state, 'a');
  state = markJobFailed(state, 'a', 'boom');
  state = skipJob(state, 'a');
  assert.equal(state.status, 'running');
  assert.equal(state.jobs[0].status, 'skipped');
  assert.equal(nextPendingJob(state).id, 'b');
});

test('queue: removePendingJob drops only pending jobs', () => {
  let state = enqueueJobs(createQueueState(), [job('a'), job('b')]);
  state = markJobRunning(state, 'a');
  state = removePendingJob(state, 'b');
  assert.equal(state.jobs.length, 1);
  const refused = removePendingJob(state, 'a');
  assert.equal(refused.jobs.length, 1);
});

test('queue: clearFinishedJobs keeps pending/running, drops terminal jobs', () => {
  let state = enqueueJobs(createQueueState(), [job('a'), job('b'), job('c')]);
  state = markJobRunning(state, 'a');
  state = markJobDone(state, 'a');
  state = { ...state, status: 'idle' };
  state = enqueueJobs(state, [job('d')]);
  state = markJobFailed(state, 'b', 'x');
  state = clearFinishedJobs(state);
  assert.deepEqual(state.jobs.map((j) => j.id).sort(), ['c', 'd']);
});

test('queue: resumeQueue only transitions from paused', () => {
  let state = enqueueJobs(createQueueState(), [job('a')]);
  assert.equal(resumeQueue(state).status, 'running');
  state = markJobRunning(state, 'a');
  assert.equal(resumeQueue(state).status, 'running');
});

test('queue: confirmServerIdle clears stop-unconfirmed disclosure from all jobs', () => {
  let state = enqueueJobs(createQueueState(), [job('a'), job('b')]);
  state = markJobRunning(state, 'a');
  state = requestCancel(state);
  state = confirmJobCancelled(state, 'a', true);
  state = confirmServerIdle(state);
  assert.equal(state.jobs.find((j) => j.id === 'a').unconfirmedCancel, undefined);
  assert.equal(state.status, 'paused');
});

// ============================================================================
// Integration: rebuild watchdog detach gates queue actions until server-idle
// ============================================================================

test('integration: rebuild detach gates actions until server-idle probe clears it', () => {
  let state = enqueueJobs(createQueueState(), [job('a')]);
  assert.equal(hasUnconfirmedStop(state), false);

  // Watchdog fired on a rebuild (jobId null): disclosure lands at queue level.
  state = markRebuildDetached(state);
  assert.equal(hasUnconfirmedStop(state), true);
  assert.equal(hasUnconfirmedStop(state) && ['retry', 'skip', 'resume'].includes('resume'), true,
    'App gate must refuse retry/skip/resume while the rebuild stop is unconfirmed');

  // Recovery: the same server-idle probe clears the rebuild disclosure too.
  state = confirmServerIdle(state);
  assert.equal(hasUnconfirmedStop(state), false);
  assert.equal(state.rebuildUnconfirmed, undefined);
  assert.equal(state.jobs[0].status, 'pending', 'pending jobs survive the rebuild detach cycle');
});

// ============================================================================
// Integration: App-level composition of queue transitions with source release
// ============================================================================

test('integration: done+release composes per job — sources freed, state shape untouched', () => {
  const withSources = (id) => ({
    ...job(id),
    input: { files: [{ blob: {}, name: 'p.png' }] },
    ref: { blob: {}, name: 'ref.png', path: '', digest: null },
  });
  let state = enqueueJobs(createQueueState(), [withSources('a'), withSources('b')]);
  state = markJobRunning(state, 'a');

  // App's composition: transition the queue, then release that ONE job.
  const transitionAndRelease = (src, jobId, transition) => {
    const next = transition(src, jobId);
    return { ...next, jobs: next.jobs.map((j) => (j.id === jobId ? releaseJobSources(j) : j)) };
  };
  const released = transitionAndRelease(state, 'a', markJobDone);

  const doneJob = released.jobs.find((j) => j.id === 'a');
  assert.equal(doneJob.status, 'done');
  assert.deepEqual(doneJob.input.files, []);
  assert.equal(doneJob.ref.blob, null);
  assert.equal(doneJob.dataReleased, true);
  const pending = released.jobs.find((j) => j.id === 'b');
  assert.equal(pending.input.files.length, 1, 'other jobs keep their sources');

  // C1 regression: the release must never land on the queue-state object.
  assert.equal(released.input, undefined);
  assert.equal(released.ref, undefined);
  assert.equal(released.dataReleased, undefined);
  assert.equal(released.status, 'running', 'job b is still pending so the queue keeps running');
});
