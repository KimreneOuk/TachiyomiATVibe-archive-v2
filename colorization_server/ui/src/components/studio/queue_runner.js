// Sequential queue state machine: pure transitions over { status, jobs }.
// Job: pending -> running -> done | failed | cancelled | skipped.
// Any failure/cancel pauses; only explicit retry/skip/resume restarts it.
export const JOB_STATUSES = ['pending', 'running', 'done', 'failed', 'cancelled', 'skipped'];

export function createQueueState() {
  return { status: 'idle', jobs: [] };
}

const setStatus = (state, jobId, jobStatus, extra = {}) => ({
  ...state,
  jobs: state.jobs.map((job) => (job.id === jobId ? { ...job, status: jobStatus, ...extra } : job)),
});

const hasActive = (state) => state.jobs.some((job) => job.status === 'pending' || job.status === 'running');

export function enqueueJobs(state, records) {
  const appended = records.map((record) => ({ ...record, status: 'pending' }));
  return {
    status: state.status === 'idle' ? 'running' : state.status,
    jobs: [...state.jobs, ...appended],
  };
}

export const nextPendingJob = (state) => state.jobs.find((job) => job.status === 'pending') || null;

export const markJobRunning = (state, jobId) => setStatus(state, jobId, 'running');

export function markJobDone(state, jobId) {
  const next = setStatus(state, jobId, 'done');
  return { ...next, status: hasActive(next) ? next.status : 'idle' };
}

export function markJobFailed(state, jobId, error) {
  return { ...setStatus(state, jobId, 'failed', { error }), status: 'paused' };
}

// Cancel is two-phase: request flips the queue to cancelling, the confirm
// lands only after the server-side stream actually ends for that job.
export const requestCancel = (state) => (
  state.jobs.some((job) => job.status === 'running') ? { ...state, status: 'cancelling' } : state
);

export function confirmJobCancelled(state, jobId, unconfirmed = false) {
  return {
    ...setStatus(state, jobId, 'cancelled', unconfirmed ? { unconfirmedCancel: true } : {}),
    status: 'paused',
  };
}

export function retryJob(state, jobId) {
  const job = state.jobs.find((item) => item.id === jobId);
  if (!job || !['failed', 'cancelled', 'skipped'].includes(job.status)) return state;
  const next = setStatus(state, jobId, 'pending', { error: undefined, unconfirmedCancel: undefined });
  return { ...next, status: next.status === 'paused' ? 'running' : next.status };
}

export function skipJob(state, jobId) {
  const job = state.jobs.find((item) => item.id === jobId);
  if (!job || !['pending', 'failed', 'cancelled'].includes(job.status)) return state;
  const next = setStatus(state, jobId, 'skipped');
  const resumable = next.status === 'paused' && !next.jobs.some((item) => item.status === 'running');
  return { ...next, status: resumable ? 'running' : next.status };
}

export function removePendingJob(state, jobId) {
  const job = state.jobs.find((item) => item.id === jobId);
  if (!job || job.status !== 'pending') return state;
  const jobs = state.jobs.filter((item) => item.id !== jobId);
  return { ...state, jobs, status: hasActive({ ...state, jobs }) ? state.status : 'idle' };
}

// Recovery: a confirmed server-idle probe clears the stop-unconfirmed
// disclosure so later actions skip the probe.
export const confirmServerIdle = (state) => ({
  ...state,
  rebuildUnconfirmed: undefined,
  jobs: state.jobs.map((job) => (job.unconfirmedCancel ? { ...job, unconfirmedCancel: undefined } : job)),
});

// Watchdog detach on a rebuild: no job record exists, so the stop-unconfirmed
// disclosure lives at queue level until a server-idle probe confirms recovery.
export const markRebuildDetached = (state) => ({ ...state, rebuildUnconfirmed: true });

export const hasUnconfirmedStop = (state) =>
  state.rebuildUnconfirmed === true || state.jobs.some((job) => job.unconfirmedCancel);


export const resumeQueue = (state) => (state.status === 'paused' ? { ...state, status: 'running' } : state);

export function clearFinishedJobs(state) {
  return {
    ...state,
    jobs: state.jobs.filter((job) => job.status === 'pending' || job.status === 'running'),
  };
}
