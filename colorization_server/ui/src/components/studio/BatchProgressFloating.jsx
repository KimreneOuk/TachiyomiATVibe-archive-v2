import React from 'react';
import { Sparkles, CheckCircle2, Clock, Hourglass, Play, SkipForward, X, RotateCcw, Eraser, AlertTriangle } from 'lucide-react';

const QUEUE_STATUS_STYLES = {
  pending: 'bg-black/10 text-[var(--text-dim)]',
  running: 'bg-[var(--accent-glow)] text-[var(--accent)]',
  done: 'bg-emerald-500/15 text-emerald-600',
  failed: 'bg-rose-500/15 text-rose-600',
  cancelled: 'bg-amber-500/15 text-amber-600',
  skipped: 'bg-black/10 text-[var(--text-dim)]',
};

function QueueStrip({ queueStatus, queueJobs, rebuildUnconfirmed, onQueueAction }) {
  if (!queueJobs.length && !rebuildUnconfirmed) return null;
  return (
    <div className="mt-2.5 pt-2.5 border-t border-[var(--border)] space-y-1">
      {queueStatus === 'cancelling' && (
        <div className="flex items-center gap-1.5 text-[10px] font-bold text-amber-600">
          <AlertTriangle size={12} />
          <span>Waiting for the server to confirm cancellation…</span>
        </div>
      )}
      {rebuildUnconfirmed && (
        <div className="flex items-center gap-1.5 text-[10px] font-bold text-amber-600">
          <AlertTriangle size={12} />
          <span>Rebuild stop unconfirmed — verify the server is idle before starting anything.</span>
        </div>
      )}
      {queueJobs.map((job) => (
        <div key={job.id} className="flex items-center justify-between gap-2 text-xs">
          <div className="flex items-center gap-2 min-w-0">
            <span className={`px-1.5 py-0.5 rounded-md text-[9px] font-bold uppercase ${QUEUE_STATUS_STYLES[job.status] || ''}`}>
              {job.status}
            </span>
            <span className="truncate font-mono text-[11px] text-[var(--text-main)]">{job.label}</span>
            {job.unconfirmedCancel && (
              <span className="text-[9px] font-bold text-amber-600 shrink-0">stop unconfirmed</span>
            )}
            {job.error && (
              <span className="truncate text-[10px] text-rose-500" title={job.error}>{job.error}</span>
            )}
          </div>
          <div className="flex items-center gap-1 shrink-0">
            {['failed', 'cancelled'].includes(job.status) && (
              <button onClick={() => onQueueAction('retry', job.id)} className="p-1 rounded hover:bg-black/10 text-[var(--text-dim)] hover:text-emerald-600 cursor-pointer" title="Re-run this job">
                <RotateCcw size={12} />
              </button>
            )}
            {['pending', 'failed', 'cancelled'].includes(job.status) && (
              <button onClick={() => onQueueAction('skip', job.id)} className="p-1 rounded hover:bg-black/10 text-[var(--text-dim)] hover:text-[var(--text-main)] cursor-pointer" title="Skip">
                <SkipForward size={12} />
              </button>
            )}
            {job.status === 'pending' && (
              <button onClick={() => onQueueAction('remove', job.id)} className="p-1 rounded hover:bg-rose-500/10 text-[var(--text-dim)] hover:text-rose-500 cursor-pointer" title="Remove from queue">
                <X size={12} />
              </button>
            )}
          </div>
        </div>
      ))}
      {queueJobs.length > 0 && (
        <div className="flex items-center justify-between pt-1">
          {queueStatus === 'paused' && (
            <button onClick={() => onQueueAction('resume', null)} className="flex items-center gap-1 text-[10px] font-bold text-[var(--accent)] hover:underline cursor-pointer">
              <Play size={11} /> Resume queue
            </button>
          )}
          {queueJobs.every((job) => !['pending', 'running'].includes(job.status)) && (
            <button onClick={() => onQueueAction('clearFinished', null)} className="ml-auto flex items-center gap-1 text-[10px] font-bold text-[var(--text-dim)] hover:text-[var(--text-main)] cursor-pointer">
              <Eraser size={11} /> Clear finished
            </button>
          )}
        </div>
      )}
    </div>
  );
}

export default function BatchProgressFloating({ isGenerating, batchProgress, sessionName, t, queueStatus, queueJobs, rebuildUnconfirmed, onQueueAction }) {
  if (!isGenerating && !batchProgress.status && !(queueJobs || []).length && !rebuildUnconfirmed) {
    return null;
  }

  const percent = isGenerating ? (batchProgress.stats?.percent || 0) : 100;
  const currentFile = batchProgress.stats?.current_file || '';
  const stage = batchProgress.stats?.stage || '';
  const elapsed = batchProgress.stats?.elapsed || '00:00';
  const eta = batchProgress.stats?.eta || '--:--';
  const done = batchProgress.stats?.done || 0;
  const total = batchProgress.stats?.total || 0;

  return (
    <div className="w-full max-w-4xl mx-auto mb-3 p-3.5 rounded-2xl border border-[var(--border)] bg-[var(--bg-panel)] shadow-xl animate-fade-in shrink-0">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 pb-2.5 border-b border-[var(--border)]">
        <div className="flex items-center gap-2.5 min-w-0">
          <span className={`p-2 rounded-xl shrink-0 shadow-xs ${
            isGenerating ? 'bg-[var(--accent-glow)] text-[var(--accent)]' : 'bg-emerald-500/15 text-emerald-600'
          }`}>
            {isGenerating ? (
              <Sparkles size={16} className="animate-spin" />
            ) : (
              <CheckCircle2 size={16} />
            )}
          </span>
          <div className="min-w-0">
            <div className="flex items-center gap-1.5 text-[10px] font-mono font-bold text-[var(--text-dim)]">
              <span>{t?.sessionName || 'Session'}:</span>
              <span className="text-[var(--accent)] truncate max-w-[180px]">{sessionName}</span>
            </div>
            <h4 className="text-xs font-bold text-[var(--text-main)] truncate">
              {isGenerating
                ? (currentFile ? `${stage || 'Processing'}: ${currentFile}` : (batchProgress.status || t?.progressProcessing || 'Processing...'))
                : (batchProgress.status || '✓ Batch complete')}
            </h4>
          </div>
        </div>

        <div className="flex items-center gap-2 font-mono text-[11px] shrink-0 self-end sm:self-auto">
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[var(--bg-input)] border border-[var(--border)] text-[var(--text-soft)]">
            <Clock size={12} className="text-[var(--text-dim)]" />
            <span className="font-semibold">{elapsed}</span>
          </div>

          {isGenerating ? (
            <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-[var(--accent-glow)] border border-[var(--accent)]/30 text-[var(--accent)] font-bold">
              <Hourglass size={12} />
              <span>ETA {eta}</span>
            </div>
          ) : (
            <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-lg bg-emerald-500/10 border border-emerald-500/30 text-emerald-600 font-bold">
              <span>Done</span>
            </div>
          )}
        </div>
      </div>

      <div className="pt-2 space-y-1">
        <div className="w-full bg-black/10 dark:bg-white/10 h-2.5 rounded-full overflow-hidden p-0.5 border border-[var(--border)]">
          <div
            className="h-full transition-all duration-300 rounded-full bg-gradient-to-r from-emerald-500 to-teal-500"
            style={{ width: `${percent}%` }}
          />
        </div>
        <div className="flex items-center justify-between text-[10px] font-mono font-semibold text-[var(--text-soft)]">
          <span>{t?.pageOf || 'Page'} {done} / {total}</span>
          <span className="text-[var(--accent)] font-bold">{percent}%</span>
        </div>
      </div>

      <QueueStrip queueStatus={queueStatus} queueJobs={queueJobs || []} rebuildUnconfirmed={rebuildUnconfirmed} onQueueAction={onQueueAction} />
    </div>
  );
}
