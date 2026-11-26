import React from 'react';

// Run-reported telemetry, rendered verbatim from the selected item's
// artifacts. Shared by the inspector modal and the bottom dock stage tab;
// nothing here invents a metric the run did not report.
export function MeasuredStageDurations({ artifacts }) {
  if (!artifacts?.wall_secs) return null;
  return (
    <div className="space-y-1.5">
      <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]">
        Measured Stage Durations
      </span>
      <div className="grid grid-cols-2 gap-1.5 font-mono text-[11px]">
        {Object.entries(artifacts.wall_secs).map(([stage, secs]) => (
          <div key={stage} className="p-1.5 rounded-lg bg-[var(--bg-card)] border border-[var(--border)] flex justify-between">
            <span className="text-[var(--text-dim)]">{stage}:</span>
            <span className="font-bold text-[var(--text-main)]">{secs}s</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function UnavailableStages({ artifacts }) {
  if (!artifacts?.unavailable) return null;
  return (
    <div className="space-y-1.5">
      <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-dim)]">
        Architectural Unmeasured Stages
      </span>
      <div className="space-y-1 font-mono text-[10px] text-[var(--text-dim)] bg-[var(--bg-card)] p-2 rounded-xl border border-[var(--border)]">
        {Object.entries(artifacts.unavailable).map(([stg, reason]) => (
          <div key={stg}>
            <span className="text-amber-500 font-bold">{stg}:</span> {reason}
          </div>
        ))}
      </div>
    </div>
  );
}
