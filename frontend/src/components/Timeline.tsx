import { useEffect, useMemo, useRef, useState } from "react";
import type { MissionState } from "../state/missionReducer";
import { fmtDuration, fmtNumber, fmtPercent, labelOf, spanKey } from "../utils/format";

interface TimelineProps {
  state: MissionState;
  onSelectSpan: (key: string | null) => void;
  onSeek: (target: { tick?: number; t_s?: number }) => void;
  seeking?: boolean;
}

export default function Timeline({ state, onSelectSpan, onSeek, seeking = false }: TimelineProps) {
  const maxTick = Math.max(0, state.tickCount - 1);
  const displayTick = Math.max(0, Math.min(maxTick, state.tick));
  const [draftTick, setDraftTick] = useState<number>(displayTick);
  const [dragging, setDragging] = useState(false);
  const svgRef = useRef<SVGSVGElement>(null);

  useEffect(() => {
    if (!dragging) setDraftTick(displayTick);
  }, [displayTick, dragging]);

  const duration = Math.max(state.durationS, 0.1);
  const width = 1000;
  const height = 150;
  const padLeft = 42;
  const padRight = 14;
  const padTop = 18;
  const padBottom = 28;
  const plotW = width - padLeft - padRight;
  const plotH = height - padTop - padBottom;
  const xOf = (timeS: number) => padLeft + Math.max(0, Math.min(1, timeS / duration)) * plotW;
  const yOf = (prob: number) => padTop + (1 - Math.max(0, Math.min(1, prob))) * plotH;

  const probPoints = useMemo(() => {
    if (!state.predictions.length) return "";
    return state.predictions
      .map((prediction) => `${xOf(prediction.window_end_s).toFixed(1)},${yOf(prediction.anomaly_prob).toFixed(1)}`)
      .join(" ");
  }, [state.predictions, duration]);

  const spanLanes = useMemo(() => {
    const laneEnds: number[] = [];
    const laneByIndex = new Map<number, number>();
    const ordered = state.spans
      .map((span, index) => ({ span, index }))
      .sort((a, b) => a.span.start_s - b.span.start_s || a.span.end_s - b.span.end_s);
    for (const item of ordered) {
      let lane = laneEnds.findIndex((end) => end <= item.span.start_s + 0.05);
      if (lane === -1) {
        lane = laneEnds.length;
        laneEnds.push(item.span.end_s);
      } else {
        laneEnds[lane] = item.span.end_s;
      }
      laneByIndex.set(item.index, lane);
    }
    return { laneByIndex, count: Math.max(1, laneEnds.length) };
  }, [state.spans]);

  const truth = state.truth;
  const showTruth = state.truthKnown && Boolean(truth?.injected) && truth?.start_s !== null && truth?.start_s !== undefined;
  const truthStart = showTruth ? Number(truth?.start_s) : 0;
  const truthEnd = showTruth ? Number(truth?.end_s ?? truth?.start_s ?? truthStart + 1) : 0;
  const currentT = Math.max(0, Math.min(duration, state.tS));

  const commitSeek = (nextTick: number) => {
    const clamped = Math.max(0, Math.min(maxTick, Math.round(nextTick)));
    setDraftTick(clamped);
    setDragging(false);
    onSeek({ tick: clamped });
  };

  const timeFromClientX = (clientX: number): number => {
    const svg = svgRef.current;
    if (!svg) return 0;
    const rect = svg.getBoundingClientRect();
    const plotLeftPx = (padLeft / width) * rect.width;
    const plotWidthPx = Math.max(1, (plotW / width) * rect.width);
    const ratio = (clientX - rect.left - plotLeftPx) / plotWidthPx;
    return Math.max(0, Math.min(1, ratio)) * duration;
  };

  const seekFromPointer = (clientX: number) => {
    if (!state.sessionId) return;
    const timeS = timeFromClientX(clientX);
    // Send time, not an interpolated tick: the backend maps target time to the
    // latest telemetry row with t_s <= target (exact, non-uniform-safe mapping).
    onSeek({ t_s: Number(timeS.toFixed(3)) });
  };

  return (
    <section className="timeline-panel" data-testid="anomaly-timeline">
      <div className="timeline-header">
        <div>
          <div className="eyebrow">INTERACTIVE ANOMALY TIMELINE</div>
          <div className="panel-subtitle">
            Click a detected span to inspect · click/drag timeline to seek (deterministic causal rebuild)
          </div>
        </div>
        <div className="timeline-legend">
          <span><i className="swatch cyan" />anomaly score (uncalibrated)</span>
          <span><i className="swatch red" />supervised span</span>
          {showTruth ? <span><i className="swatch amber dashed" />simulated/dataset truth</span> : null}
          <span><i className="swatch violet dashed" />seek cursor</span>
        </div>
      </div>
      <div className="timeline-svg-wrap">
        <svg
          ref={svgRef}
          viewBox={`0 0 ${width} ${height}`}
          preserveAspectRatio="none"
          role="group"
          aria-label="Mission anomaly timeline"
          onClick={(event) => {
            if ((event.target as Element).closest("[data-span-index]")) return;
            seekFromPointer(event.clientX);
          }}
          style={{ cursor: state.sessionId ? "crosshair" : "default" }}
        >
          <rect x={padLeft} y={padTop} width={plotW} height={plotH} fill="#070d15" stroke="#182330" />
          {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
            const y = padTop + fraction * plotH;
            return (
              <g key={`hgrid-${fraction}`}>
                <line x1={padLeft} x2={padLeft + plotW} y1={y} y2={y} stroke="#15202d" strokeWidth={1} />
                <text x={padLeft - 6} y={y + 3} textAnchor="end" fontSize={9} fill="#70849a" fontFamily="ui-monospace, monospace">
                  {Math.round((1 - fraction) * 100)}%
                </text>
              </g>
            );
          })}
          {[0, 0.25, 0.5, 0.75, 1].map((fraction) => {
            const x = padLeft + fraction * plotW;
            return (
              <g key={`vgrid-${fraction}`}>
                <line x1={x} x2={x} y1={padTop} y2={padTop + plotH} stroke="#101b27" strokeWidth={1} />
                <text x={x} y={height - 10} textAnchor="middle" fontSize={9} fill="#70849a" fontFamily="ui-monospace, monospace">
                  {(fraction * duration).toFixed(0)}s
                </text>
              </g>
            );
          })}

          {showTruth ? (
            <g>
              <rect
                x={xOf(truthStart)}
                y={padTop}
                width={Math.max(2, xOf(truthEnd) - xOf(truthStart))}
                height={plotH}
                fill="rgba(245,158,11,0.10)"
                stroke="rgba(245,158,11,0.55)"
                strokeDasharray="5 4"
                data-testid="timeline-truth-band"
              />
              <text
                x={Math.max(padLeft + 4, Math.min(xOf(truthStart) + 5, padLeft + plotW - 130))}
                y={padTop + 11}
                fontSize={9}
                fill="#f2b756"
                fontFamily="ui-monospace, monospace"
              >
                TRUTH · {labelOf(truth?.kind)} (separate)
              </text>
            </g>
          ) : state.truthKnown && truth && !truth.injected ? (
            <text x={padLeft + 6} y={padTop + 12} fontSize={9} fill="#8fa3bd" fontFamily="ui-monospace, monospace">
              NO ANOMALY INJECTED (ground truth known)
            </text>
          ) : null}

          {state.spans.map((span, index) => {
            const key = spanKey(span);
            const selected = key === state.selectedSpanKey;
            const x0 = xOf(span.start_s);
            const x1 = xOf(span.end_s);
            const w = Math.max(5, x1 - x0);
            const lane = spanLanes.laneByIndex.get(index) ?? 0;
            const laneGap = 3;
            const laneHeight = Math.max(18, plotH / spanLanes.count);
            const laneY = padTop + lane * laneHeight + 1;
            const rectHeight = Math.max(16, laneHeight - laneGap);
            const labelWidth = Math.min(98, Math.max(44, w));
            const labelX = Math.max(padLeft + 1, Math.min(x0, padLeft + plotW - labelWidth - 1));
            return (
              <g
                key={key}
                data-span-index={index}
                data-testid={`timeline-span-${index}`}
                role="button"
                tabIndex={0}
                aria-label={`Detected ${labelOf(span.label)} span ${span.start_s.toFixed(1)} to ${span.end_s.toFixed(1)} seconds`}
                style={{ cursor: "pointer", outline: "none" }}
                onClick={(event) => {
                  event.stopPropagation();
                  onSelectSpan(key);
                }}
                onKeyDown={(event) => {
                  if (event.key === "Enter" || event.key === " ") {
                    event.preventDefault();
                    event.stopPropagation();
                    onSelectSpan(key);
                  }
                }}
              >
                <rect
                  x={x0}
                  y={laneY}
                  width={w}
                  height={rectHeight}
                  fill={selected ? "rgba(239,68,68,0.32)" : "rgba(239,68,68,0.16)"}
                  stroke={selected ? "#ff7a86" : "#ef4444"}
                  strokeWidth={selected ? 1.8 : 1}
                  strokeDasharray={span.ongoing ? "4 3" : undefined}
                />
                <rect
                  x={labelX}
                  y={laneY + rectHeight - 15}
                  width={labelWidth}
                  height={13}
                  rx={2}
                  fill="rgba(7,13,21,0.86)"
                  pointerEvents="none"
                />
                <text
                  x={labelX + 3}
                  y={laneY + rectHeight - 5.5}
                  fontSize={8}
                  fill="#ffd7db"
                  fontFamily="ui-monospace, monospace"
                  pointerEvents="none"
                >
                  {labelOf(span.label).toUpperCase()} · {fmtPercent(span.max_anomaly_prob ?? 0, 0)}
                </text>
                <title>
                  {labelOf(span.label)} · {fmtNumber(span.start_s, 1)}–{fmtNumber(span.end_s, 1)} s · max score {fmtNumber(span.max_anomaly_prob, 3)} · {span.windows} windows · severity {(span.severity?.level ?? "—")} (heuristic)
                </title>
              </g>
            );
          })}

          {probPoints ? (
            <polyline points={probPoints} fill="none" stroke="#38bdf8" strokeWidth={1.6} opacity={0.85} pointerEvents="none" />
          ) : null}
          {state.predictions.map((prediction) =>
            prediction.detected ? (
              <circle
                key={`pt-${prediction.tick}`}
                cx={xOf(prediction.window_end_s)}
                cy={yOf(prediction.anomaly_prob)}
                r={2.6}
                fill="#ef4444"
                pointerEvents="none"
              />
            ) : null,
          )}

          <line
            x1={xOf(currentT)}
            x2={xOf(currentT)}
            y1={padTop - 3}
            y2={padTop + plotH + 3}
            stroke="#c4b5fd"
            strokeWidth={1.5}
            strokeDasharray="3 2"
            pointerEvents="none"
          />
          <text
            x={Math.min(xOf(currentT) + 4, padLeft + plotW - 42)}
            y={padTop + plotH + 22}
            fontSize={8.5}
            fill="#c4b5fd"
            fontFamily="ui-monospace, monospace"
            pointerEvents="none"
          >
            {currentT.toFixed(1)}s
          </text>
        </svg>
      </div>
      <div className="timeline-seek-row">
        <input
          type="range"
          aria-label="Mission timeline seek"
          data-testid="seek-slider"
          min={0}
          max={maxTick}
          step={1}
          value={Math.max(0, Math.min(maxTick, draftTick))}
          disabled={!state.sessionId || seekingingDisabled(state)}
          onChange={(event) => {
            setDragging(true);
            setDraftTick(Number(event.target.value));
          }}
          onPointerUp={() => commitSeek(draftTick)}
          onTouchEnd={() => commitSeek(draftTick)}
          onKeyUp={(event) => {
            if (["ArrowLeft", "ArrowRight", "Home", "End", "PageUp", "PageDown"].includes(event.key)) {
              commitSeek(Number((event.target as HTMLInputElement).value));
            }
          }}
          onBlur={() => {
            if (draftTick !== displayTick) commitSeek(draftTick);
          }}
        />
        <button
          type="button"
          className="btn compact"
          data-testid="seek-apply"
          disabled={!state.sessionId || seekingingDisabled(state)}
          onClick={() => commitSeek(draftTick)}
          title="Seek to this tick; detector state is deterministically rebuilt from the causal prefix"
        >
          {seeking ? "SEEKING…" : "SEEK"}
        </button>
        <span className="seek-readout" data-testid="seek-readout">
          tick {displayTick + 1}/{Math.max(1, state.tickCount)} · {fmtDuration(currentT)} / {fmtDuration(duration)}
        </span>
      </div>
    </section>
  );
}

function seekingingDisabled(state: MissionState): boolean {
  return !state.sessionId || state.status === "stopped" || state.status === "error";
}
