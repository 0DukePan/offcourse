import { useEffect, useMemo, useRef } from "react";
import * as echarts from "echarts";
import type { TelemetryEntry } from "../types";
import { downsampleForDisplay } from "../utils/format";

interface TelemetryChartsProps {
  history: TelemetryEntry[];
  durationS: number;
}

const COLORS = {
  cyan: "#22d3ee",
  green: "#34d399",
  amber: "#f59e0b",
  violet: "#a78bfa",
  red: "#ef4444",
  muted: "#7f93a9",
  grid: "#172330",
};

export default function TelemetryCharts({ history, durationS }: TelemetryChartsProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<echarts.ECharts | null>(null);
  const resizeObserverRef = useRef<ResizeObserver | null>(null);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const sampled = useMemo(() => downsampleForDisplay(history, 320), [history]);

  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;
    const chart = echarts.init(element, undefined, { renderer: "canvas" });
    chartRef.current = chart;
    if (typeof ResizeObserver !== "undefined") {
      const observer = new ResizeObserver(() => chart.resize());
      observer.observe(element);
      resizeObserverRef.current = observer;
    }
    const onWindowResize = () => chart.resize();
    window.addEventListener("resize", onWindowResize);
    return () => {
      window.removeEventListener("resize", onWindowResize);
      resizeObserverRef.current?.disconnect();
      resizeObserverRef.current = null;
      chart.dispose();
      chartRef.current = null;
    };
  }, []);

  useEffect(() => {
    const chart = chartRef.current;
    if (!chart) return;
    if (timerRef.current) clearTimeout(timerRef.current);
    timerRef.current = setTimeout(() => {
      const times = sampled.map((entry) => Number(entry.t_s.toFixed(2)));
      const altitude = sampled.map((entry) => Number(entry.row.alt_m.toFixed(2)));
      const speed = sampled.map((entry) => Number(Math.hypot(entry.row.vx_mps, entry.row.vy_mps).toFixed(2)));
      const battery = sampled.map((entry) => Number(entry.row.battery_pct.toFixed(2)));
      const sats = sampled.map((entry) => Number(entry.row.gps_sats.toFixed(1)));
      const hdop = sampled.map((entry) => Number(entry.row.gps_hdop.toFixed(2)));
      const maxTime = Math.max(durationS, times.length ? times[times.length - 1] : 1, 1);
      const titleStyle = {
        fontSize: 9,
        fontFamily: "ui-monospace, Consolas, monospace",
        fontWeight: 500 as const,
        color: "#9fb1c5",
      };
      const axisLabel = { fontSize: 8, color: COLORS.muted, fontFamily: "ui-monospace, monospace" };
      const makeGrid = (left: number | string, top: number | string, width: string, height: string) => ({
        left,
        top,
        width,
        height,
        containLabel: false,
        show: true,
        borderColor: COLORS.grid,
        backgroundColor: "#070d15",
      });
      const makeXAxis = (gridIndex: number, showLabels: boolean) => ({
        type: "value" as const,
        gridIndex,
        min: 0,
        max: maxTime,
        splitNumber: 3,
        show: showLabels,
        axisLine: { lineStyle: { color: COLORS.grid } },
        axisTick: { show: false },
        axisLabel: { ...axisLabel, hideOverlap: true, formatter: (value: number) => `${Math.round(value)}s` },
        splitLine: { show: false },
      });
      const makeYAxis = (gridIndex: number, extra?: Record<string, unknown>) => ({
        type: "value" as const,
        gridIndex,
        scale: true,
        splitNumber: 2,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel,
        splitLine: { lineStyle: { color: "rgba(23,35,48,0.8)" } },
        ...extra,
      });
      const option: echarts.EChartsOption = {
        animation: false,
        backgroundColor: "transparent",
        textStyle: { fontFamily: "ui-monospace, Consolas, monospace" },
        tooltip: {
          trigger: "axis",
          confine: true,
          backgroundColor: "#0b1118",
          borderColor: "#273647",
          textStyle: { color: "#dbe5f1", fontSize: 10 },
          axisPointer: { type: "line", lineStyle: { color: "#4b5f75" } },
        },
        title: [
          { text: "ALTITUDE (m)", left: 40, top: 2, textStyle: titleStyle },
          { text: "GROUND SPEED (m/s)", left: "57%", top: 2, textStyle: titleStyle },
          { text: "BATTERY (%)", left: 40, top: "55%", textStyle: titleStyle },
          { text: "GPS · SATS/HDOP", left: "57%", top: "55%", textStyle: titleStyle },
        ],
        grid: [
          makeGrid(42, 18, "40%", "30%"),
          makeGrid("58%", 18, "38%", "30%"),
          makeGrid(42, "62%", "40%", "24%"),
          makeGrid("58%", "62%", "38%", "24%"),
        ],
        xAxis: [makeXAxis(0, false), makeXAxis(1, false), makeXAxis(2, true), makeXAxis(3, true)],
        yAxis: [
          makeYAxis(0),
          makeYAxis(1, { min: 0 }),
          makeYAxis(2, { min: 0, max: 100 }),
          makeYAxis(3, { min: 0 }),
        ],
        series: [
          {
            name: "altitude_m",
            type: "line",
            xAxisIndex: 0,
            yAxisIndex: 0,
            data: times.map((time, index) => [time, altitude[index]]),
            showSymbol: false,
            lineStyle: { width: 1.7, color: COLORS.cyan },
            itemStyle: { color: COLORS.cyan },
          },
          {
            name: "ground_speed_mps",
            type: "line",
            xAxisIndex: 1,
            yAxisIndex: 1,
            data: times.map((time, index) => [time, speed[index]]),
            showSymbol: false,
            lineStyle: { width: 1.7, color: COLORS.green },
            itemStyle: { color: COLORS.green },
          },
          {
            name: "battery_pct",
            type: "line",
            xAxisIndex: 2,
            yAxisIndex: 2,
            data: times.map((time, index) => [time, battery[index]]),
            showSymbol: false,
            lineStyle: { width: 1.7, color: COLORS.amber },
            itemStyle: { color: COLORS.amber },
          },
          {
            name: "gps_sats",
            type: "line",
            xAxisIndex: 3,
            yAxisIndex: 3,
            data: times.map((time, index) => [time, sats[index]]),
            showSymbol: false,
            lineStyle: { width: 1.6, color: COLORS.violet },
            itemStyle: { color: COLORS.violet },
          },
          {
            name: "gps_hdop",
            type: "line",
            xAxisIndex: 3,
            yAxisIndex: 3,
            data: times.map((time, index) => [time, hdop[index]]),
            showSymbol: false,
            lineStyle: { width: 1.4, color: COLORS.red, type: "dashed" },
            itemStyle: { color: COLORS.red },
          },
        ],
      };
      chart.setOption(option, { notMerge: true, lazyUpdate: true });
    }, 90);
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current);
    };
  }, [sampled, durationS]);

  return (
    <section className="charts-panel" data-testid="telemetry-charts">
      <div className="charts-heading">
        <div>
          <div className="eyebrow">APACHE ECHARTS · ACTUAL TELEMETRY</div>
          <div className="panel-subtitle">battery · GPS · altitude · speed (downsampled for display only)</div>
        </div>
        <span className="mono muted">{sampled.length} samples</span>
      </div>
      <div className="charts-canvas-wrap">
        <div ref={containerRef} className="charts-canvas" data-testid="echarts-canvas" />
        {!history.length ? <div className="charts-empty">Awaiting telemetry…</div> : null}
      </div>
    </section>
  );
}
