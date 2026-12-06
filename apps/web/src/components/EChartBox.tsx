"use client";

import React, { useEffect, useRef, useState } from "react";

interface EChartBoxProps {
  option: Record<string, unknown>;
  height?: number;
  className?: string;
}

let echartsPromise: Promise<typeof import("echarts/core")> | null = null;

function loadTreeShakenECharts() {
  if (!echartsPromise) {
    echartsPromise = Promise.all([
      import("echarts/core"),
      import("echarts/charts"),
      import("echarts/components"),
      import("echarts/renderers"),
    ]).then(([core, charts, components, renderers]) => {
      core.use([
        charts.BarChart,
        charts.LineChart,
        charts.ScatterChart,
        charts.HeatmapChart,
        charts.GraphChart,
        components.GridComponent,
        components.TooltipComponent,
        components.LegendComponent,
        components.VisualMapComponent,
        renderers.CanvasRenderer,
      ]);
      return core;
    });
  }
  return echartsPromise;
}

export function EChartBox({ option, height = 280, className = "" }: EChartBoxProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [ready, setReady] = useState(false);

  useEffect(() => {
    let cancelled = false;
    let observer: ResizeObserver | null = null;
    let instance: import("echarts/core").ECharts | null = null;

    loadTreeShakenECharts().then((echarts) => {
      if (cancelled || !containerRef.current) return;
      instance = echarts.init(containerRef.current, undefined, { renderer: "canvas" });
      const mergedOption: Record<string, unknown> = {
        backgroundColor: "transparent",
        color: ["#38BDF8", "#6366F1", "#10B981", "#F59E0B", "#F43F5E", "#A78BFA"],
        textStyle: { color: "#CBD5E1", fontFamily: "Inter, system-ui, sans-serif", fontSize: 11 },
        grid: { left: 48, right: 20, top: 28, bottom: 44, containLabel: true },
        ...option,
      };
      instance.setOption(mergedOption, true);
      setReady(true);

      observer = new ResizeObserver(() => {
        instance?.resize();
      });
      observer.observe(containerRef.current);
    });

    return () => {
      cancelled = true;
      observer?.disconnect();
      instance?.dispose();
    };
  }, [option]);

  return (
    <div className={`relative ${className}`} style={{ height: `${height}px`, width: "100%" }}>
      {!ready && (
        <div className="absolute inset-0 flex items-center justify-center text-[11px] font-mono text-slate-500">
          Loading chart...
        </div>
      )}
      <div ref={containerRef} style={{ height: `${height}px`, width: "100%" }} />
    </div>
  );
}
