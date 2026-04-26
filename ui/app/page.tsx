"use client";

import { useEffect, useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type HistoryPoint = { month: string; openings: number };
type ForecastPoint = { month: string; yhat: number; lower: number; upper: number };
type Resp = {
  sector: string;
  history: HistoryPoint[];
  forecast: ForecastPoint[];
  decision_aid_disclaimer: string;
};

export default function Home() {
  const [sectors, setSectors] = useState<string[]>([]);
  const [sector, setSector] = useState<string>("Information Technology");
  const [horizon, setHorizon] = useState<number>(12);
  const [data, setData] = useState<Resp | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetch(`${API}/sectors`).then((r) => r.json()).then(setSectors);
  }, []);

  async function run() {
    setLoading(true);
    const res = await fetch(
      `${API}/forecast/${encodeURIComponent(sector)}?horizon=${horizon}`,
    );
    setData(await res.json());
    setLoading(false);
  }

  return (
    <main className="min-h-screen p-8 max-w-4xl mx-auto">
      <h1 className="text-3xl font-bold">Workforce Demand Forecast</h1>
      <p className="opacity-70 mb-6">
        Sector-level openings forecast with 95% confidence band — postings as the leading indicator.
      </p>

      <div className="flex flex-wrap items-end gap-3">
        <label className="flex flex-col">
          <span className="text-xs opacity-60 mb-1">Sector</span>
          <select
            className="border rounded-xl p-2 min-w-[16rem]"
            value={sector}
            onChange={(e) => setSector(e.target.value)}
          >
            {sectors.map((s) => (
              <option key={s} value={s}>{s}</option>
            ))}
          </select>
        </label>
        <label className="flex flex-col">
          <span className="text-xs opacity-60 mb-1">Horizon (months)</span>
          <input
            type="number"
            min={1}
            max={24}
            className="border rounded-xl p-2 w-24"
            value={horizon}
            onChange={(e) => setHorizon(Number(e.target.value))}
          />
        </label>
        <button
          onClick={run}
          disabled={loading}
          className="rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50"
        >
          {loading ? "Forecasting..." : "Forecast"}
        </button>
      </div>

      {data && <Chart data={data} />}
      {data && (
        <p className="mt-6 text-xs opacity-60 italic">
          {data.decision_aid_disclaimer}
        </p>
      )}
    </main>
  );
}

function Chart({ data }: { data: Resp }) {
  const W = 720, H = 280, padL = 40, padB = 30, padT = 10, padR = 10;
  const allPts = [
    ...data.history.map((p) => ({ x: p.month, v: p.openings, lo: p.openings, hi: p.openings, kind: "hist" as const })),
    ...data.forecast.map((p) => ({ x: p.month, v: p.yhat, lo: p.lower, hi: p.upper, kind: "fc" as const })),
  ];
  if (allPts.length === 0) return null;
  const xs = allPts.map((_, i) => i);
  const ymin = Math.min(...allPts.map((p) => p.lo));
  const ymax = Math.max(...allPts.map((p) => p.hi));
  const xScale = (i: number) => padL + (i * (W - padL - padR)) / Math.max(xs.length - 1, 1);
  const yScale = (v: number) =>
    H - padB - ((v - ymin) * (H - padT - padB)) / Math.max(ymax - ymin, 1);

  const histLine = data.history
    .map((p, i) => `${i === 0 ? "M" : "L"} ${xScale(i)} ${yScale(p.openings)}`)
    .join(" ");
  const fcLine = data.forecast
    .map((p, i) => `${i === 0 ? "M" : "L"} ${xScale(data.history.length + i)} ${yScale(p.yhat)}`)
    .join(" ");
  const band = [
    ...data.forecast.map((p, i) => `${i === 0 ? "M" : "L"} ${xScale(data.history.length + i)} ${yScale(p.upper)}`),
    ...data.forecast.slice().reverse().map((p, j) => {
      const i = data.forecast.length - 1 - j;
      return `L ${xScale(data.history.length + i)} ${yScale(p.lower)}`;
    }),
    "Z",
  ].join(" ");

  return (
    <div className="mt-8 rounded-2xl border p-4">
      <div className="text-xs uppercase opacity-60 mb-2">{data.sector} — openings</div>
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-72">
        <path d={band} fill="rgb(244 63 94 / 0.15)" stroke="none" />
        <path d={histLine} stroke="black" fill="none" strokeWidth={2} />
        <path d={fcLine} stroke="rgb(244 63 94)" fill="none" strokeWidth={2} strokeDasharray="4 3" />
        <line x1={padL} x2={W - padR} y1={H - padB} y2={H - padB} stroke="#ccc" />
        <line x1={padL} x2={padL} y1={padT} y2={H - padB} stroke="#ccc" />
        <text x={padL} y={padT + 12} fontSize="10" fill="#666">openings</text>
      </svg>
      <div className="text-xs opacity-60">
        Solid black: history. Dashed red: point forecast. Pink band: 95% PI.
      </div>
    </div>
  );
}
