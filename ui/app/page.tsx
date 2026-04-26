"use client";

import { useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type Sample = {
  gen_id: string;
  text: string;
  label: string;
  validator_score: number;
  accepted: number;
};

type GenResponse = {
  samples: Sample[];
  n_generated: number;
  n_accepted: number;
  quality_pass_rate: number;
  downstream_uplift_estimate: number;
  disclaimer: string;
};

export default function Home() {
  const [n, setN] = useState(50);
  const [label, setLabel] = useState("any");
  const [resp, setResp] = useState<GenResponse | null>(null);
  const [loading, setLoading] = useState(false);

  async function run() {
    setLoading(true);
    const r = await fetch(`${API}/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ schema_name: "ticket_4class", n, label }),
    });
    setResp(await r.json());
    setLoading(false);
  }

  return (
    <main className="min-h-screen p-8 max-w-4xl mx-auto">
      <h1 className="text-3xl font-bold">Synthetic Training Data Studio</h1>
      <p className="opacity-70 mb-6">
        Teacher-student augmentation with programmatic validators. Vendor-neutral teacher; the
        validator stack is the source of truth for acceptance.
      </p>

      <div className="grid grid-cols-3 gap-3 max-w-xl">
        <label className="col-span-1">
          <div className="text-xs uppercase opacity-60">Samples</div>
          <input
            type="number"
            min={1}
            max={500}
            value={n}
            onChange={(e) => setN(parseInt(e.target.value || "1"))}
            className="rounded-xl border px-3 py-2 w-full"
          />
        </label>
        <label className="col-span-1">
          <div className="text-xs uppercase opacity-60">Label</div>
          <select
            value={label}
            onChange={(e) => setLabel(e.target.value)}
            className="rounded-xl border px-3 py-2 w-full"
          >
            <option value="any">any</option>
            <option value="billing">billing</option>
            <option value="technical">technical</option>
            <option value="account">account</option>
            <option value="other">other</option>
          </select>
        </label>
        <button
          onClick={run}
          disabled={loading}
          className="rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50 self-end"
        >
          {loading ? "Generating..." : "Generate"}
        </button>
      </div>

      {resp && (
        <>
          <div className="mt-8 grid grid-cols-3 gap-4">
            <Stat label="Pass rate" value={(resp.quality_pass_rate * 100).toFixed(1) + "%"} />
            <Stat label="Accepted / Generated" value={`${resp.n_accepted} / ${resp.n_generated}`} />
            <Stat
              label="Downstream uplift"
              value={(resp.downstream_uplift_estimate * 100).toFixed(1) + " pts"}
            />
          </div>

          <Gauge pct={resp.quality_pass_rate} />

          <div className="mt-6 rounded-2xl border p-4">
            <div className="text-xs uppercase opacity-60 mb-2">Sample preview</div>
            <ul className="space-y-2">
              {resp.samples.map((s) => (
                <li key={s.gen_id} className="flex justify-between gap-3">
                  <span className="font-mono text-xs opacity-50 w-24">{s.gen_id}</span>
                  <span className="flex-1">{s.text}</span>
                  <span className="text-xs opacity-60 w-20">{s.label}</span>
                  <span
                    className={`text-xs w-16 text-right ${
                      s.accepted ? "text-emerald-600" : "text-rose-600"
                    }`}
                  >
                    {(s.validator_score * 100).toFixed(0)}%
                  </span>
                </li>
              ))}
            </ul>
          </div>
          <p className="mt-6 text-xs opacity-60 italic">{resp.disclaimer}</p>
        </>
      )}
    </main>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-2xl border p-4">
      <div className="text-xs uppercase tracking-wide opacity-60">{label}</div>
      <div className="text-2xl font-semibold mt-1">{value}</div>
    </div>
  );
}

function Gauge({ pct }: { pct: number }) {
  const w = Math.max(0, Math.min(1, pct)) * 100;
  return (
    <div className="mt-4">
      <div className="text-xs uppercase opacity-60 mb-1">Validator pass rate</div>
      <div className="h-3 w-full bg-zinc-100 rounded-full overflow-hidden">
        <div
          className="h-3 bg-emerald-500"
          style={{ width: `${w}%` }}
        />
      </div>
    </div>
  );
}
