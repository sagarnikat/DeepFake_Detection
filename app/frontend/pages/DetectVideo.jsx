import { useRef, useState } from "react";
import { Link } from "react-router-dom";

const API_BASE = import.meta.env.VITE_API_BASE ?? "";

const STATUS_STYLE = {
  ok: "text-green-400 border-green-700 bg-green-950/30",
  warn: "text-yellow-300 border-yellow-700 bg-yellow-950/30",
  fail: "text-red-400 border-red-700 bg-red-950/40",
  unsupported: "text-gray-400 border-gray-700 bg-gray-900/40",
};

function ScoreBar({ value }) {
  const pct = Math.max(0, Math.min(100, (Number(value) || 0) * 100));
  return (
    <div className="h-2 w-full rounded bg-gray-800 overflow-hidden">
      <div
        className={`h-full ${pct >= 50 ? "bg-red-500" : "bg-green-500"}`}
        style={{ width: `${pct}%` }}
      />
    </div>
  );
}

function SignalCard({ signal }) {
  const cls = STATUS_STYLE[signal.status] || STATUS_STYLE.unsupported;
  return (
    <li className={`rounded-lg border p-4 ${cls}`}>
      <div className="flex items-center justify-between gap-3">
        <span className="text-sm font-semibold capitalize text-white">
          {(signal.name || "signal").replace(/_/g, " ")}
        </span>
        <span className="text-xs uppercase tracking-wide">{signal.status}</span>
      </div>
      <p className="text-sm text-gray-300 mt-1">{signal.summary}</p>
    </li>
  );
}

export default function DetectVideo() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [isImage, setIsImage] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const inputRef = useRef(null);

  const onPick = (e) => {
    const f = e.target.files?.[0] ?? null;
    setFile(f);
    setResult(null);
    setError(null);
    setIsImage(Boolean(f && f.type?.startsWith("image/")));
    setPreview(f ? URL.createObjectURL(f) : null);
  };

  const onAnalyze = async () => {
    if (!file) {
      setError("Please choose an image or video file first.");
      return;
    }
    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(`${API_BASE}/analyze`, { method: "POST", body: form });
      const data = await res.json();

      if (!res.ok) {
        setError(data.message || data.error || "Analysis failed.");
      } else if (data.status === "no_faces") {
        setResult(data);
        setError("No face was detected, so the deep-learning models did not run. Forensic checks are still shown below.");
      } else {
        setResult(data);
      }
    } catch {
      setError(
        "Could not reach the backend. Make sure it is running (python -m app.server)."
      );
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
    if (inputRef.current) inputRef.current.value = "";
  };

  const label = result?.label;
  const isFake = label === "FAKE";
  const reasons = result?.forgery_reasons?.reasons ?? [];
  const models = result?.models ?? [];
  const signals = result?.forensics?.signals ?? [];
  const gradcams = result?.gradcam ?? [];
  const lipsync = result?.lipsync;
  const reportUrl = result?.report?.pdf_url ? `${API_BASE}${result.report.pdf_url}` : null;

  return (
    <section className="max-w-6xl mx-auto px-6 py-10">
      <h2 className="text-3xl md:text-4xl font-extrabold text-center mb-8 drop-shadow-[0_0_10px_#00f5d4]">
        Analyze Image or Video
      </h2>

      <div className="bg-[#0f182c]/70 border border-gray-700 rounded-xl p-6 shadow-[0_0_20px_#00f5d455]">
        <label className="block text-sm font-semibold text-teal-300 mb-2">
          Upload an image or video (.jpg, .png, .mp4, .avi, .mov, .mkv)
        </label>
        <input
          ref={inputRef}
          type="file"
          accept="image/*,video/*"
          onChange={onPick}
          className="block w-full text-sm text-gray-300 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:bg-teal-400 file:text-black file:font-semibold hover:file:bg-teal-300 cursor-pointer"
        />

        {preview && !isImage && (
          <video
            src={preview}
            controls
            className="mt-4 w-full max-h-80 rounded-lg border border-gray-700"
          />
        )}
        {preview && isImage && (
          <img
            src={preview}
            alt="Preview"
            className="mt-4 w-full max-h-80 object-contain rounded-lg border border-gray-700"
          />
        )}

        <div className="flex flex-wrap gap-3 mt-5">
          <button
            onClick={onAnalyze}
            disabled={loading || !file}
            className="bg-teal-400 text-black font-semibold px-6 py-2.5 rounded-lg hover:bg-teal-300 transition-all disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {loading ? "Analyzing..." : "Run Full Analysis"}
          </button>
          <button
            onClick={reset}
            disabled={loading}
            className="px-6 py-2.5 rounded-lg border border-gray-600 text-gray-300 hover:bg-gray-800 transition-all disabled:opacity-50"
          >
            Reset
          </button>
          <Link
            to="/"
            className="px-6 py-2.5 rounded-lg border border-gray-600 text-gray-300 hover:bg-gray-800 transition-all"
          >
            Back
          </Link>
        </div>

        {loading && (
          <p className="mt-4 text-sm text-gray-400 animate-pulse">
            Extracting faces, running three detectors, Grad-CAM and forensic checks…
          </p>
        )}
        {error && (
          <p className="mt-4 text-sm text-yellow-300 bg-yellow-950/30 border border-yellow-800 rounded-lg p-3">
            {error}
          </p>
        )}
      </div>

      {result && (
        <div className="mt-8 space-y-6">
          <div
            className={`rounded-xl p-6 border text-center ${
              isFake
                ? "border-red-600 bg-red-950/40"
                : label === "REAL"
                ? "border-green-600 bg-green-950/30"
                : "border-gray-600 bg-gray-900/40"
            }`}
          >
            <p className="text-sm uppercase tracking-widest text-gray-400">Verdict</p>
            <p
              className={`text-4xl font-extrabold ${
                isFake ? "text-red-400" : label === "REAL" ? "text-green-400" : "text-gray-300"
              }`}
            >
              {label}{" "}
              <span className="text-base font-normal text-gray-400">
                ({result.media_type})
              </span>
            </p>
            <p className="text-gray-300 mt-1">
              Confidence: <span className="font-semibold text-white">{result.confidence}%</span>
              {result.ensemble?.fake_probability !== undefined && (
                <span className="ml-3 text-gray-400">
                  ensemble fake probability: {result.ensemble.fake_probability}
                </span>
              )}
            </p>
            {reportUrl && (
              <a
                href={reportUrl}
                className="inline-block mt-4 bg-teal-400 text-black font-semibold px-5 py-2 rounded-lg hover:bg-teal-300"
              >
                Download PDF report
              </a>
            )}
          </div>

          {models.length > 0 && (
            <div>
              <h3 className="text-xl font-semibold text-teal-300 mb-3">Per-model scores</h3>
              <div className="overflow-x-auto rounded-lg border border-gray-700">
                <table className="min-w-full text-sm">
                  <thead className="bg-[#0b1221] text-gray-300">
                    <tr>
                      <th className="text-left px-4 py-2">Model</th>
                      <th className="text-left px-4 py-2">Fake probability</th>
                      <th className="text-left px-4 py-2">Verdict</th>
                      <th className="text-left px-4 py-2">Faces</th>
                      <th className="text-left px-4 py-2">Licence</th>
                    </tr>
                  </thead>
                  <tbody>
                    {models.map((m) => (
                      <tr key={m.name} className="border-t border-gray-800">
                        <td className="px-4 py-3 text-white">{m.title || m.name}</td>
                        <td className="px-4 py-3 w-64">
                          <div className="flex items-center gap-2">
                            <span className="w-12 text-gray-300">{m.fake_probability}</span>
                            <ScoreBar value={m.fake_probability} />
                          </div>
                        </td>
                        <td className={`px-4 py-3 ${m.label === "FAKE" ? "text-red-400" : "text-green-400"}`}>
                          {m.label}
                        </td>
                        <td className="px-4 py-3 text-gray-400">{m.faces}</td>
                        <td className="px-4 py-3 text-gray-500 text-xs">{m.license}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {result.unavailable_models?.length > 0 && (
                <p className="text-xs text-yellow-300 mt-2">
                  Unavailable: {result.unavailable_models.map((m) => m.name).join(", ")}
                </p>
              )}
            </div>
          )}

          {gradcams.length > 0 && (
            <div>
              <h3 className="text-xl font-semibold text-teal-300 mb-3">Grad-CAM heatmaps</h3>
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-3">
                {gradcams.map((g, i) => (
                  <div key={i} className="rounded-lg overflow-hidden border border-gray-700">
                    <img
                      src={`data:image/png;base64,${g.image_b64}`}
                      alt={`${g.model} Grad-CAM`}
                      className="w-full h-auto"
                    />
                    <p className="text-xs text-center text-gray-400 py-1">
                      {g.model} · frame {g.frame_idx}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {result.frames?.length > 0 && (
            <div>
              <h3 className="text-xl font-semibold text-teal-300 mb-3">
                Top suspicious frames
              </h3>
              <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-3">
                {result.frames.map((b64, i) => (
                  <div key={i} className="rounded-lg overflow-hidden border border-gray-700">
                    <img
                      src={`data:image/jpeg;base64,${b64}`}
                      alt={`Frame ${i + 1}`}
                      className="w-full h-auto"
                    />
                    {result.frame_scores?.[i] !== undefined && (
                      <p className="text-xs text-center text-gray-400 py-1">
                        score {result.frame_scores[i]}
                      </p>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}

          {signals.length > 0 && (
            <div>
              <h3 className="text-xl font-semibold text-teal-300 mb-1">
                Forensic signals
              </h3>
              <p className="text-xs text-gray-500 mb-3">
                {result.forensics?.summary?.note}
              </p>
              <ul className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {signals.map((s, i) => (
                  <SignalCard key={i} signal={s} />
                ))}
              </ul>
            </div>
          )}

          {lipsync && (
            <div>
              <h3 className="text-xl font-semibold text-teal-300 mb-3">Lip-sync proxy</h3>
              <div className={`rounded-lg border p-4 ${STATUS_STYLE[lipsync.status] || STATUS_STYLE.unsupported}`}>
                <p className="text-sm text-gray-200">{lipsync.summary}</p>
                {lipsync.details?.lag_ms !== undefined && (
                  <p className="text-xs text-gray-400 mt-1">
                    lag {lipsync.details.lag_ms} ms · correlation {lipsync.details.correlation}
                  </p>
                )}
                <p className="text-xs text-gray-500 mt-1">
                  Classical audio-energy vs mouth-motion proxy; not a trained lip-sync detector.
                </p>
              </div>
            </div>
          )}

          {reasons.length > 0 && (
            <div>
              <h3 className="text-xl font-semibold text-teal-300 mb-3">
                Forgery reasoning
              </h3>
              <ul className="space-y-3">
                {reasons.map((r, i) => (
                  <li key={i} className="bg-[#0f182c]/70 border border-gray-700 rounded-lg p-4">
                    <div className="flex justify-between items-center mb-1">
                      <span className="text-sm font-semibold text-white capitalize">
                        {r.type?.replace(/_/g, " ")}
                      </span>
                      {typeof r.score === "number" && (
                        <span className="text-xs text-gray-400">
                          score {r.score.toFixed?.(3) ?? r.score}
                        </span>
                      )}
                    </div>
                    <p className="text-sm text-gray-300">{r.reason}</p>
                    {r.evidence_frames?.length > 0 && (
                      <p className="text-xs text-gray-500 mt-1">
                        evidence frames: {r.evidence_frames.join(", ")}
                      </p>
                    )}
                  </li>
                ))}
              </ul>
            </div>
          )}

          <p className="text-xs text-gray-500 border-t border-gray-800 pt-3">
            {result.disclaimer}
          </p>
        </div>
      )}
    </section>
  );
}
