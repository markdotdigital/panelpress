import { useEffect, useMemo, useState } from "react";
import {
  Check,
  CheckCircle2,
  Cloud,
  Cpu,
  KeyRound,
  Laptop,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";
import type {
  OnboardingApplyResponse,
  OnboardingCandidateEngine,
  OnboardingProbeResponse,
  OnboardingProfileId,
} from "../api/client";
import * as api from "../api/client";

interface OnboardingWizardModalProps {
  open: boolean;
  onClose: () => void;
  activeProjectSlug?: string | null;
  initialProbe?: OnboardingProbeResponse | null;
  onCompleted: (result: OnboardingApplyResponse) => Promise<void> | void;
}

const PROFILE_ICON: Record<OnboardingProfileId, typeof Laptop> = {
  mac_silicon: Laptop,
  pc_gpu_comfyui: Cpu,
  cloud_byo_key: Cloud,
};

interface EditableCandidate extends OnboardingCandidateEngine {
  selected: boolean;
}

function buildEditableCandidates(
  probeResp: OnboardingProbeResponse | null,
  profileId: OnboardingProfileId
): EditableCandidate[] {
  const prof =
    probeResp?.profiles.find((p) => p.id === profileId) ?? probeResp?.profiles[0] ?? null;
  if (!prof) return [];
  return prof.candidates.map((c) => ({
    ...c,
    selected: c.selected_by_default,
  }));
}

export function OnboardingWizardModal({
  open,
  onClose,
  activeProjectSlug = null,
  initialProbe = null,
  onCompleted,
}: OnboardingWizardModalProps) {
  const [probe, setProbe] = useState<OnboardingProbeResponse | null>(initialProbe);
  const [loading, setLoading] = useState(false);
  const [applying, setApplying] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [selectedProfile, setSelectedProfile] = useState<OnboardingProfileId>(
    initialProbe?.recommended_profile ?? "mac_silicon"
  );
  const [candidates, setCandidates] = useState<EditableCandidate[]>(() =>
    buildEditableCandidates(initialProbe, initialProbe?.recommended_profile ?? "mac_silicon")
  );
  const [appliedResult, setAppliedResult] = useState<OnboardingApplyResponse | null>(null);

  const runProbe = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.probeOnboarding();
      setProbe(res);
      setSelectedProfile(res.recommended_profile);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to probe local hardware");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (!open) return;
    setAppliedResult(null);
    setError(null);
    if (initialProbe) {
      setProbe(initialProbe);
      setSelectedProfile(initialProbe.recommended_profile);
    } else {
      void runProbe();
    }
  }, [open, initialProbe]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        if (typeof document !== "undefined" && document.querySelector("dialog[open]")) return;
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  const activeProfileObj = useMemo(
    () => probe?.profiles.find((p) => p.id === selectedProfile) ?? probe?.profiles[0] ?? null,
    [probe, selectedProfile]
  );

  useEffect(() => {
    if (!activeProfileObj) {
      setCandidates([]);
      return;
    }
    setCandidates(
      activeProfileObj.candidates.map((c) => ({
        ...c,
        selected: c.selected_by_default,
      }))
    );
  }, [activeProfileObj]);

  if (!open) return null;

  const selectedCount = candidates.filter((c) => c.selected).length;

  const handleToggleCandidate = (id: string) => {
    setCandidates((prev) =>
      prev.map((c) => (c.id === id ? { ...c, selected: !c.selected } : c))
    );
  };

  const handleUpdateCandidate = (
    id: string,
    patch: Partial<Pick<EditableCandidate, "endpoint" | "default_model" | "api_key_env">>
  ) => {
    setCandidates((prev) =>
      prev.map((c) => (c.id === id ? { ...c, ...patch } : c))
    );
  };

  const handleApply = async () => {
    const chosen = candidates.filter((c) => c.selected);
    if (chosen.length === 0) {
      setError("Select at least one engine to configure.");
      return;
    }
    setApplying(true);
    setError(null);
    try {
      const res = await api.applyOnboarding({
        profile: selectedProfile,
        engines: chosen.map((c) => ({
          id: c.id,
          name: c.name,
          role: c.role,
          adapter: c.adapter,
          enabled: true,
          endpoint: c.endpoint,
          default_model: c.default_model,
          api_key_env: c.api_key_env ?? null,
        })),
        probe_applied: true,
        set_project_defaults_slug: activeProjectSlug ?? null,
      });
      setAppliedResult(res);
      await onCompleted(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save onboarding configuration");
    } finally {
      setApplying(false);
    }
  };

  return (
    <div
      data-testid="onboarding-wizard-modal"
      className="fixed inset-0 z-50 bg-black/75 backdrop-blur-xs flex items-center justify-center p-3 sm:p-5 overscroll-contain"
      role="dialog"
      aria-modal="true"
      aria-labelledby="onboarding-wizard-title"
    >
      <div className="w-full max-w-2xl max-h-[90dvh] rounded-2xl bg-[#12141A] border border-white/[0.12] shadow-2xl flex flex-col overflow-hidden overscroll-contain">
        {/* Header */}
        <div className="px-4 py-3.5 border-b border-white/[0.08] flex items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <span className="w-8 h-8 rounded-xl bg-[#E5484D]/15 border border-[#E5484D]/45 flex items-center justify-center shrink-0">
              <Sparkles className="w-4 h-4 text-[#E5484D]" />
            </span>
            <div className="min-w-0">
              <h1
                id="onboarding-wizard-title"
                className="text-sm font-semibold text-[#E6E8EC] truncate"
              >
                Hardware Onboarding Wizard
              </h1>
              <p className="text-[11px] text-[#8C93A3] truncate">
                Auto-detect local AI apps &amp; cloud API keys to set up PanelPress in 2 minutes.
              </p>
            </div>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              data-testid="onboarding-reprobe-btn"
              disabled={loading || applying}
              onClick={() => void runProbe()}
              className="min-h-[40px] px-2.5 rounded-lg bg-[#181B22] hover:bg-[#1F232C] border border-white/[0.08] text-xs text-[#E6E8EC] flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
              <span>{loading ? "Scanning..." : "Re-Scan"}</span>
            </button>
            <button
              type="button"
              data-testid="onboarding-close-btn"
              onClick={onClose}
              aria-label="Close Hardware Onboarding Wizard"
              className="min-h-[40px] min-w-[40px] flex items-center justify-center rounded-lg text-[#8C93A3] hover:text-[#E6E8EC] hover:bg-[#181B22] cursor-pointer"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        </div>

        {/* Body */}
        <div className="flex-1 overflow-y-auto p-4 space-y-4 overscroll-contain">
          {error && (
            <div className="p-3 rounded-xl bg-[#E5484D]/15 border border-[#E5484D]/50 text-xs text-[#E6E8EC]">
              {error}
            </div>
          )}

          {loading && !probe ? (
            <div className="py-12 text-center text-xs text-[#8C93A3]">
              Scanning local services &amp; API keys...
            </div>
          ) : appliedResult ? (
            <div
              data-testid="onboarding-applied-summary"
              className="p-4 rounded-xl bg-emerald-500/10 border border-emerald-500/40 space-y-3"
            >
              <div className="flex items-center gap-2 text-emerald-300 text-sm font-semibold">
                <CheckCircle2 className="w-5 h-5" />
                <span>Studio engines configured!</span>
              </div>
              <p className="text-xs text-[#E6E8EC]">
                Saved {appliedResult.applied_engine_ids.length} engine(s) to{" "}
                <code className="font-mono text-[#00CEC9]">studio.local.yaml</code>:
              </p>
              <div className="flex flex-wrap gap-1.5">
                {appliedResult.applied_engine_ids.map((eid) => {
                  const probeInfo = appliedResult.probes?.[eid] as
                    | { status?: string; online?: boolean }
                    | undefined;
                  const probeStatus = probeInfo?.status ? String(probeInfo.status) : null;
                  const isOnline = probeInfo?.online === true || probeStatus === "online";
                  return (
                    <span
                      key={eid}
                      className="px-2 py-1 rounded-lg bg-[#181B22] border border-white/[0.1] text-[11px] font-mono text-[#E6E8EC] inline-flex items-center gap-1.5"
                    >
                      <span>{eid}</span>
                      {probeStatus && (
                        <span
                          className={`px-1.5 py-0.5 rounded text-[9px] uppercase border ${
                            isOnline
                              ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                              : "bg-amber-500/15 border-amber-500/40 text-amber-200"
                          }`}
                        >
                          {probeStatus}
                        </span>
                      )}
                    </span>
                  );
                })}
              </div>
              <button
                type="button"
                data-testid="onboarding-finish-btn"
                onClick={onClose}
                className="min-h-[40px] px-4 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] text-white text-xs font-semibold cursor-pointer"
              >
                Start Creating
              </button>
            </div>
          ) : probe ? (
            <>
              {/* Step 1: Hardware Profile Picker */}
              <section className="space-y-2">
                <div className="flex items-center justify-between">
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-[#8C93A3]">
                    1. Choose Your Studio Hardware Profile
                  </h2>
                  <span className="text-[10px] font-mono text-[#8C93A3]">
                    Host: {probe.host.os} · {probe.host.arch}
                  </span>
                </div>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                  {probe.profiles.map((prof) => {
                    const Icon = PROFILE_ICON[prof.id] ?? Cpu;
                    const active = prof.id === selectedProfile;
                    return (
                      <button
                        key={prof.id}
                        type="button"
                        data-testid={`onboarding-profile-${prof.id}`}
                        onClick={() => setSelectedProfile(prof.id)}
                        className={`p-3 rounded-xl border text-left transition-colors cursor-pointer space-y-1.5 ${
                          active
                            ? "bg-[#E5484D]/15 border-[#E5484D] text-[#E6E8EC]"
                            : "bg-[#181B22] border-white/[0.08] hover:border-white/[0.2] text-[#E6E8EC]"
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1">
                          <Icon className="w-4 h-4 text-[#E5484D]" />
                          {prof.recommended && (
                            <span className="px-1.5 py-0.5 rounded bg-emerald-500/20 border border-emerald-500/40 text-[9px] font-semibold text-emerald-300">
                              Recommended
                            </span>
                          )}
                        </div>
                        <div className="text-xs font-semibold">{prof.title}</div>
                        <p className="text-[11px] text-[#8C93A3] leading-snug">{prof.subtitle}</p>
                      </button>
                    );
                  })}
                </div>
              </section>

              {/* Environment Key Readiness Strip */}
              <section className="p-3 rounded-xl bg-[#181B22]/80 border border-white/[0.08] space-y-2">
                <div className="flex items-center gap-1.5 text-[11px] font-semibold text-[#E6E8EC]">
                  <KeyRound className="w-3.5 h-3.5 text-[#00CEC9]" />
                  <span>Detected Environment Keys (Never Written to Config)</span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {Object.entries(probe.env_keys).map(([adapterKey, info]) => (
                    <span
                      key={adapterKey}
                      className={`px-2 py-1 rounded-md text-[10px] font-mono border ${
                        info.configured
                          ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                          : "bg-[#12141A] border-white/[0.08] text-[#8C93A3]"
                      }`}
                    >
                      {info.env_var}: {info.configured ? "ready" : "unset"}
                    </span>
                  ))}
                </div>
              </section>

              {/* Step 2: Candidate Engines */}
              <section className="space-y-2">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-[#8C93A3]">
                  2. Review & Customize Engines ({selectedCount} selected)
                </h2>
                <div className="space-y-2">
                  {candidates.map((cand) => (
                    <div
                      key={cand.id}
                      data-testid={`onboarding-candidate-${cand.id}`}
                      className={`p-3 rounded-xl border transition-colors space-y-2 ${
                        cand.selected
                          ? "bg-[#181B22] border-[#E5484D]/50"
                          : "bg-[#12141A] border-white/[0.06] opacity-70"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <label className="flex items-center gap-2 cursor-pointer min-w-0">
                          <input
                            type="checkbox"
                            checked={cand.selected}
                            onChange={() => handleToggleCandidate(cand.id)}
                            className="w-4 h-4 accent-[#E5484D] cursor-pointer"
                          />
                          <div className="min-w-0">
                            <div className="text-xs font-semibold text-[#E6E8EC] truncate">
                              {cand.name}
                            </div>
                            <div className="text-[10px] font-mono text-[#8C93A3]">
                              {cand.adapter} · {cand.role}
                            </div>
                          </div>
                        </label>
                        <div className="flex items-center gap-1.5 shrink-0">
                          {cand.requires_approval && (
                            <span className="px-1.5 py-0.5 rounded bg-amber-500/15 border border-amber-500/40 text-[9px] font-medium text-amber-200 flex items-center gap-1">
                              <ShieldCheck className="w-3 h-3" />
                              Approval Guard
                            </span>
                          )}
                          <span
                            className={`px-2 py-0.5 rounded text-[10px] font-mono border ${
                              cand.detected
                                ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                                : "bg-[#12141A] border-white/[0.08] text-[#8C93A3]"
                            }`}
                          >
                            {cand.detected ? "Detected" : "Manual / Standby"}
                          </span>
                        </div>
                      </div>

                      {!cand.detected && cand.setup_hint && (
                        <div
                          data-testid={`onboarding-hint-${cand.id}`}
                          className="text-[11px] text-[#8C93A3] bg-[#12141A]/80 border border-white/[0.06] rounded-lg px-2.5 py-1.5 leading-snug"
                        >
                          {cand.setup_hint}
                        </div>
                      )}

                      {cand.selected && (
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 pt-1">
                          <div>
                            <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                              Endpoint
                            </label>
                            <input
                              type="text"
                              value={cand.endpoint ?? ""}
                              onChange={(e) =>
                                handleUpdateCandidate(cand.id, { endpoint: e.target.value })
                              }
                              className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] font-mono text-[#E6E8EC]"
                            />
                          </div>
                          <div>
                            <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                              Default Model (optional)
                            </label>
                            <input
                              type="text"
                              value={cand.default_model ?? ""}
                              onChange={(e) =>
                                handleUpdateCandidate(cand.id, {
                                  default_model: e.target.value || null,
                                })
                              }
                              placeholder="auto"
                              className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] font-mono text-[#E6E8EC]"
                            />
                          </div>
                          {cand.api_key_env !== undefined && (
                            <div className="sm:col-span-2">
                              <label className="block text-[10px] text-[#8C93A3] mb-0.5">
                                API Key Env Var (name only — secret never saved)
                              </label>
                              <input
                                type="text"
                                data-testid={`onboarding-env-input-${cand.id}`}
                                value={cand.api_key_env ?? ""}
                                onChange={(e) =>
                                  handleUpdateCandidate(cand.id, {
                                    api_key_env: e.target.value.trim() || null,
                                  })
                                }
                                placeholder="e.g. FAL_KEY"
                                className="w-full min-h-[40px] px-2.5 rounded-lg bg-[#12141A] border border-white/[0.08] text-[11px] font-mono text-[#E6E8EC]"
                              />
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              </section>
            </>
          ) : null}
        </div>

        {/* Footer */}
        {!appliedResult && (
          <div className="px-4 py-3 border-t border-white/[0.08] flex flex-col sm:flex-row sm:items-center sm:justify-between gap-2.5 shrink-0 bg-[#0B0C0F]/80">
            <span className="text-[11px] text-[#8C93A3]">
              Cloud providers require your explicit approval before spending credits.
            </span>
            <div className="flex items-center justify-end gap-2 shrink-0 w-full sm:w-auto flex-wrap">
              <button
                type="button"
                onClick={onClose}
                className="min-h-[40px] px-3 rounded-lg bg-[#181B22] border border-white/[0.08] text-xs text-[#E6E8EC] cursor-pointer"
              >
                Skip for Now
              </button>
              <button
                type="button"
                data-testid="onboarding-apply-btn"
                disabled={applying || loading || selectedCount === 0}
                onClick={() => void handleApply()}
                className="min-h-[40px] px-4 rounded-lg bg-[#E5484D] hover:bg-[#d63b40] disabled:opacity-40 text-white text-xs font-semibold flex items-center gap-1.5 cursor-pointer"
              >
                <Check className="w-3.5 h-3.5" />
                <span>{applying ? "Configuring..." : `Configure ${selectedCount} Engine(s)`}</span>
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
