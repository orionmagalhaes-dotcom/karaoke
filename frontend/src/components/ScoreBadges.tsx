import React from "react";

export function UserAvatar({
  name,
  color = "#ec4899",
  avatarUrl,
  size = "md",
}: {
  name: string;
  color?: string;
  avatarUrl?: string;
  size?: "sm" | "md" | "lg" | "xl";
}) {
  const sizes = {
    sm: "w-8 h-8 text-xs",
    md: "w-10 h-10 text-sm",
    lg: "w-14 h-14 text-lg",
    xl: "w-20 h-20 text-2xl",
  };
  const initials = (name || "?")
    .split(" ")
    .slice(0, 2)
    .map((p) => p[0]?.toUpperCase() || "")
    .join("");

  if (avatarUrl) {
    return (
      <img
        src={avatarUrl}
        alt={name}
        className={`${sizes[size]} rounded-full object-cover border border-white/20 shrink-0`}
      />
    );
  }
  return (
    <div
      style={{ backgroundColor: color || "#ec4899" }}
      className={`${sizes[size]} rounded-full flex items-center justify-center font-bold text-white shadow-lg border border-white/20 shrink-0`}
    >
      {initials}
    </div>
  );
}

export function ScorePill({
  label,
  value,
  colorClass = "text-pink-400 border-pink-500/30 bg-pink-500/10",
}: {
  label: string;
  value: number;
  colorClass?: string;
}) {
  return (
    <div className={`px-2.5 py-1 rounded-lg border text-xs flex items-center gap-1.5 ${colorClass}`}>
      <span className="opacity-80">{label}</span>
      <span className="font-bold">{value.toFixed(1)}</span>
    </div>
  );
}

export function RadialGauge({
  label,
  sublabel,
  score,
  strokeColor,
}: {
  label: string;
  sublabel: string;
  score: number;
  strokeColor: string;
}) {
  const pct = Math.max(0, Math.min(100, (score / 10) * 100));
  const r = 34;
  const circ = 2 * Math.PI * r;
  const dash = circ - (pct / 100) * circ;

  return (
    <div className="glass-card rounded-2xl p-4 flex flex-col items-center text-center">
      <div className="relative w-20 h-20 flex items-center justify-center">
        <svg className="w-20 h-20 -rotate-90" viewBox="0 0 80 80">
          <circle cx="40" cy="40" r={r} fill="none" stroke="rgba(255,255,255,0.08)" strokeWidth="7" />
          <circle
            cx="40"
            cy="40"
            r={r}
            fill="none"
            stroke={strokeColor}
            strokeWidth="7"
            strokeLinecap="round"
            strokeDasharray={circ}
            strokeDashoffset={dash}
            className="transition-all duration-700"
          />
        </svg>
        <span className="absolute text-lg font-extrabold text-white">{score.toFixed(1)}</span>
      </div>
      <div className="mt-2 font-semibold text-sm text-white">{label}</div>
      <div className="text-[11px] text-slate-400">{sublabel}</div>
    </div>
  );
}
