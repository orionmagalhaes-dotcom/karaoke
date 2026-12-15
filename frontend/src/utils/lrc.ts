export interface LyricLine {
  time: number;
  text: string;
}

const LRC_RE = /\[(\d{1,2}):(\d{2}(?:\.\d{1,3})?)\]/g;

export function parseLrc(syncedLyrics?: string, plainLyrics?: string, totalDuration: number = 180): LyricLine[] {
  const lines: LyricLine[] = [];
  if (syncedLyrics && syncedLyrics.trim()) {
    for (const raw of syncedLyrics.split(/\r?\n/)) {
      const matches = [...raw.matchAll(LRC_RE)];
      if (matches.length === 0) continue;
      const text = raw.replace(LRC_RE, "").trim();
      if (!text) continue;
      for (const m of matches) {
        const min = parseInt(m[1], 10);
        const sec = parseFloat(m[2]);
        lines.push({ time: min * 60 + sec, text });
      }
    }
    lines.sort((a, b) => a.time - b.time);
    if (lines.length > 0) return lines;
  }

  if (plainLyrics && plainLyrics.trim()) {
    const rawLines = plainLyrics
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    const dur = Math.max(20, totalDuration || rawLines.length * 4);
    const step = (dur * 0.88) / Math.max(1, rawLines.length);
    return rawLines.map((text, idx) => ({
      time: Math.round((2 + idx * step) * 100) / 100,
      text,
    }));
  }

  return [];
}

export function getActiveLyricIndex(lines: LyricLine[], currentTime: number): number {
  let idx = -1;
  for (let i = 0; i < lines.length; i++) {
    if (lines[i].time <= currentTime + 0.15) {
      idx = i;
    } else {
      break;
    }
  }
  return idx;
}

export function formatTime(sec: number): string {
  const s = Math.max(0, Math.floor(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${rem.toString().padStart(2, "0")}`;
}
