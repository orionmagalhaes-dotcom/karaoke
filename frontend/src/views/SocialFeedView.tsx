import React, { useEffect, useState } from "react";
import { Heart, MessageCircle, Mic, Send, Share2, Trophy, Users } from "lucide-react";
import { api } from "../api";
import { ScorePill, UserAvatar } from "../components/ScoreBadges";
import type { LeaderboardEntry, Performance } from "../types";

export function SocialFeedView({
  onOpenProfile,
  onSingSong,
  onSharePerformance,
  requireAuth,
}: {
  onOpenProfile: (username: string) => void;
  onSingSong: (songId: number) => void;
  onSharePerformance: (perf: Performance) => void;
  requireAuth: () => boolean;
}) {
  const [tab, setTab] = useState<"feed" | "following" | "leaderboard">("feed");
  const [feed, setFeed] = useState<Performance[]>([]);
  const [leaders, setLeaders] = useState<LeaderboardEntry[]>([]);
  const [lbCategory, setLbCategory] = useState("overall");
  const [commentInputs, setCommentInputs] = useState<Record<number, string>>({});

  async function loadData() {
    try {
      if (tab === "leaderboard") {
        setLeaders(await api.getLeaderboard(lbCategory));
      } else {
        setFeed(await api.getFeed(tab === "following" ? "following" : "all"));
      }
    } catch {
      // ignore
    }
  }

  useEffect(() => {
    loadData();
  }, [tab, lbCategory]);

  async function handleLike(perfId: number) {
    if (!requireAuth()) return;
    const res = await api.toggleLike(perfId);
    setFeed((prev) =>
      prev.map((p) =>
        p.id === perfId ? { ...p, liked_by_me: res.liked, likes_count: res.likes_count } : p
      )
    );
  }

  async function handleComment(perfId: number, e: React.FormEvent) {
    e.preventDefault();
    if (!requireAuth()) return;
    const txt = (commentInputs[perfId] || "").trim();
    if (!txt) return;
    const c = await api.addComment(perfId, txt);
    setCommentInputs((prev) => ({ ...prev, [perfId]: "" }));
    setFeed((prev) =>
      prev.map((p) => (p.id === perfId ? { ...p, comments: [...(p.comments || []), c] } : p))
    );
  }

  return (
    <div className="space-y-6">
      <div className="glass-card rounded-3xl p-5 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl font-extrabold text-white flex items-center gap-2.5">
            <Users className="w-7 h-7 text-pink-500" />
            Comunidade & Ranking Karaokê
          </h1>
          <p className="text-sm text-slate-400">
            Ouça performances mixadas, confira as 5 notas da IA e desafie outros cantores.
          </p>
        </div>

        <div className="flex gap-1.5 bg-white/5 p-1 rounded-xl">
          {[
            { id: "feed", label: "Para Você" },
            { id: "following", label: "Seguindo" },
            { id: "leaderboard", label: "Ranking" },
          ].map((t) => (
            <button
              key={t.id}
              onClick={() => setTab(t.id as typeof tab)}
              className={`px-3.5 py-2 rounded-lg text-xs font-semibold transition ${
                tab === t.id ? "bg-pink-600 text-white" : "text-slate-300 hover:text-white"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>
      </div>

      {tab === "leaderboard" ? (
        <div className="glass-card rounded-3xl p-5 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-bold text-white flex items-center gap-2">
              <Trophy className="w-5 h-5 text-amber-400" /> Top Cantores
            </h2>
            <div className="flex flex-wrap gap-1.5">
              {[
                { id: "overall", label: "Nota Geral" },
                { id: "pitch", label: "Mais Afinados" },
                { id: "rhythm", label: "Mais Ritmados" },
                { id: "energy", label: "Mais Empolgados" },
                { id: "lyrics", label: "Melhor Dicção" },
              ].map((cat) => (
                <button
                  key={cat.id}
                  onClick={() => setLbCategory(cat.id)}
                  className={`px-3 py-1 rounded-full text-xs font-semibold ${
                    lbCategory === cat.id ? "bg-amber-500 text-black" : "bg-white/5 text-slate-300"
                  }`}
                >
                  {cat.label}
                </button>
              ))}
            </div>
          </div>

          <div className="space-y-2.5">
            {leaders.map((entry, idx) => (
              <div
                key={entry.id}
                onClick={() => onOpenProfile(entry.username)}
                className="p-3.5 rounded-2xl bg-white/5 hover:bg-white/10 border border-white/10 flex flex-wrap items-center justify-between gap-3 cursor-pointer transition"
              >
                <div className="flex items-center gap-3">
                  <span className="w-7 text-center font-black text-lg text-amber-400">#{idx + 1}</span>
                  <UserAvatar name={entry.display_name} color={entry.avatar_color} avatarUrl={entry.avatar_url} />
                  <div>
                    <div className="font-bold text-white">{entry.display_name}</div>
                    <div className="text-xs text-slate-400">
                      @{entry.username} · {entry.total_songs} músicas · {entry.xp} XP
                    </div>
                  </div>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  <ScorePill label="Geral" value={entry.avg_overall} colorClass="text-white border-pink-500/40 bg-pink-600/30" />
                  <ScorePill label="Afin." value={entry.avg_pitch} />
                  <ScorePill label="Ritm." value={entry.avg_rhythm} colorClass="text-cyan-300 border-cyan-500/30 bg-cyan-500/10" />
                  <ScorePill label="Empol." value={entry.avg_energy} colorClass="text-amber-300 border-amber-500/30 bg-amber-500/10" />
                  <ScorePill label="Letra" value={entry.avg_lyrics} colorClass="text-emerald-300 border-emerald-500/30 bg-emerald-500/10" />
                </div>
              </div>
            ))}
          </div>
        </div>
      ) : (
        <div className="space-y-4">
          {feed.length === 0 ? (
            <div className="glass-card rounded-2xl p-10 text-center text-slate-400 text-sm">
              Nenhuma performance encontrada neste filtro ainda.
            </div>
          ) : (
            feed.map((perf) => (
              <div key={perf.id} className="glass-card rounded-3xl p-5 space-y-4 border border-white/10">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div
                    onClick={() => perf.username && onOpenProfile(perf.username)}
                    className="flex items-center gap-3 cursor-pointer group"
                  >
                    <UserAvatar
                      name={perf.display_name || "Cantor"}
                      color={perf.avatar_color}
                      avatarUrl={perf.avatar_url}
                    />
                    <div>
                      <div className="font-bold text-white group-hover:text-pink-400 transition">
                        {perf.display_name} <span className="text-xs font-normal text-slate-400">@{perf.username}</span>
                      </div>
                      <div className="text-xs text-slate-400">
                        Cantou <strong className="text-slate-200">{perf.song_title}</strong> — {perf.song_artist}
                      </div>
                    </div>
                  </div>

                  <div className="px-3.5 py-1.5 rounded-2xl neon-gradient text-white font-black text-base shadow-lg">
                    Nota {perf.overall_score.toFixed(1)}
                  </div>
                </div>

                {/* All 4 Separate AI Scores visibly exposed */}
                <div className="flex flex-wrap gap-2">
                  <ScorePill label="Afinada" value={perf.pitch_score} />
                  <ScorePill label="Ritmada" value={perf.rhythm_score} colorClass="text-cyan-300 border-cyan-500/30 bg-cyan-500/10" />
                  <ScorePill label="Empolgação" value={perf.energy_score} colorClass="text-amber-300 border-amber-500/30 bg-amber-500/10" />
                  <ScorePill label="Letra" value={perf.lyrics_score} colorClass="text-emerald-300 border-emerald-500/30 bg-emerald-500/10" />
                </div>

                {perf.media_url && <audio controls src={perf.media_url} className="w-full h-10" />}

                <div className="flex flex-wrap items-center justify-between gap-3 pt-1 border-t border-white/10">
                  <div className="flex items-center gap-3">
                    <button
                      onClick={() => handleLike(perf.id)}
                      className={`px-3 py-1.5 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition ${
                        perf.liked_by_me ? "bg-pink-500/20 text-pink-300" : "bg-white/5 text-slate-300 hover:bg-white/10"
                      }`}
                    >
                      <Heart className={`w-4 h-4 ${perf.liked_by_me ? "fill-pink-500 text-pink-500" : ""}`} />
                      {perf.likes_count ?? 0}
                    </button>
                    <span className="text-xs text-slate-400 flex items-center gap-1">
                      <MessageCircle className="w-4 h-4" /> {perf.comments?.length ?? 0}
                    </span>
                    <button
                      onClick={() => onSharePerformance(perf)}
                      className="text-xs text-slate-300 hover:text-cyan-300 flex items-center gap-1 px-2.5 py-1.5 rounded-xl bg-white/5"
                    >
                      <Share2 className="w-3.5 h-3.5" /> Enviar DM
                    </button>
                  </div>

                  <button
                    onClick={() => onSingSong(perf.song_id)}
                    className="px-3.5 py-1.5 rounded-xl bg-white/10 hover:bg-pink-600 text-white text-xs font-semibold flex items-center gap-1.5 transition"
                  >
                    <Mic className="w-3.5 h-3.5" /> Cantar também
                  </button>
                </div>

                {/* Comments */}
                {perf.comments && perf.comments.length > 0 && (
                  <div className="space-y-1.5 bg-black/30 p-3 rounded-2xl">
                    {perf.comments.map((c) => (
                      <div key={c.id} className="text-xs text-slate-300">
                        <button
                          onClick={() => onOpenProfile(c.username)}
                          className="font-bold text-white hover:text-pink-400 mr-1.5"
                        >
                          {c.display_name}:
                        </button>
                        <span>{c.content}</span>
                      </div>
                    ))}
                  </div>
                )}

                <form onSubmit={(e) => handleComment(perf.id, e)} className="flex gap-2">
                  <input
                    value={commentInputs[perf.id] || ""}
                    onChange={(e) => setCommentInputs((prev) => ({ ...prev, [perf.id]: e.target.value }))}
                    placeholder="Escreva um elogio ou desafio..."
                    className="flex-1 px-3.5 py-2 rounded-xl bg-black/40 border border-white/10 text-xs text-white outline-none focus:border-pink-500"
                  />
                  <button
                    type="submit"
                    className="px-3.5 py-2 rounded-xl bg-pink-600 hover:bg-pink-500 text-white text-xs font-bold flex items-center gap-1"
                  >
                    <Send className="w-3.5 h-3.5" />
                  </button>
                </form>
              </div>
            ))
          )}
        </div>
      )}
    </div>
  );
}
