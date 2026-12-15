import React, { useEffect, useState } from "react";
import { Edit3, MessageSquare, Mic, Save, UserCheck, UserPlus } from "lucide-react";
import { api } from "../api";
import { ScorePill, UserAvatar } from "../components/ScoreBadges";
import type { User, UserProfileResponse } from "../types";

export function ProfileView({
  username,
  currentUser,
  onProfileUpdated,
  onMessageUser,
  onSingSong,
  requireAuth,
}: {
  username: string;
  currentUser: User | null;
  onProfileUpdated: (u: User) => void;
  onMessageUser: (u: User) => void;
  onSingSong: (songId: number) => void;
  requireAuth: () => boolean;
}) {
  const [profile, setProfile] = useState<UserProfileResponse | null>(null);
  const [editing, setEditing] = useState(false);
  const [editName, setEditName] = useState("");
  const [editBio, setEditBio] = useState("");

  async function loadProfile() {
    try {
      const res = await api.getUserProfile(username);
      setProfile(res);
      setEditName(res.user.display_name);
      setEditBio(res.user.bio);
    } catch {
      // ignore
    }
  }

  useEffect(() => {
    loadProfile();
  }, [username]);

  if (!profile) {
    return <div className="glass-card rounded-3xl p-8 text-center text-slate-400">Carregando perfil...</div>;
  }

  const isMe = currentUser?.id === profile.user.id;

  async function handleFollow() {
    if (!requireAuth() || !profile) return;
    const res = await api.toggleFollow(profile.user.id);
    setProfile({
      ...profile,
      is_following: res.following,
      followers_count: res.followers_count,
    });
  }

  async function handleSaveEdit(e: React.FormEvent) {
    e.preventDefault();
    const updated = await api.updateProfile({ display_name: editName, bio: editBio });
    onProfileUpdated(updated);
    setEditing(false);
    loadProfile();
  }

  return (
    <div className="space-y-6">
      <div className="glass-card rounded-3xl p-6 border border-white/10">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-5">
          <div className="flex items-center gap-4">
            <UserAvatar
              name={profile.user.display_name}
              color={profile.user.avatar_color}
              avatarUrl={profile.user.avatar_url}
              size="xl"
            />
            <div>
              <h1 className="text-2xl font-extrabold text-white">{profile.user.display_name}</h1>
              <div className="text-sm text-pink-400 font-medium">@{profile.user.username} · {profile.user.xp} XP</div>
              <p className="text-sm text-slate-300 mt-1.5 max-w-xl">{profile.user.bio || "Sem bio musical ainda."}</p>
              <div className="flex gap-4 mt-2.5 text-xs text-slate-400">
                <span><strong className="text-white">{profile.followers_count}</strong> seguidores</span>
                <span><strong className="text-white">{profile.following_count}</strong> seguindo</span>
                <span><strong className="text-white">{profile.stats.total_performances}</strong> performances</span>
              </div>
            </div>
          </div>

          <div className="flex flex-wrap gap-2">
            {isMe ? (
              <button
                onClick={() => setEditing(!editing)}
                className="px-4 py-2 rounded-xl bg-white/10 hover:bg-white/15 text-xs font-semibold text-white flex items-center gap-1.5"
              >
                <Edit3 className="w-4 h-4" /> Editar Perfil
              </button>
            ) : (
              <>
                <button
                  onClick={handleFollow}
                  className={`px-4 py-2 rounded-xl text-xs font-bold flex items-center gap-1.5 ${
                    profile.is_following ? "bg-white/10 text-white" : "neon-gradient text-white"
                  }`}
                >
                  {profile.is_following ? <UserCheck className="w-4 h-4" /> : <UserPlus className="w-4 h-4" />}
                  {profile.is_following ? "Seguindo" : "Seguir"}
                </button>
                <button
                  onClick={() => onMessageUser(profile.user)}
                  className="px-4 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-bold flex items-center gap-1.5"
                >
                  <MessageSquare className="w-4 h-4" /> Enviar Mensagem
                </button>
              </>
            )}
          </div>
        </div>

        {editing && (
          <form onSubmit={handleSaveEdit} className="mt-5 pt-4 border-t border-white/10 grid grid-cols-1 md:grid-cols-2 gap-3">
            <input
              value={editName}
              onChange={(e) => setEditName(e.target.value)}
              placeholder="Nome artístico"
              className="px-3.5 py-2 rounded-xl bg-black/40 border border-white/10 text-sm text-white"
            />
            <input
              value={editBio}
              onChange={(e) => setEditBio(e.target.value)}
              placeholder="Sua bio musical"
              className="px-3.5 py-2 rounded-xl bg-black/40 border border-white/10 text-sm text-white"
            />
            <button
              type="submit"
              className="md:col-span-2 w-fit px-5 py-2 rounded-xl bg-pink-600 text-white text-xs font-bold flex items-center gap-1.5"
            >
              <Save className="w-4 h-4" /> Salvar Alterações
            </button>
          </form>
        )}

        {/* Career 5-Score Showcase */}
        <div className="grid grid-cols-2 sm:grid-cols-6 gap-2.5 mt-6">
          {[
            { label: "Média Geral", val: profile.stats.avg_overall, cls: "text-white" },
            { label: "Recorde", val: profile.stats.best_score, cls: "text-amber-300" },
            { label: "Afinada", val: profile.stats.avg_pitch, cls: "text-pink-400" },
            { label: "Ritmada", val: profile.stats.avg_rhythm, cls: "text-cyan-400" },
            { label: "Empolgação", val: profile.stats.avg_energy, cls: "text-amber-400" },
            { label: "Letra", val: profile.stats.avg_lyrics, cls: "text-emerald-400" },
          ].map((s) => (
            <div key={s.label} className="p-3 rounded-2xl bg-white/5 border border-white/10 text-center">
              <div className="text-[11px] text-slate-400">{s.label}</div>
              <div className={`text-xl font-black ${s.cls}`}>{s.val.toFixed(1)}</div>
            </div>
          ))}
        </div>
      </div>

      {/* User's Performances Showcase */}
      <div className="space-y-3">
        <h2 className="text-lg font-bold text-white">Notas & Gravações à Mostra</h2>
        {profile.performances.length === 0 ? (
          <div className="glass-card rounded-2xl p-8 text-center text-slate-400 text-sm">
            Nenhuma performance registrada ainda.
          </div>
        ) : (
          profile.performances.map((p) => (
            <div key={p.id} className="glass-card rounded-2xl p-4 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="font-bold text-white">{p.song_title}</div>
                  <div className="text-xs text-slate-400">{p.song_artist}</div>
                </div>
                <div className="flex items-center gap-2">
                  <span className="px-3 py-1 rounded-xl neon-gradient text-white font-black text-sm">
                    Nota {p.overall_score.toFixed(1)}
                  </span>
                  <button
                    onClick={() => onSingSong(p.song_id)}
                    className="px-3 py-1.5 rounded-xl bg-white/10 hover:bg-pink-600 text-white text-xs font-semibold flex items-center gap-1"
                  >
                    <Mic className="w-3.5 h-3.5" /> Cantar
                  </button>
                </div>
              </div>
              <div className="flex flex-wrap gap-1.5">
                <ScorePill label="Afinada" value={p.pitch_score} />
                <ScorePill label="Ritmada" value={p.rhythm_score} colorClass="text-cyan-300 border-cyan-500/30 bg-cyan-500/10" />
                <ScorePill label="Empolgação" value={p.energy_score} colorClass="text-amber-300 border-amber-500/30 bg-amber-500/10" />
                <ScorePill label="Letra" value={p.lyrics_score} colorClass="text-emerald-300 border-emerald-500/30 bg-emerald-500/10" />
              </div>
              {p.media_url && <audio controls src={p.media_url} className="w-full h-9" />}
            </div>
          ))
        )}
      </div>
    </div>
  );
}
