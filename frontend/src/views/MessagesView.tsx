import React, { useEffect, useRef, useState } from "react";
import { Award, MessageSquare, Send } from "lucide-react";
import { api } from "../api";
import { UserAvatar } from "../components/ScoreBadges";
import type { ConversationPreview, DirectMessage, Performance, User } from "../types";

export function MessagesView({
  currentUser,
  initialPeer,
  sharePerf,
  onClearSharePerf,
  incomingSignal,
  onMessagesRead,
}: {
  currentUser: User | null;
  initialPeer: User | null;
  sharePerf: Performance | null;
  onClearSharePerf: () => void;
  incomingSignal: number;
  onMessagesRead: () => void;
}) {
  const [convs, setConvs] = useState<ConversationPreview[]>([]);
  const [selectedUser, setSelectedUser] = useState<User | null>(initialPeer);
  const [messages, setMessages] = useState<DirectMessage[]>([]);
  const [text, setText] = useState("");
  const endRef = useRef<HTMLDivElement | null>(null);

  async function loadConversations() {
    if (!currentUser) return;
    try {
      const list = await api.getConversations();
      setConvs(list);
      if (!selectedUser && list.length > 0) {
        setSelectedUser(initialPeer || list[0].user);
      }
    } catch {
      // ignore
    }
  }

  async function loadThread(otherId: number) {
    try {
      const msgs = await api.getMessages(otherId);
      setMessages(msgs);
      onMessagesRead();
      setConvs((prev) =>
        prev.map((c) => (c.user.id === otherId ? { ...c, unread_count: 0 } : c))
      );
      setTimeout(() => endRef.current?.scrollIntoView({ behavior: "smooth" }), 50);
    } catch {
      // ignore
    }
  }

  useEffect(() => {
    if (initialPeer) setSelectedUser(initialPeer);
  }, [initialPeer]);

  useEffect(() => {
    loadConversations();
  }, [currentUser?.id, incomingSignal]);

  useEffect(() => {
    if (selectedUser && currentUser) {
      loadThread(selectedUser.id);
    }
  }, [selectedUser?.id, incomingSignal]);

  async function handleSend(e: React.FormEvent) {
    e.preventDefault();
    if (!selectedUser || !text.trim()) return;
    const sent = await api.sendMessage(selectedUser.id, text.trim(), sharePerf?.id ?? null);
    setMessages((prev) => [...prev, sent]);
    setText("");
    onClearSharePerf();
    loadConversations();
    setTimeout(() => endRef.current?.scrollIntoView({ behavior: "smooth" }), 50);
  }

  if (!currentUser) {
    return (
      <div className="glass-card rounded-3xl p-10 text-center text-slate-400">
        Faça login para enviar e receber mensagens diretas com outros cantores.
      </div>
    );
  }

  return (
    <div className="glass-card rounded-3xl overflow-hidden grid grid-cols-1 md:grid-cols-3 min-h-[540px] border border-white/10">
      {/* Conversations list */}
      <div className="border-b md:border-b-0 md:border-r border-white/10 p-3 space-y-1.5 bg-black/20">
        <div className="px-2 py-2 text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-2">
          <MessageSquare className="w-4 h-4 text-cyan-400" /> Conversas
        </div>
        {convs.map((c) => (
          <button
            key={c.user.id}
            onClick={() => setSelectedUser(c.user)}
            className={`w-full p-2.5 rounded-2xl flex items-center gap-3 text-left transition ${
              selectedUser?.id === c.user.id ? "bg-pink-600/20 border border-pink-500/30" : "hover:bg-white/5"
            }`}
          >
            <UserAvatar name={c.user.display_name} color={c.user.avatar_color} size="sm" />
            <div className="min-w-0 flex-1">
              <div className="flex justify-between items-center">
                <span className="font-semibold text-sm text-white truncate">{c.user.display_name}</span>
                {c.unread_count > 0 && (
                  <span className="px-1.5 py-0.5 rounded-full bg-pink-600 text-[10px] font-bold text-white">
                    {c.unread_count}
                  </span>
                )}
              </div>
              <div className="text-xs text-slate-400 truncate">
                {c.last_message || `@${c.user.username}`}
              </div>
            </div>
          </button>
        ))}
      </div>

      {/* Chat thread */}
      <div className="md:col-span-2 flex flex-col">
        {selectedUser ? (
          <>
            <div className="p-4 border-b border-white/10 flex items-center gap-3 bg-black/20">
              <UserAvatar name={selectedUser.display_name} color={selectedUser.avatar_color} size="sm" />
              <div>
                <div className="font-bold text-white text-sm">{selectedUser.display_name}</div>
                <div className="text-xs text-slate-400">@{selectedUser.username}</div>
              </div>
            </div>

            <div className="flex-1 p-4 space-y-3 overflow-y-auto max-h-[400px]">
              {messages.map((m) => {
                const mine = m.sender_id === currentUser.id;
                return (
                  <div key={m.id} className={`flex flex-col ${mine ? "items-end" : "items-start"}`}>
                    <div
                      className={`max-w-[82%] rounded-2xl px-4 py-2.5 text-sm ${
                        mine
                          ? "bg-pink-600 text-white rounded-br-sm"
                          : "bg-white/10 text-slate-100 rounded-bl-sm"
                      }`}
                    >
                      <p>{m.content}</p>
                      {m.performance_id && m.song_title && (
                        <div className="mt-2 p-2.5 rounded-xl bg-black/30 border border-white/15 text-xs space-y-1">
                          <div className="font-bold flex items-center gap-1 text-amber-300">
                            <Award className="w-3.5 h-3.5" /> {m.song_title} — Nota {m.overall_score?.toFixed(1)}
                          </div>
                          <div className="text-[11px] text-slate-300">
                            Afinada {m.pitch_score?.toFixed(1)} · Ritmada {m.rhythm_score?.toFixed(1)} · Empolgação{" "}
                            {m.energy_score?.toFixed(1)} · Letra {m.lyrics_score?.toFixed(1)}
                          </div>
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
              <div ref={endRef} />
            </div>

            {sharePerf && (
              <div className="mx-4 mb-2 p-2.5 rounded-xl bg-cyan-500/15 border border-cyan-500/30 flex items-center justify-between text-xs text-cyan-200">
                <span>
                  Anexando resultado: <strong>{sharePerf.song_title}</strong> (Nota {sharePerf.overall_score.toFixed(1)})
                </span>
                <button onClick={onClearSharePerf} className="text-slate-300 hover:text-white ml-2">
                  Remover
                </button>
              </div>
            )}

            <form onSubmit={handleSend} className="p-3 border-t border-white/10 flex gap-2">
              <input
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder={`Mensagem para ${selectedUser.display_name}...`}
                className="flex-1 px-4 py-2.5 rounded-xl bg-black/40 border border-white/10 text-sm text-white outline-none focus:border-pink-500"
              />
              <button
                type="submit"
                className="px-4 py-2.5 rounded-xl neon-gradient text-white font-bold text-sm flex items-center gap-1.5"
              >
                <Send className="w-4 h-4" /> Enviar
              </button>
            </form>
          </>
        ) : (
          <div className="flex-1 flex items-center justify-center text-slate-400 text-sm">
            Selecione uma conversa ao lado.
          </div>
        )}
      </div>
    </div>
  );
}
