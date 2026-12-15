import React, { useEffect, useState } from "react";
import { Mic2, Server, Sparkles, X } from "lucide-react";
import { api, getBackendBase, getBackendMode, setBackendBase, setStoredToken } from "../api";
import type { User } from "../types";

const COLORS = ["#ec4899", "#8b5cf6", "#06b6d4", "#10b981", "#f59e0b", "#ef4444"];

export function AuthModal({
  open,
  onClose,
  onAuthenticated,
  demoUsers,
}: {
  open: boolean;
  onClose: () => void;
  onAuthenticated: (user: User, token: string) => void;
  demoUsers: User[];
}) {
  const [mode, setMode] = useState<"login" | "register">("login");
  const [username, setUsername] = useState("");
  const [displayName, setDisplayName] = useState("");
  const [password, setPassword] = useState("");
  const [bio, setBio] = useState("");
  const [color, setColor] = useState(COLORS[0]);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const [serverOpen, setServerOpen] = useState(false);
  const [serverUrl, setServerUrl] = useState(() => getBackendBase());
  const [connected, setConnected] = useState<boolean | null>(null);

  useEffect(() => {
    getBackendMode()
      .then((m) => {
        const isPython = m === "local-python";
        setConnected(isPython);
        if (!isPython) setServerOpen(true);
      })
      .catch(() => setConnected(false));
  }, []);

  if (!open) return null;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const res =
        mode === "login"
          ? await api.login(username, password)
          : await api.register({
              username,
              display_name: displayName || username,
              password,
              bio,
              avatar_color: color,
            });
      setStoredToken(res.token);
      onAuthenticated(res.user, res.token);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erro ao autenticar.");
    } finally {
      setLoading(false);
    }
  }

  async function handleDemoSwitch(uname: string) {
    setError("");
    setLoading(true);
    try {
      const res = await api.quickSwitchUser(uname);
      setStoredToken(res.token);
      onAuthenticated(res.user, res.token);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Erro ao trocar perfil.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="glass-card w-full max-w-md rounded-3xl p-6 relative shadow-2xl border border-white/15">
        <button
          onClick={onClose}
          className="absolute top-4 right-4 text-slate-400 hover:text-white p-1"
          aria-label="Fechar"
        >
          <X className="w-5 h-5" />
        </button>

        <div className="flex items-center gap-3 mb-5">
          <div className="w-11 h-11 rounded-2xl neon-gradient flex items-center justify-center">
            <Mic2 className="w-6 h-6 text-white" />
          </div>
          <div>
            <h2 className="text-lg font-bold text-white">Conta VozAtiva Karaokê</h2>
            <p className="text-xs text-slate-400">Salve suas notas, evolua na IA e interaja na rede social</p>
          </div>
        </div>

        <div className="mb-5 p-3 rounded-2xl bg-white/5 border border-white/10">
          <button
            type="button"
            onClick={() => setServerOpen((o) => !o)}
            className="w-full text-xs font-semibold text-cyan-300 flex items-center gap-1.5"
          >
            <Server className="w-3.5 h-3.5" />
            Servidor: {connected === null ? "verificando..." : connected ? "IA neural MDX ativa" : "modo básico (sem IA neural)"}
          </button>
          {serverOpen && (
            <div className="mt-2.5 space-y-2">
              <p className="text-[11px] text-slate-400 leading-relaxed">
                Cole o endereço do seu servidor (túnel do PC) para ativar a separação neural de voz.
                Deixe vazio para usar apenas o modo básico do navegador.
              </p>
              <input
                value={serverUrl}
                onChange={(e) => setServerUrl(e.target.value)}
                placeholder="https://exemplo.trycloudflare.com"
                className="w-full px-3.5 py-2.5 rounded-xl bg-black/40 border border-white/10 text-xs text-white focus:border-cyan-500 outline-none"
              />
              <div className="flex gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setBackendBase(serverUrl);
                    window.location.reload();
                  }}
                  className="flex-1 py-2 rounded-xl bg-cyan-600 text-white text-xs font-bold hover:opacity-95 transition"
                >
                  Salvar e reconectar
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setServerUrl("");
                    setBackendBase(null);
                    window.location.reload();
                  }}
                  className="px-3 py-2 rounded-xl bg-white/10 text-slate-200 text-xs font-semibold hover:bg-white/20 transition"
                >
                  Limpar
                </button>
              </div>
            </div>
          )}
        </div>

        {demoUsers.length > 0 && (
          <div className="mb-5 p-3 rounded-2xl bg-white/5 border border-white/10">
            <div className="text-xs font-semibold text-pink-300 flex items-center gap-1.5 mb-2">
              <Sparkles className="w-3.5 h-3.5" /> Troca rápida para testes locais (1 clique):
            </div>
            <div className="flex flex-wrap gap-1.5">
              {demoUsers.slice(0, 6).map((u) => (
                <button
                  key={u.id}
                  type="button"
                  disabled={loading}
                  onClick={() => handleDemoSwitch(u.username)}
                  className="px-2.5 py-1 rounded-full text-xs font-medium bg-white/10 hover:bg-pink-500/30 border border-white/10 text-slate-100 transition flex items-center gap-1.5"
                >
                  <span className="w-2 h-2 rounded-full" style={{ backgroundColor: u.avatar_color }} />
                  @{u.username}
                </button>
              ))}
            </div>
          </div>
        )}

        <div className="flex gap-2 mb-4 bg-white/5 p-1 rounded-xl">
          <button
            type="button"
            onClick={() => setMode("login")}
            className={`flex-1 py-2 text-xs font-semibold rounded-lg transition ${
              mode === "login" ? "bg-pink-600 text-white" : "text-slate-400 hover:text-white"
            }`}
          >
            Entrar
          </button>
          <button
            type="button"
            onClick={() => setMode("register")}
            className={`flex-1 py-2 text-xs font-semibold rounded-lg transition ${
              mode === "register" ? "bg-pink-600 text-white" : "text-slate-400 hover:text-white"
            }`}
          >
            Criar Perfil
          </button>
        </div>

        <form onSubmit={handleSubmit} className="space-y-3">
          <div>
            <label className="text-xs text-slate-400 block mb-1">Usuário (@)</label>
            <input
              required
              value={username}
              onChange={(e) => setUsername(e.target.value)}
              placeholder="ex: seu_nome"
              className="w-full px-3.5 py-2.5 rounded-xl bg-black/40 border border-white/10 text-sm text-white focus:border-pink-500 outline-none"
            />
          </div>

          {mode === "register" && (
            <>
              <div>
                <label className="text-xs text-slate-400 block mb-1">Nome artístico</label>
                <input
                  required
                  value={displayName}
                  onChange={(e) => setDisplayName(e.target.value)}
                  placeholder="Como quer aparecer no ranking"
                  className="w-full px-3.5 py-2.5 rounded-xl bg-black/40 border border-white/10 text-sm text-white focus:border-pink-500 outline-none"
                />
              </div>
              <div>
                <label className="text-xs text-slate-400 block mb-1">Bio musical</label>
                <input
                  value={bio}
                  onChange={(e) => setBio(e.target.value)}
                  placeholder="Ex: Fã de MPB e rock nacional"
                  className="w-full px-3.5 py-2.5 rounded-xl bg-black/40 border border-white/10 text-sm text-white focus:border-pink-500 outline-none"
                />
              </div>
              <div>
                <label className="text-xs text-slate-400 block mb-1">Cor do avatar</label>
                <div className="flex gap-2">
                  {COLORS.map((c) => (
                    <button
                      key={c}
                      type="button"
                      onClick={() => setColor(c)}
                      style={{ backgroundColor: c }}
                      className={`w-7 h-7 rounded-full border-2 ${
                        color === c ? "border-white scale-110" : "border-transparent opacity-70"
                      }`}
                    />
                  ))}
                </div>
              </div>
            </>
          )}

          <div>
            <label className="text-xs text-slate-400 block mb-1">Senha</label>
            <input
              required
              type="password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••"
              className="w-full px-3.5 py-2.5 rounded-xl bg-black/40 border border-white/10 text-sm text-white focus:border-pink-500 outline-none"
            />
          </div>

          {error && <div className="text-xs text-rose-400 bg-rose-500/10 border border-rose-500/30 p-2.5 rounded-xl">{error}</div>}

          <button
            type="submit"
            disabled={loading}
            className="w-full py-3 rounded-xl neon-gradient text-white font-bold text-sm hover:opacity-95 disabled:opacity-50 transition"
          >
            {loading ? "Carregando..." : mode === "login" ? "Entrar no Palco" : "Criar Conta e Cantar"}
          </button>
        </form>
      </div>
    </div>
  );
}
