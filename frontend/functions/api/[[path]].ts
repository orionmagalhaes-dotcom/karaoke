// Cloudflare Pages Edge Function proxying Deezer search, fresh preview URLs, and CORS-safe audio streams.

interface PagesContext {
  request: Request;
}

const CORS_HEADERS: Record<string, string> = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, OPTIONS",
  "Access-Control-Allow-Headers": "Range, Content-Type",
};

function jsonResponse(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...CORS_HEADERS,
    },
  });
}

function isAllowedAudioHost(hostname: string): boolean {
  const h = hostname.toLowerCase();
  return (
    h.endsWith(".dzcdn.net") ||
    h === "dzcdn.net" ||
    h.endsWith(".apple.com") ||
    h.endsWith(".mzstatic.com")
  );
}

export async function onRequest(context: PagesContext): Promise<Response> {
  const { request } = context;
  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: CORS_HEADERS });
  }

  const url = new URL(request.url);
  const path = url.pathname;

  if (path === "/api/edge/health") {
    return jsonResponse({ status: "ok", mode: "cloudflare-edge" });
  }

  if (path === "/api/edge/deezer-search") {
    const q = (url.searchParams.get("q") || "").trim();
    if (!q) return jsonResponse({ data: [] });
    const resp = await fetch(
      `https://api.deezer.com/search?q=${encodeURIComponent(q)}&limit=25`,
      { headers: { "User-Agent": "VozAtivaKaraokePWA/1.0" } }
    );
    const body = await resp.text();
    return new Response(body, {
      status: resp.status,
      headers: { "Content-Type": "application/json; charset=utf-8", ...CORS_HEADERS },
    });
  }

  if (path === "/api/edge/deezer-track") {
    const q = (url.searchParams.get("q") || "").trim();
    if (!q) return jsonResponse({ preview_url: "" }, 400);
    const resp = await fetch(
      `https://api.deezer.com/search?q=${encodeURIComponent(q)}&limit=5`,
      { headers: { "User-Agent": "VozAtivaKaraokePWA/1.0" } }
    );
    if (!resp.ok) return jsonResponse({ preview_url: "" }, resp.status);
    const json = (await resp.json()) as { data?: Array<{ id?: number; preview?: string; duration?: number; album?: { cover_big?: string } }> };
    const track = (json.data || []).find((t) => Boolean(t.preview)) || json.data?.[0];
    return jsonResponse({
      deezer_id: track?.id || null,
      preview_url: track?.preview || "",
      duration_sec: track?.duration || 0,
      cover_url: track?.album?.cover_big || "",
    });
  }

  if (path === "/api/edge/audio-proxy") {
    const target = url.searchParams.get("url") || "";
    let parsed: URL;
    try {
      parsed = new URL(target);
    } catch {
      return jsonResponse({ error: "URL inválida" }, 400);
    }
    if (!isAllowedAudioHost(parsed.hostname)) {
      return jsonResponse({ error: "Host não permitido" }, 403);
    }
    const headers: Record<string, string> = { "User-Agent": "VozAtivaKaraokePWA/1.0" };
    const range = request.headers.get("Range");
    if (range) headers["Range"] = range;

    const upstream = await fetch(parsed.toString(), { headers });
    const outHeaders = new Headers(CORS_HEADERS);
    outHeaders.set("Content-Type", upstream.headers.get("Content-Type") || "audio/mpeg");
    const contentLength = upstream.headers.get("Content-Length");
    if (contentLength) outHeaders.set("Content-Length", contentLength);
    const contentRange = upstream.headers.get("Content-Range");
    if (contentRange) outHeaders.set("Content-Range", contentRange);
    outHeaders.set("Accept-Ranges", "bytes");

    return new Response(upstream.body, {
      status: upstream.status,
      headers: outHeaders,
    });
  }

  return jsonResponse({ error: "Edge endpoint não encontrado" }, 404);
}
