# VozAtiva AI Karaokê (Site / App / PWA Completo)

Aplicativo web completo e instalável (PWA) rodando localmente no seu computador como servidor e armazenador de dados (`storage/`).

## Recursos Implementados
1. **Catálogo Universal com Letras Sincronizadas**: Busca milhões de músicas (LRCLIB + iTunes + importação de MP3/YouTube + transcrição automática Whisper caso não tenha letra).
2. **Remoção Neural de Voz (UVR MDX-Net ONNX)**: Separa `instrumental.mp3` limpo e `vocals.mp3` guia em CPU usando `UVR_MDXNET_KARA_2.onnx`.
3. **Palco em Tempo Real (Pitch Highway)**: Gráfico de afinação em tempo real comparando a voz do microfone com a melodia original + letras sincronizadas + controle do volume do guia vocal (`0%` por padrão = 100% instrumental).
4. **Avaliação por Inteligência Artificial (5 Notas + Evolução)**:
   - **Nota Geral (0–10)** + notas separadas para **Afinada**, **Ritmada**, **Empolgação** e **Letra/Dicção** (*se está falando o que está escrito*, via `faster-whisper`).
   - Modelo **Scikit-Learn** (`GradientBoostingRegressor` multi-saída) com feedback e retreinamento contínuo + dicas personalizadas e Treinador de Afinação ao Vivo.
5. **Rede Social & Mensagens em Tempo Real**: Perfis editáveis, seguidores, feed público com player da gravação mixada, curtidas, comentários, ranking por categoria e chat direto via WebSocket.

## Como Iniciar
- Dê um duplo clique em `iniciar_karaoke.bat` ou execute no terminal:
  ```powershell
  python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
  ```
- Abra `http://localhost:8000` (e clique em **Instalar App (PWA)** para instalar no Windows ou celular na mesma rede Wi-Fi).
