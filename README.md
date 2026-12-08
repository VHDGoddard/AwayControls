# Hand Mouse 🖐️🖱️

Controle o mouse à distância com a mão, usando a webcam (MediaPipe + OpenCV + pynput + Qt).
Funciona com vários monitores e tem um cursor próprio, em círculo e animado.

| Gesto | Ação |
|---|---|
| Mão do braço direito **em postura de controle** (estendida para a tela) | Libera a ativação. Mão no colo, no bolso ou relaxada é ignorada |
| **PRONTO**: tipo um joinha, com os dedos curvados e o polegar perto do indicador **sem encostar**, segurado ~0,5 s | Ativa: o cursor-círculo aparece no centro da tela |
| Mantendo o **PRONTO**, mover a mão | Move o cursor (atravessa todos os monitores) |
| **Polegar + indicador** se encostando | Clique esquerdo (segurar = arrastar) |
| **Polegar + dedo médio** se encostando | Clique direito |
| **Punho fechado** + mover a mão | **Agarra a página e arrasta** (rolar), como no celular |
| **"V"** (sinal de paz) segurado ~0,4 s | Liga/desliga a **lupa** |
| **🤙 Telefone** (polegar + mindinho) **segurado** | **Grava a voz**; ao soltar, transcreve e **digita** no campo em foco |
| Abrir a mão | O cursor para (como levantar o mouse da mesa) |
| Ficar ~2 s sem o PRONTO, deixar a mão em repouso por ~1 s ou tirá-la da câmera | Desativa (o próximo PRONTO recentraliza) |

> **Primeira vez? Calibre!** `python hand_mouse.py --calibrate` (ver abaixo). Leva ~1 minuto e
> deixa o reconhecimento muito melhor, porque aprende com a **sua** mão e a **sua** câmera.

## Executável para Windows (sem instalar Python)

1. No GitHub, abra a aba **Actions**, clique na execução mais recente de **"Executável Windows"** e
   baixe **AwayControls-windows** no fim da página (ou pegue o zip em **Releases**, se houver).
2. Extraia a pasta em qualquer lugar (ex.: `C:\AwayControls`) e rode **`AwayControls.exe`**.
3. Tudo o que é seu fica **ao lado do .exe**: `calibration.json`, `config.json` e o estado da câmera.
   Ao atualizar, copie esses arquivos para a pasta nova.

As opções são as mesmas da linha de comando (`AwayControls.exe --calibrate`, `--test-mic`...).
`AwayControls.exe --self-test` confere se tudo carrega (modelos, interface, voz) sem precisar de câmera.
O executável usa a CPU para a voz; para usar a placa NVIDIA no ditado, rode pela instalação com
Python (abaixo).

Para gerar o executável você mesmo: `pip install -r requirements.txt pyinstaller` e
`python build_exe.py` (sai em `dist/`).

## Instalação (com Python)

Use **Python 3.11 ou 3.12** (as versões com mais suporte do MediaPipe).

```bash
cd hand-mouse
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python hand_mouse.py
```

Na primeira execução ele baixa o modelo da mão (~8 MB) automaticamente.

### Por sistema
- **Windows**: funciona direto. A escala de tela (125%, 150%…) já é tratada.
- **macOS**: dê permissão ao Terminal (ou ao seu editor) em *Ajustes do Sistema → Privacidade e Segurança*:
  **Câmera**, **Acessibilidade** e **Monitoramento de Entrada**.
- **Linux**: precisa de sessão **X11**. No Wayland o sistema bloqueia programas que movem o cursor.

## Opções

```bash
python hand_mouse.py --calibrate       # aprende os seus gestos (recomendado na 1ª vez)
python hand_mouse.py --calibrate-intent  # só a postura de controle / repouso (2 passos)
python hand_mouse.py --arm left        # controla com o braço ESQUERDO (padrão: right; off = qualquer mão)
python hand_mouse.py --fps 60          # se a sua webcam fizer 60 fps (menos atraso)
python hand_mouse.py --scroll-speed 2  # rolagem mais rápida (1 = acompanha a mão como o cursor)
python hand_mouse.py --scroll-invert   # inverte o sentido da rolagem
python hand_mouse.py --no-inertia      # ao soltar o punho, a página para na hora
python hand_mouse.py --zoom 3 --lens-radius 250  # lupa mais forte e maior
python hand_mouse.py --voice bom       # ditado com o modelo mais preciso (rapido / intermediario / bom / off)
python hand_mouse.py --test-mic        # fale: mostra qual microfone captou a sua voz
python hand_mouse.py --list-mics       # lista os microfones; depois use --mic NÚMERO
python hand_mouse.py --no-overlay      # sem o cursor-círculo
python hand_mouse.py --keep-system-cursor  # mostra a setinha do Windows junto com o círculo
python hand_mouse.py --debug           # mostra medidas dos gestos e tempos (ms) na janela
python hand_mouse.py --reach 0.3       # mais sensível (menos movimento de mão para cruzar as telas)
python hand_mouse.py --center desktop  # ativa no centro de todos os monitores juntos, não do principal
python hand_mouse.py --camera 1        # outra webcam
python hand_mouse.py --dry-run         # testa os gestos sem mexer no mouse de verdade
python hand_mouse.py --no-preview      # sem a janela da câmera
```

Teclas na janela da câmera: `q`/`Esc` sair · `p` pausar · `c` recentralizar · `d` debug · `l` lupa.
Atalhos globais: **Ctrl+Alt+H** pausa e retoma de qualquer lugar (útil se ele ativar sem querer) e
**Ctrl+Alt+L** liga/desliga a lupa. **Ctrl+Alt+V** liga/desliga a gravação de voz (e `v` na janela da câmera).

## Intenção: quando a mão está ali para controlar

Para a mão "passeando" (no colo, no bolso, coçando, gesticulando) não mexer no mouse, o app também
detecta o seu **corpo** e segue a regra: **rígido para entrar, folgado para continuar**.

- **Para ativar:** a mão do braço escolhido (`--arm right` ou `--arm left`) precisa estar em
  **postura de controle**, além do gesto PRONTO. A outra mão é ignorada.
- **Depois de ativo:** o braço fica livre (esticado, de lado, cruzando o corpo, alto ou baixo). Basta a
  mão continuar visível e no gesto.
- **Desativa** se a mão ficar claramente **em repouso** por 1 s, sumir, ou sair do gesto por ~2 s.

O que é "postura de controle":

- **Com calibração (recomendado):** `python hand_mouse.py --calibrate-intent` grava ~10 s
  **controlando** (do seu jeito: braço esticado, de lado, cruzando o corpo; se for usar deitado, grave
  deitado também) e ~10 s **não controlando** (mão aparecendo, mas no colo, apoiada, coçando,
  relaxada). O app aprende com isso, então se adapta à posição da sua câmera e a qualquer postura
  que você gravar. Essa opção não mexe na calibração dos gestos.
- **Sem calibração:** regra folgada. Para ativar, a mão tem que estar acima da "cintura" e não
  pendurada. Repouso é a mão bem baixa (colo).

As medidas são relativas aos ombros: posição do pulso e do cotovelo, **tamanho aparente da mão** (mão
estendida para a tela fica mais perto da câmera e parece maior) e direção da palma e dos dedos. Na
janela da câmera, o braço aparece verde ou vermelho e o motivo fica escrito no topo. Ombro e cotovelo
precisam aparecer na câmera para **ativar**; depois, não. Use `--arm off` para aceitar qualquer mão
sem checar postura. Os limites ficam em `IntentConfig`, no arquivo `intent.py`.

## Rolar com o punho

Feche a mão (punho) com o modo ativo: você **agarra** o conteúdo que está embaixo do cursor. Mover o
punho **arrasta** a página junto: mão pra baixo, conteúdo pra baixo (rolar pra cima); mão pra cima,
conteúdo pra cima. Voltar a mão traz o conteúdo de volta, como segurar a página de verdade.

- **Eixo travado:** os primeiros centímetros decidem se é rolagem vertical ou horizontal; depois disso
  o tremor do outro eixo é ignorado. Para os dois eixos ao mesmo tempo, use
  `scroll_axis_lock = False` em `ControllerConfig`.
- **Inércia:** soltar com um puxão rápido faz a página continuar deslizando e frear, como no celular.
  Soltar devagar para na hora. `--no-inertia` desliga.
- **Suave:** no Windows a rolagem é enviada em frações de "degrau" da rodinha, então navegadores e a
  maioria dos apps rolam suave. Apps antigos podem rolar em degraus de 3 linhas. No Mac, a rolagem é
  por pixel.
- **Sem clique acidental:** ao fechar a mão, o polegar passa pelo indicador. Por isso a pinça só vira
  clique depois de ~70 ms; se virar punho antes, não clica. Um toque rápido ainda conta como clique.
- O cursor fica parado enquanto você rola. O cursor-círculo fica roxo e mostra o eixo.

O punho usa o passo "mão fechada" da calibração, que **já existia**: não precisa recalibrar.

## Ditado por voz (🤙)

Faça o gesto de **telefone** (polegar e mindinho esticados, os outros dedos dobrados) e **segure
enquanto fala**, como um walkie-talkie. Ao soltar, o app transcreve e **digita o texto** no campo que
estiver em foco (navegador, chat, documento...). Funciona com o modo mão ativo ou não, e o cursor
fica parado enquanto você fala. Também dá para usar sem o gesto: **Ctrl+Alt+V** (ou `v` na janela da
câmera) começa e para a gravação.

Tudo roda **no seu PC** com o [faster-whisper](https://github.com/SYSTRAN/faster-whisper), uma versão
otimizada do Whisper. Nenhum áudio sai do computador. Três qualidades (`--voice`):

| Opção | Modelo | Download | Para quem |
|---|---|---|---|
| `rapido` | Whisper base | ~145 MB | qualquer PC, resposta quase instantânea |
| `intermediario` | Whisper small | ~480 MB | CPU razoável |
| `bom` | Whisper large-v3-turbo | ~1,6 GB | placa de vídeo NVIDIA (na CPU funciona, mas é lento) |
| `auto` (padrão) | `bom` com placa NVIDIA, senão `intermediario` | | |

- O modelo é **baixado só na primeira vez** e carregado em segundo plano: a câmera não espera. A janela
  mostra o estado (`voz: carregando...`, `pronta`, `gravando...`, `transcrevendo...`).
- Idioma: português por padrão. `--language en`, `--language es`... ou `--language auto` para detectar.
- **Microfone:** usa o padrão do Windows. **`--test-mic`** grava 2 s de cada microfone enquanto você
  fala e diz qual captou a sua voz (e se precisa de `--mic`). `--list-mics` lista todos; os nomes se
  repetem porque o Windows tem vários sistemas de áudio, mas é o mesmo aparelho. Fones Bluetooth no
  modo "Hands-Free" (8000 Hz) têm qualidade de ligação e pioram a transcrição.
- **Placa NVIDIA:** o app testa a placa ao carregar. Se faltarem as bibliotecas CUDA 12 (erro
  `cublas64_12.dll`), ele usa a CPU sozinho (com `auto`, cai para o `intermediario`) e não perde o que
  você falou. Para ligar a placa, instale as bibliotecas uma vez, como pacotes Python:

  ```bash
  .venv\Scripts\python -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
  ```
- Silêncio e gravações muito curtas são ignorados, e frases que o Whisper costuma "inventar" com ruído
  (como "Legendas pela comunidade Amara.org") são descartadas.
- Enquanto o ditado digita, a janela da câmera ignora as teclas, para uma letra "q" no texto não
  fechar o app.

## Lupa

Faça o **"V"** (indicador e médio esticados, anelar e mínimo dobrados) e segure ~0,4 s: o círculo do
cursor **cresce e vira uma lente** que amplia o que está atrás dela (2,5× por padrão), para ler de
longe. A lente segue o cursor, inclusive o mouse físico. Faça o V de novo para desligar.

- É uma chave: não precisa ficar segurando o V para ler.
- A lupa **continua ligada mesmo se o modo mão desativar**, então dá para baixar a mão e ler com calma.
- Cliques e rolagem continuam funcionando com a lupa ligada (ela deixa os cliques passarem).
- Perto das bordas (inclusive em cima da barra de tarefas), o centro da lente continua sendo o
  ponto sob o cursor; o que fica fora da tela aparece escuro. Funciona também na divisa entre monitores.
- Ajuste com `--zoom` e `--lens-radius`. Também liga e desliga com `l` na janela da câmera ou
  **Ctrl+Alt+L** de qualquer lugar.
- **Requisitos:** Windows 10 versão 2004 ou mais novo (a lente precisa ficar fora da captura de tela,
  senão "filma" a si mesma). No macOS funciona com a permissão de **Gravação de Tela**. No Linux ainda
  não é suportada.

## Cursor

Ao ativar, um **círculo** aparece com fade in, cresce e depois encolhe até o tamanho de cursor. No
clique ele "afunda" como um botão (azul no esquerdo, laranja no direito) e solta uma onda. À direita
fica um ícone do estado: ponteiro, clique esquerdo, clique direito ou arrastar. Ao desativar, some
com fade out.

No **Windows**, a setinha do sistema fica invisível enquanto o modo mão está ativo (o círculo vira o
cursor) e volta sozinha ao desativar ou fechar o app. Se o app for fechado à força (Gerenciador de
Tarefas) com o modo ativo, a setinha pode continuar invisível: abra o app de novo e feche
normalmente, que ela volta. Para nunca esconder, use `--keep-system-cursor`.

**Gravações e lives (OBS, Discord, Teams...):** o cursor-círculo **aparece** em gravações e
transmissões, com animações e ícones. A **lente não aparece** para quem assiste: ela se mostra copiando
a tela e precisa ficar fora das capturas, senão "filmaria" a si mesma. Com a lente ligada, o círculo
também sai da captura (senão apareceria ampliado dentro da lente) e a **setinha do Windows volta**,
para quem assiste continuar vendo um cursor. `--hide-cursor-from-capture` tira o círculo das gravações
de vez.

**Barra de tarefas e Menu Iniciar:** a barra de tarefas também é "sempre no topo" e, quando usada,
passa na frente de tudo. Por isso o app devolve o topo ao cursor-círculo e à lupa várias vezes por
segundo. O Menu Iniciar, a Pesquisa e os painéis rápidos ficam numa camada do Windows onde nenhum app
comum consegue ficar por cima. Sobre eles e sobre a barra de tarefas, a **setinha do sistema volta a
aparecer** junto com o círculo, para você nunca ficar sem cursor. Isso só é feito com o cursor perto da barra
de tarefas ou do Menu Iniciar; longe deles não custa nada. Para comparar desempenho, `--no-topmost`
desliga esse ajuste.

## Movimento rápido, borrão e fps da câmera

- **Gesto "piscando":** num movimento rápido, o borrão pode deixar a mão sem cara de PRONTO por alguns
  quadros (na janela, as linhas piscam de verde para cinza). O cursor continua seguindo a mão por até
  0,2 s, sem parar e sem dar "saltos" depois. Se o gesto mudar de verdade (ex.: abrir a mão), ele para.
- **fps da câmera:** o topo da janela mostra quantos quadros por segundo a câmera entrega de verdade.
  Abaixo de 20, aparece um aviso: com pouca luz muitas webcams caem para ~15 fps e a imagem borra.
  Mais luz de frente para você ajuda. `--fps 60` ajuda se a webcam suportar, e `--smooth` tira os
  "degraus" do cursor.
- No `--debug`, `gesto_piscou/s` mostra quantas vezes por segundo o gesto piscou e o cursor seguiu
  mesmo assim.

## Pouca luz

Com pouca luz a webcam aumenta o tempo de exposição de cada quadro. Quando passa de 33 ms, ela
**cai para ~15 fps** e a imagem **borra**: o app fica lento e perde a mão. Duas ferramentas:

1. **Modo pouca luz (automático):** quando a imagem escurece, o app tira o ruído e clareia a imagem
   antes do MediaPipe (~2–5 ms por quadro; na luz normal fica desligado e não custa nada). Clarear sem
   tirar o ruído **piora** a detecção, por isso o filtro vem antes. Medido em fotos de mãos escurecidas
   com o ruído de uma webcam simples:

   | Luz | Sem o modo | Com o modo |
   |---|---|---|
   | 35% | 4,3 de 6 mãos | 6 de 6 |
   | 20% | 2,7 de 6 | 6 de 6 |
   | 12% | 1,0 de 6 | 5 de 6 |

   `--low-light on` força ligado e `--low-light off` desliga.
2. **Travar a exposição da câmera:** o modo pouca luz não recupera os quadros que a câmera deixou de
   mandar nem tira o borrão. Para o escuro de verdade, trave a câmera numa exposição curta: ela fica em
   30 fps e sem borrão, a imagem sai escura, e o modo pouca luz clareia.
   - `--exposure -6` (ou `-5`, `-7`; menor = mais curta) e `--backlight 0` (desliga a compensação de luz
     de fundo). **Valem só enquanto o app roda:** ao abrir, o app guarda a configuração atual da webcam;
     ao fechar, devolve e religa a exposição automática. Zoom, Teams etc. continuam normais. Nem toda
     webcam aceita; o terminal mostra o que ela informa.
   - `--camera-settings` abre a janela de configurações do driver da webcam (Windows), para descobrir os
     valores. **Atenção:** o que se muda nessa janela fica gravado no driver e vale para todos os
     programas.
   - Se o app for fechado à força (Gerenciador de Tarefas), a configuração original volta na próxima
     vez que ele abrir, ou na hora com `python hand_mouse.py --restore-camera`.

## Cursor suave (opcional)

Por padrão, o cursor vai direto para a posição calculada a cada quadro da câmera: é o modo mais fiel
ao movimento da mão. Com `--smooth`, uma thread separada **desliza** o cursor entre um quadro e outro
a ~240 Hz, para tirar os "degraus" quando a câmera é lenta, com no máximo 50 ms de atraso. Os cliques
continuam saindo no ponto exato.

- `--cursor-hz 144` muda a frequência do deslize.
- No Windows, o Python **3.11+** é necessário para pausas curtas precisas; no 3.10 o deslize fica
  limitado a ~64 Hz.

## Arquivo de configuração

Para não digitar as mesmas opções toda vez, crie um `config.json` na pasta do app, com os mesmos nomes
da linha de comando (sem os `--`; `-` ou `_` tanto faz). Exemplo:

```json
{"exposure": -6, "backlight": 0, "voice": "intermediario"}
```

A linha de comando continua valendo por cima do arquivo. O `config.json` é pessoal e fica fora do git.

## Como funciona o movimento

Quando o modo é ativado, a posição da sua mão naquele momento vira a "referência". Daí em diante,
o deslocamento da mão em relação a ela vira deslocamento do cursor, amplificado para cobrir todos os
monitores. Com o padrão `--reach 0.45`, mover a mão cerca de 45% da largura da imagem da câmera leva o
cursor de uma ponta à outra da área de trabalho. O cursor segue o **centro da palma** (e não a ponta dos
dedos), então fechar a pinça quase não mexe nele. Além disso:

- **Suavização One Euro**: tira a tremedeira quando a mão está parada sem deixar o cursor lento quando ela se move rápido.
- **Clique no lugar certo**: com a mão parada mirando, o clique desconta o pequeno escorregão da
  pinça e sai onde você mirou. Com a mão em movimento, ele sai na posição atual do cursor. Depois
  do clique, o cursor fica travado por 0,25 s, e só então você consegue arrastar.
- **Bordas**: se você passar da borda da tela, a referência acompanha, então voltar a mão já traz o cursor de volta.

## Calibrando

```bash
python hand_mouse.py --calibrate
```

A janela da câmera guia 8 passos. Primeiro os 6 dos gestos: **PRONTO**, **clique esquerdo**, **clique direito**, **mão aberta**,
**mão fechada** e **movimento livre**. Em cada um, faça o gesto, aperte **ESPAÇO** e segure por 4 s
**enquanto mexe a mão pela área que você vai usar** (mais perto, mais longe, girando um pouco).
`b` volta um passo e `q` cancela. Depois vêm os 2 de **intenção** ("controlando" e "não
controlando", 10 s cada; ver a seção Intenção acima).

No fim ele salva `calibration.json` e já começa a funcionar. Nas próximas vezes carrega sozinho.
O terminal mostra um "acerto estimado": se ficar abaixo de 90%, refaça caprichando nos gestos.
Para voltar às regras padrão, use `--no-calibration` ou apague o `calibration.json`.

Como funciona: um classificador de vizinhos mais próximos (k-NN) compara a mão atual com os exemplos
gravados para decidir se ela está no gesto PRONTO/pinça ou não. Os limiares de "encostou" e "soltou" de
cada clique saem das distâncias polegar↔dedo que você gravou, sempre dentro de uma faixa segura.

Sem calibração, valem as regras fixas de `GestureConfig` em `gestures.py`. Rode com `--debug` para ver
as medidas na tela e ajustar à mão.

**Cliques difíceis?** Rode com `--debug` e olhe a linha `pinca indicador=0.11 (clica <0.25)`. O primeiro
número precisa ficar abaixo do segundo quando você encosta os dedos. As pinças são medidas na imagem
(2D), em relação ao tamanho da mão. A medida 3D do MediaPipe serve só de conferência, para não clicar
quando o polegar apenas passa na frente do dedo.

## Arquivos

- `hand_mouse.py`: programa principal (câmera, MediaPipe, monitores)
- `gestures.py`: reconhecimento do gesto PRONTO e das pinças (regras fixas e calibrado)
- `calibration.py`: assistente de calibração
- `intent.py`: intenção (postura de controle × repouso)
- `ui.py`: interface em Qt (janela da câmera, cursor-círculo animado e lupa)
- `voice.py`: ditado por voz (Whisper local via faster-whisper)
- `lowlight.py`: modo pouca luz (tira o ruído e clareia a imagem)
- `camera.py`: perfil da webcam só enquanto o app roda (aplica ao abrir, restaura ao sair)
- `paths.py`: onde o app guarda os arquivos (pasta do código ou do .exe)
- `build_exe.py`: gera o executável (PyInstaller); `.github/workflows/build-windows.yml` gera o do Windows no GitHub
- `controller.py`: máquina de estados, suavização e cliques
- `smoothing.py`: cursor suave (desliza entre os quadros da câmera)
- `tests/`: testes que rodam sem câmera (`pip install pytest && python -m pytest tests`)
