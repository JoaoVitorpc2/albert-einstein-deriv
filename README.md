# Albert Einstein AI — Deriv Even/Odd

Aplicação web mobile-first para análise de contratos Digit Even / Digit Odd nos ativos sintéticos da Deriv. O motor roda no servidor Render, recebe os ticks da conexão do navegador e mantém execução automática limitada a contas DEMO. O nome Albert Einstein é a identidade do projeto, não uma promessa de inteligência infalível: sequências de Even/Odd podem ser aleatórias e não há garantia de vantagem ou lucro.

## Arquitetura

### Dezoito agentes especializados

O motor possui 18 MLPs online independentes (19 entradas, 8 neurônios ocultos e 1 saída): seis agentes principais e doze agentes-sombra (seis direcionais e seis de contestação), distribuídos pelas janelas de 10, 25, 50, 75, 100 e 1.000 ticks. Cada rede possui máscara de características, escalas e hiperparâmetros próprios. O feedback é prequential: o modelo só recebe o rótulo real depois de a previsão ter sido emitida.

Os seis agentes principais preservam o quorum direcional original: pelo menos 4 de 6 votos definem PAR ou ÍMPAR. Os doze agentes adicionais contribuem para a probabilidade combinada e para os diagnósticos de convergência/divergência; eles não criam uma segunda regra de entrada.

### Fila financeira durável no navegador

Os resultados DEMO são gravados primeiro em IndexedDB, com fallback compatível para a antiga fila do `localStorage`. A fila antiga é migrada para IndexedDB antes de remover sua cópia local. O estado do martingale também recebe cópia no IndexedDB, com restauração pela versão mais recente. O motor só atualiza o P/L e o nível do martingale depois que o resultado foi protegido localmente; se os dois armazenamentos falharem, o contrato permanece pendente e novas entradas são bloqueadas. Resultados já guardados continuam sendo reenviados com retentativas exponenciais; enquanto houver fila pendente, novas operações não são iniciadas. A confirmação do Professor Einstein no servidor é separada da gravação local.

### Analista Estatístico Einstein — leitura de dígitos

O analista estatístico acompanha, separadamente da janela escolhida no gráfico, as seis janelas de 25, 50, 75, 100, 250 e 1.000 dígitos. Em cada uma calcula contagens de 0 a 9, percentuais, entropia de Shannon (normalizada), concentração/desvio em relação à distribuição uniforme e sequências de paridade. Compara as janelas usando distância de variação total; como as janelas móveis se sobrepõem, essas diferenças são **descritivas**, não testes de significância nem evidência isolada de tendência.

A matriz 10×10 registra o dígito seguinte observado após cada dígito anterior. A estimativa condicional usa suavização Beta(10,10), reduzindo extremos de amostras curtas; a mistura candidata exige pelo menos 30 transições anteriores para o dígito condicionante. O painel apresenta uma tabela percentual dígito × janela e uma matriz visual 10×10 de transições, informa o número de transições e evita atravessar lacunas de sequência. Frequências passadas não significam que um dígito esteja atrasado ou prestes a aparecer.

O módulo avalia em paralelo uma mistura candidata de 5% (analista + 95% probabilidade-base) contra a probabilidade-base em previsões pareadas e cronológicas. A estimativa do analista isolado é exibida apenas como diagnóstico. Cada previsão é congelada antes do tick-alvo; só recebe resultado depois que o tick real chega. No replay histórico, a validação do analista é zerada na fronteira do bloco de teste temporal, preservando o treino anterior e pontuando somente os resultados posteriores. São necessários pelo menos 250 resultados OOS, melhoria média de Brier de pelo menos 0,002 e limite inferior do intervalo Newey–West HAC de 95% (até 10 defasagens) acima de 0,001 para ativar a contribuição. A influência máxima é 5% da probabilidade, e um rollback automático remove a influência se a evidência se inverter. O quorum direcional principal de 4/6 permanece intacto; o analista não adiciona votos e não cria uma regra separada de operação. O estado, transições e validação são gravados junto com o estado neural existente em `neural_states`, sem tabela ou segredo adicional.

### Conselho Einstein e aprendizado contextual

O Conselho Einstein aprende com o erro conjunto dos seis agentes principais. O bandido contextual acompanha recompensas para PAR, ÍMPAR e AGUARDAR após o resultado real, e pode recomendar abstenção, mas não inverter sozinho a direção aprovada pelo quorum 4/6.

### Professor Einstein — auditoria e meta-aprendizado

O Professor Einstein é uma camada de auditoria independente. Depois que o tick seguinte revela o resultado, ela avalia cada previsão individual dos 18 agentes por acurácia e Brier, registra confiança excessiva, identifica os melhores e os que precisam de revisão e guarda experiências recentes. Os indicadores são separados por agente, ativo e contexto aproximado (equilíbrio par/ímpar, taxa de transição, dispersão/confiança e alinhamento entre direção e contestação).

O Professor mantém duas probabilidades: modelo-base e desafiante. O desafiante aplica pesos moderados derivados do desempenho prequential individual e contextual dos agentes. Ambos são pontuados sobre o mesmo resultado futuro. O modelo-base permanece ativo durante o aquecimento; a promoção exige ao menos 250 previsões pareadas, melhoria média mínima e limite inferior conservador de confiança acima da margem definida. Se um desafiante promovido perder a vantagem com evidência suficiente, o sistema pode voltar automaticamente ao modelo-base. Consultar o painel não fabrica feedback nem aumenta o número de amostras.

O detector de regime compara blocos recentes de Brier com o bloco anterior e sinaliza aquecimento, estabilidade, observação ou possível degradação. O diagnóstico é um alerta estatístico, não prova de que o mercado mudou nem sinal de negociação.

### Auditoria financeira DEMO

Quando um contrato da Deriv é liquidado, o navegador envia ao servidor o identificador do contrato, a direção, a stake, a probabilidade prevista para o lado escolhido, os votos, o preço de entrada, o pagamento ofertado e o lucro/prejuízo recebido no evento de liquidação. O Professor calcula valor esperado aproximado com a probabilidade prevista e o pagamento ofertado, Brier dos contratos executados, resultado por contexto e direção e desempenho por faixa de confiança. O resultado é gravado em trade_outcomes e na memória do Professor, com proteção contra duplicação pelo identificador do contrato. Essa camada armazena o valor reportado pelo navegador, mas não reconsulta a conta nem valida o contrato diretamente com a Deriv no backend; portanto, os indicadores financeiros dependem do evento recebido pelo cliente. Taxa de acerto direcional, Brier e lucro/prejuízo são métricas diferentes: uma previsão correta não é automaticamente uma operação lucrativa. O endpoint não recebe PAT nem senha.

### Máquina do Tempo

1. A interface solicita até 1.000 ticks históricos da Deriv usando `ticks_history`.
2. O motor mantém os ticks recebidos como contexto de mercado e processa até os 600 mais recentes no replay, priorizando a latência.
3. As seis janelas começam a gerar previsões com 25 ticks de contexto. Quando há histórico suficiente, o replay separa treino e teste em ordem cronológica, com pelo menos 25 ticks de contexto e 100 resultados de treino antes do bloco de teste. A quantidade de previsões OOS depende do histórico disponível; não existe mínimo de 250 previsões.
4. Uma previsão só é avaliada quando chega o tick seguinte. O resultado não é usado antes de acontecer.
5. O painel da Máquina do Tempo é diagnóstico: apresenta a quantidade de previsões fora da amostra, acerto direcional e desempenho das decisões 4/6. Não usa Brier nem Wilson e não aprova nem bloqueia operações.

A Máquina do Tempo não impõe espera de 250 ticks para começar a operar. O início das entradas DEMO depende dos controles operacionais independentes: seis janelas com contexto válido, aquecimento mínimo de 50 avaliações reais por rede, quorum direcional 4/6, integridade matemática e de sequência e demais limites de segurança da sessão. Quando os modelos já chegam aquecidos pelo histórico ou pelos pesos persistidos, não é necessário repetir um aquecimento artificial de 250 previsões. A remoção do bloqueio da Máquina do Tempo não elimina esses controles técnicos e não garante vantagem preditiva ou lucro.

O monitor ao vivo da Máquina do Tempo passa a exibir métricas desde o primeiro resultado resolvido, sem exigir uma amostra mínima para autorizar entradas. O replay histórico continua respeitando a ordem temporal e não reutiliza o futuro para treinar previsões anteriores.

### Execução e controles

- A análise de mercado é recebida em cada tick; previsões atrasadas acumuladas em lotes não são executadas retroativamente.
- A ordem usa `DIGITEVEN` ou `DIGITODD`, duração de 1 tick, depois de consultar a proposta da Deriv.
- O payout da proposta é comparado com a probabilidade estimada do lado escolhido + margem configurada.
- Uma única posição/proposta por vez, pausa após três perdas seguidas, limite de perda da sessão e martingale limitado a dois aumentos.
- O envio de proposta tem intervalo local mínimo de 2,8 segundos. Mesmo com esse limite, o contrato aberto, a rede do celular e a resposta da Deriv podem impedir uma ordem por tick.
- Ping WebSocket a cada 30 segundos, watchdog de ticks, reconexão contínua com espera exponencial, ressincronização da fila neural e preservação da intenção de automação durante falhas transitórias. O automático só é desligado por comando do usuário ou por uma trava de proteção (limite de perda, stake inválida, saldo insuficiente ou falha ao proteger um resultado).
- No modo de análise pública, o navegador continua recebendo ticks. No modo **Worker DEMO em nuvem**, a conexão autenticada, os ticks, as propostas, compras e liquidações são processados por `server_runner.py` no Render; o painel pode ser fechado e o celular desligado depois que o worker estiver online.
- O projeto filtra contas demo no backend e recusa URLs WebSocket que não sejam o endpoint demo atual.

### Worker DEMO em nuvem (execução independente do celular)

O worker é um processo Render separado que mantém o WebSocket autenticado da Deriv. Ele envia os ticks ao motor neural existente por meio de `/api/neural/tick`, executa propostas/compras e acompanha o encerramento dos contratos. Os pesos e a memória continuam na mesma sessão `client_id + símbolo` já mantida pelo PostgreSQL, evitando um segundo modelo independente.

- O painel envia o PAT por HTTPS apenas ao iniciar o worker. O backend valida a lista de contas e aceita somente a conta identificada como DEMO; o PAT é armazenado criptografado com Fernet no PostgreSQL. A chave de criptografia e a chave interna worker/API são geradas pelo Render no grupo de segredos e compartilhadas com os dois serviços.
- O endpoint WebSocket é validado estritamente como `wss://api.derivws.com/trading/v1/options/ws/demo?otp=...`. A URL `real` nunca é aceita pelo worker.
- O worker começa conectado e **pausado**. O usuário deve ativar manualmente **Operar automaticamente na DEMO** no painel. **Parar bot** envia pausa; **Desconectar** solicita encerramento depois que um contrato aberto for liquidado.
- O worker mantém no PostgreSQL a sessão financeira (P/L, vitórias/derrotas, nível do martingale, contrato aberto e IDs já liquidados). O painel lê o status e os pesos do servidor periodicamente. A chave de controle retornada ao navegador é independente do PAT.
- Se a confirmação de uma compra ficar incerta por queda de conexão, o worker entra em revisão manual e bloqueia novas compras. Não repete automaticamente uma ordem potencialmente já aceita.
- O worker precisa de um plano de computação pago do Render. O bloco correspondente em `render.yaml` apenas descreve o serviço; ele não deve ser aplicado sem revisar o custo e autorizar a criação do recurso. O modo antigo de execução pelo navegador não oferece continuidade com o celular desligado.

Endpoints adicionais:
- `POST /api/runner/start`: valida a conta DEMO, protege o PAT e cria uma sessão pausada.
- `POST /api/runner/control`: inicia, pausa ou solicita desconexão usando a chave privada de controle.
- `POST /api/runner/status`: consulta estado, saldo, contrato aberto, última atualização e estado financeiro.
- `POST /api/runner/internal/lease` e `/api/runner/internal/update`: interface autenticada usada somente pelo processo worker.

### Endpoints do Professor Einstein

- `POST /api/neural/audit`: devolve os indicadores, os 18 relatórios de agentes, a memória de experiências, o estado do desafiante, a detecção de regime e os resultados financeiros DEMO.
- `POST /api/neural/trade_result`: registra uma liquidação DEMO recebida pelo navegador. Campos: `client_id`, `symbol`, `contract_id`, `forecast_id` opcional, `direction` (`EVEN` ou `ODD`), `stake`, `profit`, `context_key`, `prediction_probability`, `ask_price`, `payout` e `votes_for`.

A promoção do desafiante altera apenas a combinação probabilística; o quorum direcional original 4/6 continua determinando PAR/ÍMPAR/AGUARDAR. O aprendizado usa somente resultados já observados. A memória contextual é uma aproximação agrupada de cenários, não uma afirmação de que padrões repetidos determinem o próximo tick.

## Estrutura

```text
Albert_Einstein_Deriv/
├── main.py
├── server_runner.py
├── digit_analyst.py
├── requirements.txt
├── render.yaml
├── Procfile
├── .python-version
├── .gitignore
├── README.md
├── static/
│   ├── index.html
│   ├── manifest.webmanifest
│   ├── sw.js
│   └── icon.svg
└── tests/
    └── test_engine.py
```

## Publicar usando somente o celular Android

O processamento do modelo roda no servidor Render; o celular abre o painel no Chrome. Não é necessário instalar Python no Samsung.

1. Baixe o ZIP do projeto e extraia pelo aplicativo **Meus Arquivos** do Android.
2. Abra o repositório GitHub conectado ao Render no Chrome. Na raiz do repositório, substitua `main.py` pelo arquivo novo.
3. Abra a pasta `static` do mesmo repositório e substitua `index.html`, `manifest.webmanifest`, `sw.js` e `icon.svg` pelos arquivos da pasta `static` do ZIP.
4. Confirme o commit no GitHub. O Render deve iniciar um novo deploy automaticamente. Aguarde o status **Live**.
5. Abra a URL `onrender.com` no Chrome do celular. No menu ⋮, use **Adicionar à tela inicial** ou **Instalar app**.
6. Toque em **Conectar análise grátis**, escolha o ativo e aguarde o carregamento do histórico e da Máquina do Tempo.
7. Para testar ordens, abra **Conectar conta demo**, informe App ID e PAT com permissão `trade`, carregue as contas e selecione uma conta DEMO. A opção de operação automática fica desativada até ser ligada manualmente.

Se o GitHub mostrar conflito ou o Render não publicar, não apague o repositório. Confira os logs do deploy e confirme que `main.py` está na raiz e `index.html` dentro de `static/`.

## Persistência PostgreSQL externa (sem Render Disk)

O serviço Render pode continuar no plano Free. Para manter pesos e histórico entre reinicializações e deploys, configure um PostgreSQL externo e informe a URL de conexão na variável secreta `DATABASE_URL` do serviço Render.

O projeto é compatível com PostgreSQL (via Psycopg 3) e cria automaticamente duas tabelas:

- `neural_states`: um estado por identificador de cliente e ativo, contendo contexto, pesos e momentum das 18 MLPs, Conselho Einstein, bandido contextual, Professor Einstein, memória contextual, comparações do desafiante, métricas e previsões pendentes.
- `forecasts`: previsões, resultados reais, métricas de avaliação e snapshot de auditoria individual em `audit_json`.
- `trade_outcomes`: liquidações DEMO confirmadas, com identificador idempotente de contrato, direção, stake, lucro/prejuízo e horário.

Cada tick confirma a atualização dos modelos e os eventos de previsão na mesma transação do banco. O estado não fica aguardando um lote de dez ticks. O servidor recupera as sessões automaticamente ao iniciar. Um JSON antigo em `/var/data` ou `/tmp` também é importado uma vez, quando ainda não existe estado no banco.

### Configuração usando Neon Free

1. Crie um projeto PostgreSQL no [Neon](https://console.neon.tech/).
2. No painel do Neon, abra **Connect**, ative **Connection pooling** e copie a connection string agrupada (o hostname contém `-pooler`). Mantenha os parâmetros SSL fornecidos. Essa é a opção recomendada para aplicações web e ajuda a reduzir problemas com limites e ciclos de conexão.
3. No Render, abra o serviço `albert-einstein-deriv` e acesse **Environment**.
4. Adicione `DATABASE_URL` e cole a connection string. Não coloque essa URL no GitHub, no código, em prints ou em mensagens.
5. Salve a variável e faça **Manual Deploy → Deploy latest commit**.
6. Abra `https://SEU-SERVICO.onrender.com/api/health` e confira `prediction_storage.database_backend`. O valor esperado é `postgresql`, com `database_connected: true`.
7. No painel, confira o status da seção de histórico. Depois do primeiro tick salvo, ele deverá indicar armazenamento durável confirmado.

O plano Free do Neon tem limites mensais de computação, armazenamento e transferência, e o banco pode suspender o compute após inatividade. Monitore o uso no painel Neon. Sessões de operação muito longas ou frequentes podem exceder os limites gratuitos. O plano Free do Render também pode suspender o serviço web por inatividade; PostgreSQL preserva os dados, mas não mantém o bot recebendo ticks enquanto a interface e o servidor estão desconectados.

### Comportamento de contingência

Se `DATABASE_URL` estiver ausente ou a conexão PostgreSQL falhar, o sistema continua tentando usar SQLite local para não tornar o painel indisponível. Nesse modo, a API de saúde e o painel exibem um aviso de armazenamento temporário e `durable_across_redeploys` fica `false`. Não considere esse modo seguro para preservar pesos após reinicializações.

O Render Blueprint declara `DATABASE_URL` como `sync: false`, mas em um serviço que já existe essa variável deve ser adicionada manualmente no painel Environment. O arquivo YAML nunca contém credenciais.

Para execução sem depender do celular, configure o serviço de worker pago conforme a seção **Worker DEMO em nuvem**. Até a criação e a confirmação de um worker online no Render, o painel por si só não mantém uma sessão de negociação ao ser fechado.

## Recuperação de resultados financeiros DEMO

Quando um contrato é liquidado, o navegador grava primeiro o payload do resultado numa fila local (localStorage) e só então tenta enviá-lo para `/api/neural/trade_result`. Falhas de rede, HTTP 5xx, 408, 425 e 429 mantêm o item pendente e acionam novas tentativas com espera progressiva (de 2 segundos até 5 minutos). A fila é retomada quando a conexão volta, quando a página ganha foco e quando o painel é aberto novamente.

Respostas HTTP não temporárias (por exemplo, validação 4xx) ficam retidas para revisão, sem serem descartadas. O botão **Tentar reenviar resultados pendentes** permite uma nova tentativa manual. A fila é limitada a 500 itens para proteger o armazenamento do navegador; se não for possível salvar um novo resultado localmente, novas entradas automáticas são pausadas.

No servidor, a tabela `trade_outcomes` usa a chave única `(client_id, symbol, contract_id)`. O registro financeiro e o snapshot do Professor Einstein são gravados na mesma transação: se o banco falhar, o endpoint responde HTTP 503 e a fila do navegador conserva o item para reenvio. Reenvios de um contrato já confirmado são reconhecidos como duplicados e não aumentam os totais novamente.

A fila depende do armazenamento local do mesmo navegador e perfil. Ela não executa tarefas enquanto o navegador/PWA está totalmente encerrado; nessa situação, os resultados permanecem guardados e serão reenviados quando o painel for aberto novamente. Limpar os dados do site ou trocar de navegador/dispositivo pode apagar a cópia local ainda não confirmada. A fila é uma proteção contra falhas temporárias, não substitui um PostgreSQL durável.

## Resultado da sessão e identidade visual

O cartão **Resultado da sessão · P/L** possui a ação **Zerar P/L**. A confirmação zera somente o P/L local daquela combinação de conta DEMO e ativo, grava o novo valor no armazenamento do navegador e pausa a automação. O saldo da conta Deriv, contratos já executados, contagem de operações, vitórias/derrotas, nível do martingale, histórico, pesos, previsões e memória financeira do Professor Einstein não são apagados. Como o limite de perda da sessão usa o P/L, a referência desse limite também recomeça em zero; revise o limite e reative o bot manualmente.

O botão fica indisponível enquanto houver uma proposta, compra pendente ou contrato aberto, para não dividir o resultado de uma operação em duas sessões.

A interface usa um layout de terminal de negociação inspirado em padrões visuais da Deriv (barra de mercado, navegação, painel principal e controles laterais), mantendo o nome e a identidade próprios do Albert Einstein AI. Não replica o logotipo ou uma cópia pixel a pixel da plataforma Deriv.

## Recuperação automática do motor neural

As rotas de replay, previsão, auditoria e gravação que executam cálculo de CPU ou I/O síncrono são handlers `def` do FastAPI. Assim, o framework as despacha no thread pool em vez de bloquear o event loop que atende o health check e outras conexões.

Se uma chamada do motor neural falhar ou uma resposta indicar dessincronização, o painel pausa imediatamente novas entradas e verifica `/api/health` com timeout e espera progressiva (até 30 segundos). Quando o serviço volta, envia os últimos 1.000 dígitos conhecidos para `/api/neural/seed`, reconstrói o contexto e processa os ticks acumulados. A operação automática DEMO só é retomada após confirmação da sincronização; se ela não for possível, o bot permanece bloqueado e continua tentando.

A conexão WebSocket com a Deriv também usa novas tentativas automáticas com espera progressiva. Erros de autenticação/permissão (HTTP 400, 401 ou 403) não são repetidos indefinidamente porque exigem revisar o PAT ou a conta. O PAT permanece apenas em memória e precisa ser informado novamente se a página for fechada ou recarregada.

Essa recuperação não pode obrigar o Render, o Neon ou a Deriv a ficar disponíveis; a proteção é bloquear operações enquanto a sincronização não estiver comprovada. Ela também não garante lucro nem remove o risco do martingale configurado.

## Segurança

- A aplicação aceita apenas contas DEMO na rota de autenticação de negociação.
- O PAT é transmitido via HTTPS ao backend para consultar as contas e solicitar um OTP. O código não o grava no banco, arquivo, `localStorage` ou `sessionStorage`.
- O navegador mantém o PAT apenas em memória para poder solicitar um novo OTP se a conexão cair; ao fechar a página, a memória é perdida.
- Nunca informe sua senha da Deriv. Não publique PAT, OTP, cookies ou credenciais no GitHub, nos logs ou em mensagens.
- A conta real não faz parte deste pacote.

## Testes locais do motor

Requer Python 3.10+.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
uvicorn main:app --host 0.0.0.0 --port 8000
```

O teste automatizado usa fluxos sintéticos para verificar o mecanismo de replay e a atualização temporal; isso não substitui um backtest com dados reais recebidos da Deriv. Para abrir localmente, acesse `http://localhost:8000`.

## Limitações estatísticas importantes

Even/Odd de um dígito pode ter comportamento próximo de aleatório. Uma sequência longa de pares, ímpares ou alternâncias não implica que a próxima ocorrência será diferente ou seguirá a sequência. Os indicadores servem para medir evidência histórica, não para transformar ruído em certeza. O filtro walk-forward pode bloquear muitas ou todas as entradas quando não existe vantagem estatística comprovada.

Não sou consultor financeiro. Teste somente em DEMO e considere que uma perda é possível mesmo quando os filtros estatísticos aprovam uma entrada.
